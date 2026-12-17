"""Model training pipeline for FrostGrid baseline electricity demand forecasting."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

from ml.config import (
    ARTIFACT_DIR,
    HISTORY_HOURS,
    HORIZON_HOURS,
    MODEL_VERSION,
    RANDOM_SEED,
    TEST_RATIO,
    TIMEZONE,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from ml.features import (
    FEATURE_COLUMNS,
    build_training_features,
    build_weather_calendar_features,
    recursive_forecast_batch,
)
from simulation.config import HOSTEL_SIMULATION_FILE, HOSTEL_SIMULATION_METADATA_FILE

MODEL_ARTIFACT_PATH = ARTIFACT_DIR / "baseline_rf_model.joblib"
MODEL_METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"


@dataclass(frozen=True)
class ChronologicalSplits:
    """Strict chronological train / validation / test index boundaries."""

    train_end: int
    val_select_end: int
    val_end: int
    total_rows: int


def compute_chronological_splits(
    n_rows: int,
    train_ratio: float = TRAIN_RATIO,
    validation_ratio: float = VALIDATION_RATIO,
    test_ratio: float = TEST_RATIO,
) -> ChronologicalSplits:
    """Compute non-overlapping chronological split boundaries (70/15/15).

    The 15% validation block is split chronologically into two halves:
    - ``[train_end, val_select_end)`` for hyperparameter selection
    - ``[val_select_end, val_end)`` for separate uncertainty calibration
    """
    if not np.isclose(train_ratio + validation_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("Split ratios must sum to 1.0")
    if n_rows < HISTORY_HOURS + HORIZON_HOURS + 100:
        raise ValueError(f"Insufficient rows ({n_rows}) for chronological splitting")

    train_end = int(n_rows * train_ratio)
    val_len = int(n_rows * validation_ratio)
    val_end = train_end + val_len
    val_select_end = train_end + (val_len // 2)

    return ChronologicalSplits(
        train_end=train_end,
        val_select_end=val_select_end,
        val_end=val_end,
        total_rows=n_rows,
    )


def load_verified_simulation_data() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the synthetic hostel dataset and verify its SHA-256 provenance."""
    if not HOSTEL_SIMULATION_FILE.exists():
        raise FileNotFoundError(
            "Simulated hostel dataset missing. Run `python -m simulation.generator` first."
        )
    if not HOSTEL_SIMULATION_METADATA_FILE.exists():
        raise FileNotFoundError("Hostel simulation metadata missing.")

    metadata = json.loads(
        HOSTEL_SIMULATION_METADATA_FILE.read_text(encoding="utf-8")
    )
    actual_sha = hashlib.sha256(
        HOSTEL_SIMULATION_FILE.read_bytes()
    ).hexdigest()
    if actual_sha != metadata["dataset_sha256"]:
        raise ValueError("Simulated hostel dataset checksum mismatch")

    df = pd.read_csv(HOSTEL_SIMULATION_FILE)
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="raise", utc=True
    ).dt.tz_convert(TIMEZONE)

    if not df["timestamp"].is_monotonic_increasing:
        raise ValueError("Dataset timestamps are not monotonically increasing")

    return df, metadata


def _select_rf_hyperparameters(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    wx_cal_df: pd.DataFrame,
    baseline_series: np.ndarray,
    val_select_origins: np.ndarray,
    random_seed: int = RANDOM_SEED,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare a small set of sensible RF configs on validation selection origins."""
    candidates: list[dict[str, Any]] = [
        {"n_estimators": 80, "max_depth": 10, "min_samples_leaf": 5, "max_features": 0.8},
        {"n_estimators": 80, "max_depth": 12, "min_samples_leaf": 5, "max_features": 0.8},
        {"n_estimators": 80, "max_depth": 14, "min_samples_leaf": 4, "max_features": "sqrt"},
    ]

    results: list[dict[str, Any]] = []
    best_params = candidates[0]
    best_mae = float("inf")

    y_true_val = np.array(
        [baseline_series[t0 : t0 + HORIZON_HOURS] for t0 in val_select_origins],
        dtype=float,
    )

    for params in candidates:
        model = RandomForestRegressor(
            random_state=random_seed,
            n_jobs=-1,
            **params,
        )
        model.fit(x_train, y_train)
        preds = recursive_forecast_batch(
            model=model,
            weather_calendar_df=wx_cal_df,
            baseline_series=baseline_series,
            origin_indices=val_select_origins,
            horizon_hours=HORIZON_HOURS,
        )
        mae = float(np.mean(np.abs(y_true_val - preds)))
        results.append({"params": params, "val_select_24h_mae_kw": round(mae, 4)})
        if mae < best_mae:
            best_mae = mae
            best_params = params

    return best_params, results


def train_and_save_model(
    artifact_dir: Path = ARTIFACT_DIR,
    random_seed: int = RANDOM_SEED,
) -> tuple[RandomForestRegressor, dict[str, Any]]:
    """Train RandomForestRegressor on chronological train split and save artifacts."""
    start_time = time.perf_counter()
    df, sim_metadata = load_verified_simulation_data()

    splits = compute_chronological_splits(len(df))
    train_df = df.iloc[: splits.train_end].copy()
    x_train, y_train, train_ts = build_training_features(train_df)

    wx_cal_df = build_weather_calendar_features(df)
    baseline_series = df["actual_baseline_kw"].to_numpy(dtype=float)

    # Stride 6h inside validation-selection block so selection is fast and representative
    val_select_origins = np.arange(
        splits.train_end,
        splits.val_select_end - HORIZON_HOURS + 1,
        6,
        dtype=int,
    )
    if len(val_select_origins) == 0:
        raise ValueError("Validation selection window too short for 24h rolling origins")

    best_params, candidate_results = _select_rf_hyperparameters(
        x_train=x_train,
        y_train=y_train,
        wx_cal_df=wx_cal_df,
        baseline_series=baseline_series,
        val_select_origins=val_select_origins,
        random_seed=random_seed,
    )

    model = RandomForestRegressor(
        random_state=random_seed,
        n_jobs=-1,
        **best_params,
    )
    model.fit(x_train, y_train)
    # Single-thread inference avoids per-tree joblib dispatch overhead & warnings on 1-row API calls
    model.set_params(n_jobs=1)
    duration_sec = round(time.perf_counter() - start_time, 3)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / MODEL_ARTIFACT_PATH.name
    metadata_path = artifact_dir / MODEL_METADATA_PATH.name

    # compress=3 keeps Random Forest artifact compact without changing predictions
    joblib.dump(model, model_path, compress=3)
    artifact_size_bytes = model_path.stat().st_size

    metadata: dict[str, Any] = {
        "model_name": "FrostGridBaselineRandomForest",
        "model_type": "RandomForestRegressor",
        "model_version": MODEL_VERSION,
        "target_column": "actual_baseline_kw",
        "feature_columns": list(FEATURE_COLUMNS),
        "feature_count": len(FEATURE_COLUMNS),
        "random_seed": random_seed,
        "hyperparameters": best_params,
        "validation_selection_candidates": candidate_results,
        "splits": {
            "total_records": splits.total_rows,
            "train_raw_rows": splits.train_end,
            "train_supervised_rows": len(x_train),
            "train_start": str(train_ts.iloc[0]),
            "train_end": str(train_ts.iloc[-1]),
            "val_select_start": str(df.loc[splits.train_end, "timestamp"]),
            "val_select_end": str(df.loc[splits.val_select_end - 1, "timestamp"]),
            "val_calib_start": str(df.loc[splits.val_select_end, "timestamp"]),
            "val_calib_end": str(df.loc[splits.val_end - 1, "timestamp"]),
            "test_start": str(df.loc[splits.val_end, "timestamp"]),
            "test_end": str(df.loc[splits.total_rows - 1, "timestamp"]),
        },
        "dataset_provenance": {
            "dataset_name": sim_metadata["dataset_name"],
            "is_synthetic": sim_metadata["is_synthetic"],
            "dataset_sha256": sim_metadata["dataset_sha256"],
            "source_weather_sha256": sim_metadata["source_weather_sha256"],
        },
        "training_duration_seconds": duration_sec,
        "artifact_path": str(model_path.relative_to(artifact_dir.parents[1])).replace("\\", "/"),
        "artifact_size_bytes": artifact_size_bytes,
        "artifact_size_mb": round(artifact_size_bytes / (1024 * 1024), 3),
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "library_versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }

    metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
    return model, metadata


def main() -> None:
    """CLI entry point for training the baseline demand Random Forest."""
    _, metadata = train_and_save_model()
    print("=" * 60)
    print("FROSTGRID MODEL TRAINING SUMMARY")
    print("=" * 60)
    print(f"Model version:      {metadata['model_version']}")
    print(f"Selected params:    {metadata['hyperparameters']}")
    print(f"Supervised rows:    {metadata['splits']['train_supervised_rows']:,}")
    print(f"Training duration:  {metadata['training_duration_seconds']} s")
    print(f"Artifact size:      {metadata['artifact_size_mb']} MB ({metadata['artifact_size_bytes']:,} bytes)")
    print(f"Saved model:        {MODEL_ARTIFACT_PATH}")
    print(f"Saved metadata:     {MODEL_METADATA_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
