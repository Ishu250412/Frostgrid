"""One-sided conformal/residual uncertainty calibration and capacity risk helpers."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.baseline import seasonal_naive_batch
from ml.config import (
    ARTIFACT_DIR,
    HORIZON_HOURS,
    MODEL_VERSION,
    UNCERTAINTY_QUANTILE,
)
from ml.features import (
    FEATURE_COLUMNS,
    build_weather_calendar_features,
    recursive_forecast_batch,
)
from ml.train import (
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    compute_chronological_splits,
    load_verified_simulation_data,
)

CALIBRATION_ARTIFACT_PATH = ARTIFACT_DIR / "uncertainty_calibration.json"


def calibrate_one_sided_margin(
    actual: np.ndarray,
    predicted: np.ndarray,
    quantile: float = UNCERTAINTY_QUANTILE,
) -> float:
    """Compute a non-negative additive one-sided uncertainty margin.

    Uses the empirical quantile of residuals ``actual - predicted`` so that
    ``predicted + margin`` bounds ``actual`` from above at approximately the
    configured calibration quantile.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must lie in (0, 1), got {quantile}")

    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()
    if actual_arr.shape != pred_arr.shape or actual_arr.size == 0:
        raise ValueError("actual and predicted arrays must be non-empty with equal shape")
    if not (np.isfinite(actual_arr).all() and np.isfinite(pred_arr).all()):
        raise ValueError("actual and predicted arrays must be finite")

    residuals = actual_arr - pred_arr
    return round(max(0.0, float(np.quantile(residuals, quantile))), 4)


def compute_safe_baseline(
    baseline_kw: np.ndarray | float,
    uncertainty_kw: np.ndarray | float,
) -> np.ndarray | float:
    """Compute safe baseline demand: ``baseline_kw + uncertainty_kw``."""
    if isinstance(baseline_kw, (int, float)) and isinstance(uncertainty_kw, (int, float)):
        return float(baseline_kw) + float(uncertainty_kw)
    return np.asarray(baseline_kw, dtype=float) + np.asarray(uncertainty_kw, dtype=float)


def compute_available_capacity(
    capacity_kw: np.ndarray | float,
    safe_baseline_kw: np.ndarray | float,
) -> np.ndarray | float:
    """Compute remaining capacity: ``capacity_kw - safe_baseline_kw``.

    Never clips negative values to zero; negative values signal an infeasible or
    overloaded condition.
    """
    if isinstance(capacity_kw, (int, float)) and isinstance(safe_baseline_kw, (int, float)):
        return float(capacity_kw) - float(safe_baseline_kw)
    return np.asarray(capacity_kw, dtype=float) - np.asarray(safe_baseline_kw, dtype=float)


def empirical_upper_coverage(
    actual: np.ndarray,
    predicted: np.ndarray,
    uncertainty_kw: float,
) -> float:
    """Compute fraction of observations satisfying ``actual <= predicted + uncertainty_kw``."""
    actual_arr = np.asarray(actual, dtype=float).ravel()
    pred_arr = np.asarray(predicted, dtype=float).ravel()
    if actual_arr.shape != pred_arr.shape or actual_arr.size == 0:
        raise ValueError("actual and predicted must be non-empty with matching shapes")
    safe_upper = compute_safe_baseline(pred_arr, uncertainty_kw)
    return float(np.mean(actual_arr <= safe_upper))


def load_uncertainty_calibration(
    calibration_path: Path = CALIBRATION_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Load calibrated uncertainty margins; never fall back silently to zero."""
    if not calibration_path.exists():
        raise FileNotFoundError(
            f"Uncertainty calibration artifact missing at {calibration_path}. "
            "Run `python -m ml.uncertainty` first."
        )

    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    margins = payload.get("margins_kw")
    if not isinstance(margins, dict):
        raise TypeError("Malformed calibration artifact: missing 'margins_kw'")

    for source in ("ml", "seasonal_naive"):
        if source not in margins:
            raise ValueError(f"Calibration artifact missing margin for '{source}'")
        val = float(margins[source])
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid calibrated margin for '{source}': {val}")

    return payload


def calibrate_and_save(
    artifact_dir: Path = ARTIFACT_DIR,
    quantile: float = UNCERTAINTY_QUANTILE,
    stride_hours: int = 6,
) -> dict[str, Any]:
    """Calibrate separate 95th-percentile margins for RF and Seasonal Naive."""
    model_path = artifact_dir / MODEL_ARTIFACT_PATH.name
    metadata_path = artifact_dir / MODEL_METADATA_PATH.name
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact missing at {model_path}. Run `python -m ml.train` first."
        )

    model = joblib.load(model_path)
    feature_columns = tuple(FEATURE_COLUMNS)
    model_version = MODEL_VERSION
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_columns = tuple(meta.get("feature_columns", FEATURE_COLUMNS))
        model_version = str(meta.get("model_version", MODEL_VERSION))

    df, sim_metadata = load_verified_simulation_data()
    splits = compute_chronological_splits(len(df))
    wx_cal_df = build_weather_calendar_features(df)
    baseline_series = df["actual_baseline_kw"].to_numpy(dtype=float)

    calib_origins = np.arange(
        splits.val_select_end,
        splits.val_end - HORIZON_HOURS + 1,
        stride_hours,
        dtype=int,
    )
    if len(calib_origins) == 0:
        raise ValueError("Calibration slice too short for 24h rolling origins")

    y_true = np.array(
        [baseline_series[t0 : t0 + HORIZON_HOURS] for t0 in calib_origins],
        dtype=float,
    )

    rf_preds = recursive_forecast_batch(
        model=model,
        weather_calendar_df=wx_cal_df,
        baseline_series=baseline_series,
        origin_indices=calib_origins,
        horizon_hours=HORIZON_HOURS,
        feature_columns=feature_columns,
    )
    naive_preds = seasonal_naive_batch(
        baseline_series=baseline_series,
        origin_indices=calib_origins,
        horizon_hours=HORIZON_HOURS,
    )

    rf_margin = calibrate_one_sided_margin(y_true, rf_preds, quantile=quantile)
    naive_margin = calibrate_one_sided_margin(y_true, naive_preds, quantile=quantile)

    rf_cal_cov = empirical_upper_coverage(y_true, rf_preds, rf_margin)
    naive_cal_cov = empirical_upper_coverage(y_true, naive_preds, naive_margin)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "model_version": model_version,
        "quantile": quantile,
        "margins_kw": {
            "ml": rf_margin,
            "seasonal_naive": naive_margin,
        },
        "calibration_coverage": {
            "ml": round(rf_cal_cov, 4),
            "seasonal_naive": round(naive_cal_cov, 4),
        },
        "calibration_period": {
            "start": str(df.loc[splits.val_select_end, "timestamp"]),
            "end": str(df.loc[splits.val_end - 1, "timestamp"]),
            "origin_count": len(calib_origins),
            "slot_sample_count": int(y_true.size),
            "stride_hours": stride_hours,
        },
        "dataset_sha256": sim_metadata["dataset_sha256"],
        "calibrated_at_utc": datetime.now(UTC).isoformat(),
        "interpretation_note": (
            "Empirical quantile calibration over historical validation residuals; "
            "it provides a calibrated historical upper margin and does not represent "
            "a mathematical guarantee of future coverage under distribution shift."
        ),
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / CALIBRATION_ARTIFACT_PATH.name
    out_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entry point for uncertainty calibration."""
    payload = calibrate_and_save()
    print("=" * 60)
    print("FROSTGRID UNCERTAINTY CALIBRATION SUMMARY")
    print("=" * 60)
    print(f"Target quantile:          {payload['quantile']}")
    print(f"Calibration origins:      {payload['calibration_period']['origin_count']}")
    print(f"Calibration slot samples: {payload['calibration_period']['slot_sample_count']}")
    print(f"ML margin (kW):           {payload['margins_kw']['ml']} "
          f"(calib coverage={payload['calibration_coverage']['ml']:.4f})")
    print(f"Seasonal Naive margin:    {payload['margins_kw']['seasonal_naive']} "
          f"(calib coverage={payload['calibration_coverage']['seasonal_naive']:.4f})")
    print(f"Saved calibration:        {CALIBRATION_ARTIFACT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
