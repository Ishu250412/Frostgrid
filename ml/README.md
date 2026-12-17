# FrostGrid Machine Learning Subsystem

## Overview

The `ml` package implements FrostGrid's non-controllable baseline electricity demand forecasting, uncertainty calibration, rolling evaluation, and validated inference API. It supports the **Predict** stage of FrostGrid's closed-loop architecture:

`Observe -> Predict -> Optimise -> Act -> Verify -> Replan`

The model predicts **non-controllable baseline demand** (`actual_baseline_kw`) for a 24-hour horizon (`24` contiguous `60`-minute slots) and attaches a calibrated one-sided 95th-percentile uncertainty margin so the downstream optimisation engine can schedule flexible appliances safely within the `60.0 kW` hostel capacity.

## Directory Structure

```text
ml/
├── config.py                  # Central facility, horizon, split, and feature configuration
├── features.py                # Leakage-safe feature pipeline & recursive 24h forecasting
├── baseline.py                # Seasonal Naive (t - 24h) benchmark and operational fallback
├── train.py                   # Chronological 70/15/15 RandomForestRegressor training
├── uncertainty.py             # One-sided 95th-percentile residual uncertainty calibration
├── evaluate.py                # Rolling 24h test evaluation, weather sensitivity & plots
├── schemas.py                 # Pydantic v2 request, response, and error contracts
├── predict.py                 # Production callable `generate_forecast(request)`
├── demo.py                    # End-to-end runnable pipeline demonstration
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Development, plotting, linting, and testing dependencies
├── artifacts/
│   ├── baseline_rf_model.joblib
│   ├── model_metadata.json
│   ├── uncertainty_calibration.json
│   ├── evaluation_report.json
│   └── plots/*.png
└── tests/                     # Automated pytest suite
```

## Installation

From the repository root:

```bash
pip install -r ml/requirements-dev.txt
```

For runtime inference only:

```bash
pip install -r ml/requirements.txt
```

> **Artifacts Note:** Trained model (`ml/artifacts/baseline_rf_model.joblib`, `6.419 MB`), metadata, and calibration artifacts are committed in `ml/artifacts/` so teammates can call `generate_forecast(...)` immediately after cloning, or regenerate them from scratch using the commands below.

## Reproducible End-to-End Commands

Run all commands from the repository root:

```bash
# 1. Acquire & validate historical Jaipur weather (2023-2025, 26,304 rows)
python -m data.download_weather

# 2. Preprocess weather features & verify SHA-256 checksums
python -m data.prepare_data

# 3. Generate synthetic hostel electricity demand & named scenarios
python -m simulation.generator
python -m simulation.scenarios

# 4. Train Random Forest model (chronological 70% train / 15% val / 15% test)
python -m ml.train

# 5. Calibrate one-sided 95% uncertainty margins (ML & Seasonal Naive)
python -m ml.uncertainty

# 6. Evaluate against Seasonal Naive on untouched chronological test split
python -m ml.evaluate

# 7. Run minimal end-to-end demo (data -> sim -> train -> calib -> forecast)
python -m ml.demo
```

## Quality & Testing Commands

```bash
python -m ruff check ml simulation data
python -m compileall ml simulation data
python -m pytest ml/tests -v
python -m pytest ml/tests --cov=ml --cov=simulation --cov=data --cov-report=term-missing
```

## Model Performance Summary (Test Split: 654 Rolling 24h Origins, 15,696 Slots)

> **Conditional Weather Note:** Primary evaluation uses realised Open-Meteo historical weather over each 24-hour horizon (`conditional_on_perfect_weather_information: true`). Weather forecast error sensitivity is documented separately below and in [MODEL_CARD.md](MODEL_CARD.md).

| Metric | Random Forest (24h Recursive) | Seasonal Naive (`t - 24h`) |
|---|---:|---:|
| MAE (kW) | **1.2427** | 2.0896 |
| RMSE (kW) | **1.6995** | 2.8512 |
| WAPE | **0.0629** | 0.1057 |
| Mean Bias (kW) | 0.0316 | -0.0010 |
| Winter MAE (kW) | **1.1472** | 2.1654 |
| High-Demand MAE (>= 85th pct) | **1.6393** | 2.4371 |
| Peak Underprediction Mean (kW) | **1.6662** | 1.9614 |
| Calibrated 95% Margin (kW) | **2.6766** | 5.6228 |
| Empirical Test Coverage | **96.46%** | 97.79% |

## Artifact Footprint & Runtime

- Jaipur baseline model (`ml/artifacts/baseline_rf_model.joblib`): **6.419 MB** (`6,731,257 bytes`), training ~13.6 s
- Multi-region 6-city model (`ml/artifacts/multiregion_rf_model.joblib`): **13.378 MB** (`14,028,225 bytes`), training `54.322 s` (`109,464` supervised rows), single 24h inference `261.54 ms`, tracemalloc peak `223.58 MB`

## Multi-Region Performance Summary (6 Cities, 47,088 Test Slots)

- **Overall Multi-Region RF:** MAE **`1.2657 kW`**, RMSE **`1.7730 kW`**, WAPE **`0.0550`**, Regional Coverage **`96.08%`** (vs. Seasonal Naive MAE `2.3402 kW`)
- **Jaipur Comparison (7,848 Test Slots):** Multi-Region RF MAE **`1.1927 kW`** vs. Jaipur-Only RF **`1.2409 kW`** vs. Seasonal Naive `2.0905 kW`
- **Unseen-Location Evaluation (`shimla` held out from training & calibration):** LOCO-RF MAE **`1.4920 kW`**, Coverage **`95.31%`** (vs. Seasonal Naive MAE `2.6476 kW`)

## Related Documentation

- [INTEGRATION.md](INTEGRATION.md) — Backend & optimisation integration contract, JSON payloads, and error codes
- [MODEL_CARD.md](MODEL_CARD.md) — Model provenance, assumptions, limitations, and AWS deployment notes
- [simulation/README.md](../simulation/README.md) — Hostel demand simulation methodology
- [data/README.md](../data/README.md) — Weather data acquisition and preprocessing
