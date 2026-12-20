# FrostGrid

**Predict demand. Optimise energy. Protect warmth.**

An uncertainty-aware energy demand forecasting and intelligent appliance-scheduling platform for hostels, residential communities and small facilities.

Built by **Team Null Hypothesis** for **AWS × WeMakeDevs Winter Hacks 2026**.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-Random%20Forest-F7931E)
![SciPy](https://img.shields.io/badge/Optimisation-SciPy%20%2F%20HiGHS-164194)
![React](https://img.shields.io/badge/Frontend-React-61DAFB?logo=react&logoColor=black)
![AWS](https://img.shields.io/badge/AWS-EC2-FF9900)

[Architecture](#system-architecture) · [Machine Learning](#machine-learning) · [Optimisation](#mathematical-optimisation) · [Results](#experimental-results) · [Setup](#quickstart) · [Team](#team)

## The Problem

Winter electricity demand can surge when geysers, heaters and other appliances operate simultaneously. Facilities with limited electrical capacity face overload risk, expensive peak consumption and manual scheduling decisions.

FrostGrid goes beyond monitoring: it **forecasts non-controllable demand, estimates remaining capacity, and computes a feasible schedule for flexible appliances**, while adapting to changes in weather, capacity and execution state.

## Key Results

| Metric | Result |
|---|---:|
| Historical weather observations | **157,824** across six Indian cities |
| Forecast error reduction vs. seasonal naive | **45.9%** |
| Winter forecast error reduction | **58.2%** |
| Maximum peak reduction in scheduling benchmarks | **36.76%** |
| Cold-wave capacity violation slots | **4 → 0** |
| Midday replanning violation slots | **2 → 0** |

*Forecast results use synthetic demand targets and historical realised weather. Scheduling results use deterministic mock forecast scenarios, not measured electricity savings or physical device execution.*

## System Architecture

```mermaid
flowchart LR
    A["Historical weather + simulated demand"] --> B["Train and calibrate Random Forest"]
    B --> C["Model artifacts"]
    D["Recent observations + future weather"] --> E["24-hour inference"]
    C --> E
    E --> F["Baseline + uncertainty + capacity"]
    G["Appliance requests"] --> H["SciPy MILP scheduler"]
    F --> H
    H --> I["Schedule validation"]
    I --> J["FastAPI response"]
    I --> K["Benchmark JSON"]
    K --> L["React dashboard"]
    M["Updated forecast and appliance state"] --> H
```

**Decision loop:** Observe → Predict → Assess risk → Optimise → Validate → Publish → Replan.

| Layer | Technology |
|---|---|
| Data and simulation | Python, pandas, NumPy, Open-Meteo |
| Forecasting | scikit-learn, Random Forest, joblib |
| Optimisation | SciPy MILP, HiGHS |
| Backend | FastAPI, Pydantic |
| Frontend | React, Vite, Tailwind CSS, Recharts |
| Cloud | Amazon EC2 |
| Testing | pytest, Ruff |

## Machine Learning

The forecasting engine predicts only the **non-controllable baseline load**; controllable appliance demand is added by the optimiser, avoiding double-counting.

- **Data:** 2023–2025 hourly historical weather for Jaipur, New Delhi, Shimla, Srinagar, Mumbai and Bengaluru; 26,304 records per city.
- **Target:** Reproducible synthetic hostel electricity demand, generated independently per location.
- **Features:** 27 weather, calendar, cyclic, geographic, lagged-demand and rolling-statistic inputs.
- **Model:** 60-tree Random Forest, maximum depth 14, trained on 109,464 supervised samples.
- **Evaluation:** Chronological 70/15/15 train/validation/test split; separate model selection and uncertainty calibration; leakage-safe per-location features.
- **Inference:** Recursive 24-hour forecast using up to 168 hours of history, with seasonal-naive fallback where supported.

### Uncertainty-Aware Forecasting

For predicted baseline demand $\widehat B_t$, calculate a non-negative upper uncertainty margin $u_i$ from the 95th percentile of signed validation residuals in region $i$:

$$
u_i=\max(0,Q_{0.95}(B-\widehat B))
$$

The optimiser receives conservative baseline and headroom:

$$
S_t=\widehat B_t+u_i,\qquad H_t=C_t-S_t
$$

Here $C_t$ is facility capacity. Negative headroom indicates baseline overload risk. Regional margins, a conservative unknown-location fallback and empirical coverage are documented in the [ML model card](ml/MODEL_CARD.md).

## Mathematical Optimisation

The scheduler uses `scipy.optimize.milp` (HiGHS) to jointly allocate appliances across hourly slots. For each appliance, power $p_i$, required runtime $d_i$, priority, permissible window and interruptibility are inputs.

Binary running indicators $x_{i,t}$ represent selected operating slots. Non-interruptible requests use contiguous block-start variables.

For eligible slots, the constraints include:

$$
\sum_t x_{i,t}=d_i
$$

$$
\widehat B_t+u_t+F_t+\sum_i p_i x_{i,t}\le C_t
$$

where $F_t$ is locked load from an existing schedule. Non-interruptible appliances must run continuously within their allowed window. Power is conservatively converted to integer watts.

The objective minimises the point-load peak $M$ first, then balances tariff cost and priority-weighted start displacement:

$$
\min\; M+\beta\,\mathrm{Cost}+\gamma\,\mathrm{Delay}
$$

The implementation normalises the secondary terms so they cannot outweigh a one-watt peak improvement. An independent validator checks the resulting schedule.

The solver reports optimal, feasible, infeasible or error outcomes; unavoidable essential-load overload is flagged instead of hidden.

**Rolling-horizon replanning:** When the forecast changes, lock in-progress non-interruptible work and optimise the remaining requests. Compare against uncontrolled and greedy strategies.

## Experimental Results

### Forecasting Performance

Held-out chronological test: July–December 2025, six cities, 47,088 overlapping forecast slots.

| Metric | Seasonal Naive | Multi-region RF |
|---|---:|---:|
| MAE (kW) | 2.3402 | **1.2657** |
| RMSE (kW) | 3.3899 | **1.7730** |
| WAPE | 10.16% | **5.50%** |
| Winter MAE (kW) | 3.0437 | **1.2718** |

The model achieved **96.53% empirical pooled upper-bound coverage**.

A separate model trained without Shimla achieved 1.4920 kW MAE on held-out Shimla versus 2.6476 kW for seasonal naive.

The multi-region model artifact is approximately 13.38 MiB.

### Optimisation Performance

Deterministic scheduling scenarios compare point-load peaks and uncertainty-aware violation counts.

| Scenario | Uncontrolled Peak | MILP Peak | Reduction | Violations |
|---|---:|---:|---:|---:|
| Normal | 58.0 kW | 39.0 kW | 32.76% | 1 → 0 |
| Cold wave | 67.9 kW | 46.1 kW | 32.11% | 4 → 0 |
| Simultaneous geysers | 68.0 kW | 43.0 kW | 36.76% | 3 → 0 |
| Reduced capacity | 58.0 kW | 39.0 kW | 32.76% | 4 → 0 |
| Essential-load increase | 70.5 kW | 58.2 kW | 17.45% | 4 → 2 |
| Greedy trap | 58.0 kW | 45.9 kW | 20.86% | 1 → 0 |

In the midday cold-wave experiment, replanning reduces the updated peak from 58.9 kW (retaining the old schedule) to 51.1 kW and eliminates two violation slots while preserving running laundry.

In the full baseline-overload benchmark, flexible scheduling is explicitly infeasible.

See the [forecast evaluation report](ml/artifacts/multiregion_evaluation_report.json) and [optimisation benchmark](docs/benchmark.md). These are separate experiments; the scheduling improvement should not be attributed solely to the ML model.

## AWS Deployment

FrostGrid uses **Amazon EC2** as its cloud deployment environment.

EC2 provides a CPU-based runtime suitable for the FastAPI service, serialized forecasting models and SciPy/HiGHS solver.

The application can run on the instance with the same Python requirements and model artifacts as local development. The backend handles inference and scheduling together through HTTP endpoints, and the frontend can be built as a static Vite application.

### Why Amazon EC2?

- Compatible with Python scientific computing libraries.
- Hosts machine learning inference and mathematical optimisation.
- Supports centralized API execution.
- Enables deployment without requiring specialised GPU infrastructure.
- Provides a foundation for future cloud monitoring, scaling and persistent storage.

## Quickstart

### Prerequisites

- Python 3.12
- Git
- Node.js and npm

### 1. Clone the Repository

```bash
git clone https://github.com/Ishu250412/Frostgrid.git
cd Frostgrid
python -m venv .venv
```

Activate the environment.

**Windows CMD:**

```bat
.venv\Scripts\activate.bat
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r ml/requirements-dev.txt -r optimisation/requirements.txt -r backend/requirements.txt
python -m pip check
```

### 2. Start the Backend

```bash
python -m uvicorn backend.app.main:app --port 8000
```

Visit http://localhost:8000/docs to explore the interactive API documentation.

| Method | Route |
|---|---|
| GET | `/api/v1/health` |
| POST | `/api/v1/forecast` |
| POST | `/api/v1/forecast/scenario` |
| POST | `/api/v1/optimise` |
| POST | `/api/v1/optimise/scenario` |

Example request body for `POST /api/v1/optimise/scenario`:

```json
{
  "scenario": "cold_wave",
  "seed": 42,
  "strategy": "milp",
  "time_limit_s": 5.0
}
```

If generated data are missing, follow the [data preparation instructions](data/README.md) and [simulation guide](simulation/README.md).

### 3. Start the Frontend

In a separate terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the URL printed by Vite.

The dashboard defaults to bundled benchmark JSON. The optional live adapter requires compatible facility read endpoints; the scenario POST API connects the forecasting and scheduling modules directly.

### 4. Testing and Reproducibility

From the repository root:

```bash
python -m pytest ml/tests -v
python -m pytest tests -v
python -m ruff check ml simulation data
python -m scripts.benchmark
```

For data acquisition, model retraining and calibration, see [ML documentation](ml/README.md).

The final audited ML branch recorded 41 passing tests. Rerun the merged system's tests and frontend build in your deployment environment.

## Repository Structure

```text
Frostgrid/
├── backend/         # FastAPI service and integration
├── data/            # Acquisition, preparation, metadata
├── simulation/      # Synthetic energy and scenarios
├── ml/              # Forecasting and uncertainty
├── optimisation/    # Scheduling and replanning
├── frontend/        # React dashboard
├── infrastructure/  # Deployment configuration
├── contracts/       # Reserved shared contracts
├── docs/            # Technical documentation
├── scripts/         # Benchmark generation
└── tests/           # Project tests
```

## Limitations and Future Scope

- Electricity demand is simulated; real metering and device control require further validation.
- The primary model evaluation uses realised historical weather. Empirical uncertainty margins are not deterministic safety guarantees.
- Essential baseline overload may require additional capacity or manual intervention.
- Future integration with IoT devices and smart meters.
- Live dashboard integration, persistent schedule storage, authentication and automated cloud deployment.
- Further evaluation across summer conditions and additional geographical regions.

## Team

**Team Null Hypothesis**

| Member | Contribution |
|---|---|
| [Ishu Khandelwal](https://github.com/Ishu250412) — Team Lead | Backend, API integration, AWS deployment |
| [Jay Kumar](https://github.com/kumarjay-27) | Data engineering, simulation, machine learning and uncertainty calibration |
| [Deeksha Singhvi](https://github.com/deeksha-boop) | Mathematical optimisation, replanning, frontend and benchmarks |

## Acknowledgements

- Weather data by [Open-Meteo](https://open-meteo.com/).
- Built with scikit-learn, SciPy/HiGHS, FastAPI and React.
- Cloud infrastructure: Amazon Web Services.
- AI-assisted development: ChatGPT, Claude and Antigravity.

---

**FrostGrid — Turning forecasts into constraint-aware energy decisions.**