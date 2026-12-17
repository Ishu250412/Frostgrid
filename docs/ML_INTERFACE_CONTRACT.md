# FrostGrid — ML Interface & Integration Contract
**Team Null Hypothesis | Prepared by Jay Kumar | v1.0 proposed**

Planning specification only. Implementation, fixtures and executable schemas will be created after the official hackathon opening. All values below are illustrative, not measured results.

## 1. Scope and dependencies

The Data & ML module forecasts non-controllable electricity demand and provides an uncertainty margin. It does not schedule appliances, publish schedules or implement AWS infrastructure.

| Workstream | What I will provide | What I require |
|---|---|---|
| Optimisation | Forecast response, mock forecast, uncertainty semantics, validation rules | Confirmation of slot duration, capacity semantics and which loads are flexible versus baseline |
| Backend / simulation | Local prediction function, input/output format, structured errors | Facility configuration, recent actual baseline observations, forecast trigger and simulation feedback |
| AWS integration | Model artifact, metadata, pinned inference dependencies, local inference instructions | Compatible Python runtime, artifact-loading configuration, runtime request assembly and cloud smoke-test feedback |
| Frontend | Forecast fields, source labels, units and evaluation metrics | No direct dependency for model training; use backend API for runtime data |

Model training can proceed independently using local data. Live inference integration requires the agreed inputs below; mock inputs can be used until runtime services are ready.

## 2. Common configuration

| Parameter | Proposed MVP value |
|---|---|
| Facility | Simulated hostel (`hostel-01`) |
| Occupancy | 200 (simulation assumption) |
| Capacity | 60 kW (configurable) |
| Horizon | 24 hours |
| Slot duration | 60 minutes |
| Timezone | Asia/Kolkata |
| Power / energy | kW / kWh |
| Exchange format | JSON, schema version `1.0` |

A timestamp identifies the start of an hourly interval; power is the average over that interval. Timestamps must include UTC offsets. All modules must use the same slot boundaries. Capacity is configured, not predicted. For v1, capacity is constant across the horizon; per-slot capacity changes require an agreed extension.

**Baseline definition:** all non-controllable demand, including essential loads already operating. Flexible appliance demand must be excluded from baseline observations and predictions. Do not schedule a load again if it is already included in baseline. Aggregate meter readings cannot be treated as baseline without defensible separation.

## 3. ML input contract — runtime request

Proposed local interface: `generate_forecast(request) -> forecast_response`, exposed from `ml/predict.py`. The AWS adapter invokes this interface; it handles cloud storage, transport and orchestration separately.

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "forecast_start": "2026-12-18T06:00:00+05:30",
  "timezone": "Asia/Kolkata",
  "slot_minutes": 60,
  "horizon_hours": 24,
  "capacity_kw": 60.0,
  "recent_observations": [
    {"timestamp": "2026-12-18T05:00:00+05:30", "actual_baseline_kw": 25.0}
  ],
  "future_weather": [
    {"timestamp": "2026-12-18T06:00:00+05:30", "temperature_c": 8.0}
  ]
}
```

Arrays are shortened for readability. This is not a valid complete runtime fixture.

| Field | Requirement |
|---|---|
| schema_version, facility_id | Required nonempty strings; supported version `1.0` |
| forecast_start | Required offset-aware, hour-aligned timestamp; first forecast slot |
| timezone | Required; Asia/Kolkata for MVP |
| slot_minutes, horizon_hours | Required integers; 60 and 24 for v1 |
| capacity_kw | Required finite positive number |
| recent_observations | Ordered, unique hourly records strictly before forecast_start; provide 168 contiguous hours ending one hour before forecast_start for normal inference |
| actual_baseline_kw | Finite nonnegative number, excluding flexible loads |
| future_weather | 24 ordered hourly records aligned with forecast horizon for normal ML inference |
| temperature_c | Finite number in Celsius; negative temperatures permitted |
| humidity_pct | Optional weather field, 0–100 if supplied; not required by MVP model |

The 168-hour history is a proposed integration buffer for lag features; the final model metadata will specify its exact feature requirements. Seasonal naive requires at least the preceding 24 complete hourly observations. No future actual consumption may enter inference features. Missing weather or insufficient ML history can trigger the seasonal fallback; insufficient fallback history returns an error. Runtime weather acquisition/caching and observation retrieval belong to the runtime adapter, not the local predictor.

## 4. ML output contract — forecast response

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "forecast_id": "fc-001",
  "model_version": "rf-v1",
  "forecast_source": "ml",
  "generated_at": "2026-12-18T06:00:00+05:30",
  "slot_minutes": 60,
  "horizon_hours": 24,
  "forecast": [
    {"timestamp": "2026-12-18T06:00:00+05:30", "baseline_kw": 25.0, "uncertainty_kw": 3.0, "capacity_kw": 60.0},
    {"timestamp": "2026-12-18T07:00:00+05:30", "baseline_kw": 35.0, "uncertainty_kw": 4.0, "capacity_kw": 60.0}
  ]
}
```

The example is abbreviated; the actual successful response contains exactly 24 contiguous records.

| Field | Type / meaning |
|---|---|
| schema_version | String; `1.0` |
| facility_id | String; same as request |
| forecast_id | Unique string identifying this forecast; retain in schedules and logs |
| model_version | String identifying model or fallback version |
| forecast_source | Enum: `ml`, `seasonal_naive`, `mock` |
| generated_at | Offset-aware timestamp of prediction generation |
| slot_minutes, horizon_hours | Integers; same as request |
| forecast | Array of 24 ordered, unique, contiguous slots |
| timestamp | Slot start, aligned with request |
| baseline_kw | Finite nonnegative predicted non-controllable load |
| uncertainty_kw | Finite nonnegative additive upper-demand margin |
| capacity_kw | Finite positive configured capacity |

Mock responses must use `forecast_source: mock`. Seasonal fallback must use `seasonal_naive` and its own version and calibrated margin. Never silently substitute zero uncertainty for unavailable calibration. Reject malformed data, NaN, infinity and unsupported versions. A forecast exceeding capacity is valid data indicating risk, not a validation error.

## 5. How optimisation consumes the forecast

For each slot t:

```text
safe_baseline_kw = baseline_kw + uncertainty_kw
available_kw = capacity_kw - safe_baseline_kw
scheduled_flexible_kw = sum(power_kw of appliances assigned to slot t)
constraint: safe_baseline_kw + scheduled_flexible_kw <= capacity_kw
```

Example: capacity 60, baseline 35, uncertainty 4 → available flexible capacity 21 kW. A negative available capacity means the conservative baseline constraint is infeasible even without flexible appliances. Report this explicitly; do not hide it by clipping the baseline or margin. The margin reduces forecast-related risk but does not guarantee physical safety or 95% whole-day reliability.

Optimisation owns appliance duration, allowed windows, priorities, contiguity, capacity constraints, schedule validation and replanning. It should not depend on model internals.

## 6. Companion appliance and schedule interfaces

These are proposed integration examples for the other workstreams; they do not form part of the ML prediction request.

Appliance request:

```json
{
  "appliance_id": "geyser-01",
  "power_kw": 10.0,
  "required_slots": 1,
  "earliest_slot": 0,
  "latest_slot": 3,
  "priority": "high",
  "essential": false,
  "interruptible": false
}
```

Slot indices are zero-based relative to the forecast start; latest_slot is inclusive. Non-interruptible appliances require contiguous operating slots. Essential loads already included in baseline must not be passed as additional scheduled demand. For v1, the appliance list represents flexible loads only; priority enum proposed: low, medium, high. Any separately modelled mandatory load requires explicit agreement to prevent double-counting.

Schedule response example (illustrative values, not benchmark results):

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "forecast_id": "fc-001",
  "schedule_version": 1,
  "status": "FEASIBLE",
  "original_peak_kw": 82.0,
  "optimised_peak_kw": 57.0,
  "peak_reduction_percent": 30.49,
  "capacity_violations": 0,
  "allocations": [
    {"appliance_id": "geyser-01", "assigned_slot": 2, "power_kw": 10.0}
  ]
}
```

One allocation per appliance per operating slot. The example allocation is abbreviated. Proposed statuses: OPTIMAL, FEASIBLE, INFEASIBLE, ERROR. A timeout with a validated feasible solution may return FEASIBLE; otherwise use a validated fallback or explicit failure. Failed schedules must not be published as active; unavailable metrics should be null, not fabricated. Peak metrics compare point-forecast baseline plus flexible loads before/after over the same horizon; capacity violations use the conservative baseline plus flexible loads. Report actual measured/simulated overload separately. Peak reduction is null if original peak is zero. Replanning should use the new forecast ID and preserve already executed or locked operations.

## 7. Simulation feedback / telemetry

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "timestamp": "2026-12-18T06:00:00+05:30",
  "actual_baseline_kw": 28.0,
  "actual_flexible_kw": 10.0,
  "actual_total_kw": 38.0,
  "source": "simulation"
}
```

The timestamp refers to the completed interval; only completed intervals are eligible as recent observations. Values must be finite and nonnegative, and total must equal baseline plus flexible demand within numerical tolerance. The simulator/backend supplies this feedback to runtime inference. Simulated data must be labelled. No physical meter or appliance control is assumed.

## 8. Error interface

```json
{
  "schema_version": "1.0",
  "facility_id": "hostel-01",
  "error_code": "INSUFFICIENT_HISTORY",
  "message": "Not enough complete hourly observations for fallback.",
  "retryable": false
}
```

Proposed codes: INVALID_REQUEST, UNSUPPORTED_SCHEMA, INSUFFICIENT_HISTORY, WEATHER_UNAVAILABLE, MODEL_UNAVAILABLE, CALIBRATION_UNAVAILABLE, INFERENCE_FAILED. Return an error only when no valid forecast can be produced. `retryable` indicates whether retrying the same request may resolve a transient failure; missing inputs require correction. The backend/AWS adapter maps errors to transport status and handles bounded retries. Do not optimise using an error payload.

## 9. Data & ML implementation and handoff

- Seasonal naive benchmark and Random Forest candidate; choose using chronological validation, report held-out test results.
- Historical demand and weather preprocessing, calendar/temperature/lag features, leakage-safe 24-hour forecasting.
- Chronological 70/15/15 train/validation/test split; MAE, RMSE, WAPE (undefined for zero denominator), peak underprediction and uncertainty coverage.
- Nonnegative upper residual quantile from validation data (initial target: 95th percentile), separately calibrated for fallback; not a guaranteed coverage level.
- Public dataset provenance/licence and simulation assumptions documented separately. Dataset choice remains subject to suitability and availability.
- Local callable, trained artifact if applicable, preprocessing, model metadata, uncertainty parameters, pinned inference dependencies, sample input/output, evaluation report, tests and inference instructions.
- Metadata includes model version, feature list, required history, training dates, Python and library versions, data source and metrics. Load only trusted serialized artifacts.

My local environment is Python 3.12.6 on Windows with scikit-learn, Pandas, NumPy, Pydantic and Pytest. AWS runtime compatibility and Linux inference must be tested separately. AWS-specific handlers, IAM, storage, deployment and orchestration are outside the local ML module.

## 10. Repository and integration checkpoints

Proposed shared locations (create after opening):

```text
contracts/forecast_request.schema.json
contracts/forecast.schema.json
contracts/facility.schema.json
contracts/appliance.schema.json
contracts/schedule.schema.json
contracts/telemetry.schema.json
contracts/error.schema.json
contracts/openapi.yaml
tests/fixtures/forecast_request.json
tests/fixtures/forecast_normal.json
tests/fixtures/forecast_cold_wave.json
tests/fixtures/forecast_overload.json
ml/predict.py
ml/requirements.txt
docs/ML_DOCUMENTATION.md
```

The contract files are shared interfaces. Coordinate breaking changes before implementation, update fixtures and consumers together, and increment the schema version when compatibility breaks. Use mock fixtures to develop independently. Do not commit credentials or large raw datasets.

| Scenario | Baseline / margin / capacity (kW) | Expected integration behaviour |
|---|---|---|
| Normal | 25 / 3 / 60 | 32 kW available |
| Cold wave | 40 / 5 / 60 | 15 kW available |
| Near capacity | 52 / 5 / 60 | 3 kW available |
| Baseline overload | 65 / 5 / 60 | Infeasible conservative constraint |
| Missing weather | — | Valid seasonal fallback or explicit error |
| Invalid input | — | Structured error; no optimisation |
| Unexpected actual demand | — | New forecast/replan using completed telemetry |


Before implementation, confirm facility/load classification, 24 hourly slots, history availability, runtime weather/telemetry ownership, Python runtime compatibility, appliance/schedule semantics and repository paths. The proposed values and interfaces are design decisions, not confirmed team agreements. No trained model, measured accuracy, cloud deployment or executable schema is claimed by this document.
