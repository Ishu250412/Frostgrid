# FrostGrid — Claude Code instructions (Member 3: Optimisation, Simulation, Frontend, Tests)

## Project
FrostGrid (Team Null Hypothesis, AWS hackathon, 17–20 Dec 2026). A winter energy system for a simulated
hostel: an ML model forecasts non-controllable baseline demand, then an optimiser schedules flexible
appliances (geysers, laundry, etc.) so total load stays under facility capacity. Flow:
Forecast → Optimise → Validate → Publish → Monitor → Replan. AWS (Lambda, Step Functions, DynamoDB,
API Gateway, Amplify) is owned by Member 1. ML forecasting is owned by Member 2 (Jay).

**I am Member 3. I own:** `optimisation/` (including the test scenarios in `optimisation/scenarios/`),
`frontend/`, and tests for them in `tests/`.
Do not edit `ml/`, `backend/`, `infrastructure/` or `simulation/` (the ML team's package) unless I ask
explicitly.

## Source of truth
`docs/ML_INTERFACE_CONTRACT.md` is the agreed interface. When anything conflicts with it, follow the
contract. Read it before changing any data model.

## Fixed configuration (v1)
- Facility `hostel-01`, capacity 60 kW (configurable), timezone Asia/Kolkata
- 24 slots × 60 minutes; slot timestamps are offset-aware and mark the START of the hour
- Units: kW and kWh in JSON; schema_version "1.0"

## Core rules for the optimiser (must never be violated)
1. Per slot t: `safe_baseline = baseline_kw + uncertainty_kw`;
   constraint `safe_baseline + Σ power_kw of appliances running in t ≤ capacity_kw`.
2. The appliance list holds FLEXIBLE loads only. Essential loads are already in the baseline:
   never schedule them again, never reduce/clip baseline or uncertainty to make a schedule fit.
3. If `safe_baseline > capacity` in any slot, it is a baseline overload: report those slots explicitly.
   No flexible load may be placed there. A forecast above capacity is valid data, not a validation error.
4. Solver works in integer WATTS. Convert kW→W; round safe baseline UP (ceil), capacity DOWN (floor).
5. Every appliance gets exactly `required_slots` slots within `[earliest_slot, latest_slot]`
   (zero-based, latest inclusive). `interruptible: false` ⇒ contiguous slots (use start-time variables).
6. Every schedule passes the independent validator (`optimisation/validator.py`) before being returned
   as OPTIMAL/FEASIBLE. A failed or invalid schedule is never returned as active.
7. Fallback chain: MILP (5 s limit) → greedy (if valid) → status INFEASIBLE/ERROR with a reason.
   Never retry an infeasible problem as if it were a transient error.
8. Never fabricate metrics. Unavailable metrics are `null`. `peak_reduction_percent` is null if original peak is 0.

## Appliance input (contract + one agreed addition)
```json
{"appliance_id": "geyser-01", "power_kw": 10.0, "required_slots": 1, "earliest_slot": 0,
 "latest_slot": 3, "requested_slot": 0, "priority": "high", "essential": false, "interruptible": false}
```
- `priority`: "low" | "medium" | "high"
- `requested_slot` (ADDED, default = earliest_slot): when the user would run it uncontrolled.
  Used for the uncontrolled baseline and the delay penalty. Confirm with team before relying on it elsewhere.
- Reject an appliance with `essential: true` in the flexible list (it belongs in baseline).
- Scenario config (`optimisation/scenarios/`) stores windows as LOCAL clock hours (Asia/Kolkata):
  `earliest_hour`, `latest_hour` (inclusive; `latest < earliest` crosses midnight; a 24-hour window
  means any hour), `requested_hour`. `appliances_for_forecast(specs, forecast)` maps them to slot
  indices relative to the forecast's first timestamp, clips windows that fall outside the 24-hour
  horizon and reports what it clipped (dropping, and reporting, any that no longer fit). Always go
  through it: never hard-code slot indices that assume a 06:00 start.

## Schedule output (contract)
Fields: schema_version, facility_id, forecast_id, schedule_version, status
(OPTIMAL | FEASIBLE | INFEASIBLE | ERROR), strategy (uncontrolled | greedy | milp), original_peak_kw,
optimised_peak_kw, peak_reduction_percent, capacity_violations, allocations
(one entry per appliance per operating slot: appliance_id, assigned_slot, power_kw), plus
diagnostics (overloaded_slots, solve_time_ms, objective, message).
- Peaks use POINT baseline + flexible load (before vs after, same horizon).
- capacity_violations use SAFE baseline + flexible load.

## Solver: SciPy MILP (not OR-Tools)
OR-Tools is BLOCKED on this machine (Windows Application Control, WinError 4551). Do not import
`ortools` anywhere. Use `scipy.optimize.milp` (HiGHS) with `integrality` = 1 for binary variables,
`bounds` 0–1, `LinearConstraint` for capacity/duration/peak rows, and
`options={"time_limit": time_limit_s, "disp": False}`. Map result: optimal → OPTIMAL; time limit
with a feasible solution → FEASIBLE; infeasible → INFEASIBLE; anything else → ERROR (then fall back
to greedy). Round solver values (x > 0.5) before building allocations, then validate.
- Interruptible appliance: binary x[i,t] for t in window, Σ x[i,t] = required_slots.
- Non-interruptible: binary y[i,s] per feasible start s, Σ_s y[i,s] = 1; running in t = Σ of y covering t.
- peak M is continuous: M ≥ point_baseline_t + flexible_t for every t.
- Capacity rows use the SAFE baseline in integer watts.

## Objective (MILP)
Minimise `α·peak + β·Σ tariff_t·flexible_energy_t + γ·Σ priority_weight_i·delay_i`, where
delay = start slot − requested_slot (≥ 0 when shifted later; use absolute value). Priority weights:
high 3, medium 2, low 1. Peak dominates (α ≫ β, γ). Tariff is a synthetic time-of-day price per slot
from the facility config (`optimisation/scenarios/tariff.py`), not from the forecast.

## Layout
```
optimisation/  models.py  problem.py  uncontrolled.py  greedy.py  milp.py  validator.py  metrics.py  scheduler.py
optimisation/scenarios/  hostel.py  scenarios.py  tariff.py   (simulated hostel, tariff, named scenarios)
scripts/       benchmark.py
tests/         test_problem.py  test_greedy.py  test_milp.py  test_validator.py  test_scenarios.py
               test_benchmark.py  test_metrics.py  test_ml_integration.py
tests/fixtures/  forecast_normal.json  forecast_cold_wave.json  forecast_overload.json  appliances.json
frontend/      React + Vite + Tailwind + Recharts
```
Public entry point: `optimisation.scheduler.optimise(forecast: dict, appliances: list[dict],
tariff: list[float] | None = None, strategy: str = "milp", time_limit_s: float = 5.0) -> dict`.
It takes and returns plain JSON-compatible dicts, so Member 1 can call it from Lambda.

Regenerate generated files from the repo root (never edit them by hand):
- Fixtures: `python -m optimisation.scenarios.scenarios` (writes `tests/fixtures/`)
- Benchmark: `python -m scripts.benchmark` (writes `docs/benchmark.md`, `frontend/src/mock/*.json`)
- `simulation/` at the repo root is the ML team's package; do not import from it or edit it.

## Stack and conventions
- Python 3.13, Windows dev (PowerShell). Use only libraries with Python 3.13 wheels; Lambda runtime is python3.13. Libraries: scipy (MILP), pydantic v2, numpy, pytest. No ortools. Pin versions in
  `optimisation/requirements.txt`.
- Type hints everywhere, small pure functions, no global state, deterministic output
  (HiGHS is deterministic for a given input; break ties by slot index and appliance_id).
- Simulated/synthetic data must be labelled `"source": "simulation"`.
- Frontend: function components, Recharts, Tailwind. Data comes from `src/api.js`, which reads
  mock JSON from `src/mock/` when `VITE_API_BASE_URL` is unset, else calls the backend API
  (`GET /facilities/{id}/forecast`, `/schedule`, `/metrics`, `/events`; `POST /optimise`, `/simulate`).
- Never commit credentials, `.env`, or large datasets.

## Contract test scenarios (must pass)
| Scenario | baseline / margin / capacity | Expect |
|---|---|---|
| Normal | 25 / 3 / 60 | 32 kW available |
| Cold wave | 40 / 5 / 60 | 15 kW available |
| Near capacity | 52 / 5 / 60 | 3 kW available |
| Baseline overload | 65 / 5 / 60 | slot reported overloaded, no flexible load there |
| Invalid input (NaN, wrong slot count, unsupported version) | — | rejected with clear error |

## Working style
- Before writing code for a step, briefly state the plan and the files you'll touch.
- After changes, run `python -m pytest -q` (pytest.exe is blocked on this machine; venv is in `venv/`) and fix failures before saying a step is done.
- Don't invent results or numbers in docs; report what tests/benchmarks actually produce.
