"""Tests for optimisation/milp.py and optimisation/scheduler.py.

Every MILP schedule is checked by the independent validator (optimisation/validator.py).
"""

import json
import math
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import optimisation.milp as milp_module
import optimisation.scheduler as scheduler_module
from optimisation.greedy import greedy_schedule
from optimisation.metrics import peak_kw
from optimisation.milp import solve_milp
from optimisation.models import ScheduleOutcome, ScheduleResponse, to_allocations
from optimisation.problem import InputValidationError, build_problem
from optimisation.scheduler import optimise
from optimisation.validator import validate_schedule
from simulation.hostel import NUM_SLOTS, flat_forecast
from simulation.tariff import tariff_for_slots

FIXTURES = Path(__file__).parent / "fixtures"
SCENARIO_FIXTURES = [
    "normal", "cold_wave", "simultaneous_geysers", "reduced_capacity", "essential_increase",
]
PEAK_TOLERANCE_KW = 1e-9


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def scenario(name: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    fc, apps = load(f"forecast_{name}.json"), load(f"appliances_{name}.json")
    start = datetime.fromisoformat(fc["forecast"][0]["timestamp"])
    return fc, apps, tariff_for_slots(start, len(fc["forecast"]))


def forecast(baseline: float, uncertainty: float, capacity: float = 60.0) -> dict[str, Any]:
    return flat_forecast(baseline, uncertainty, capacity, forecast_id="fc-test", scenario="test")


def appliance(app_id: str = "app", **kw: Any) -> dict[str, Any]:
    base = {"appliance_id": app_id, "power_kw": 10.0, "required_slots": 1, "earliest_slot": 0,
            "latest_slot": 23, "priority": "medium", "essential": False, "interruptible": True}
    base.update(kw)
    return base


# --------------------------------------------------------------------------- solve_milp


@pytest.mark.parametrize("name", SCENARIO_FIXTURES)
def test_milp_passes_validator_on_every_scenario_fixture(name: str) -> None:
    fc, apps, tariff = scenario(name)
    problem = build_problem(fc, apps)
    result = solve_milp(problem, tariff)
    assert result.outcome.status == "OPTIMAL", result.outcome.message
    allocations = to_allocations(problem.appliances, result.outcome.assignment)
    assert validate_schedule(fc, apps, allocations) == []


@pytest.mark.parametrize("name", SCENARIO_FIXTURES)
def test_milp_peak_not_above_greedy_peak(name: str) -> None:
    fc, apps, tariff = scenario(name)
    problem = build_problem(fc, apps)
    greedy = greedy_schedule(problem)
    milp = solve_milp(problem, tariff).outcome
    assert greedy.status == "FEASIBLE" and milp.status == "OPTIMAL"
    assert peak_kw(problem, milp.assignment) <= peak_kw(problem, greedy.assignment) + PEAK_TOLERANCE_KW


def test_milp_reduces_peak_where_a_better_schedule_exists() -> None:
    # Two 10 kW appliances requested together: MILP must separate them (peak 20+10, not 20+20).
    fc = forecast(20.0, 2.0)
    apps = [appliance("a", requested_slot=0, earliest_slot=0, latest_slot=3),
            appliance("b", requested_slot=0, earliest_slot=0, latest_slot=3)]
    result = optimise(fc, apps)
    assert result["status"] == "OPTIMAL"
    assert result["original_peak_kw"] == 40.0
    assert result["optimised_peak_kw"] == 30.0
    assert result["peak_reduction_percent"] == 25.0


def test_milp_keeps_requested_slot_when_peak_is_unaffected() -> None:
    # Peak is equal wherever it goes; the delay term keeps it at its requested slot.
    fc = forecast(20.0, 2.0)
    result = optimise(fc, [appliance(requested_slot=5, earliest_slot=2, latest_slot=10)])
    assert [a["assigned_slot"] for a in result["allocations"]] == [5]


def test_milp_non_interruptible_runs_contiguously() -> None:
    fc = forecast(20.0, 2.0)
    apps = [appliance("blocker", power_kw=30.0, earliest_slot=3, latest_slot=3, requested_slot=3),
            appliance("laundry", power_kw=6.0, required_slots=3, earliest_slot=0, latest_slot=8,
                      interruptible=False)]
    result = optimise(fc, apps)
    assert result["status"] == "OPTIMAL"
    slots = sorted(a["assigned_slot"] for a in result["allocations"] if a["appliance_id"] == "laundry")
    assert slots == list(range(slots[0], slots[0] + 3))
    assert 3 not in slots  # sharing slot 3 with the blocker would raise the peak


def test_cold_wave_milp_has_no_capacity_violations() -> None:
    fc, apps, tariff = scenario("cold_wave")
    result = optimise(fc, apps, tariff)
    assert result["status"] == "OPTIMAL"
    assert result["strategy"] == "milp"
    assert result["capacity_violations"] == 0


# --------------------------------------------------------------------------- overload


def test_overload_fixture_reports_overloaded_slots_and_places_nothing() -> None:
    fc, apps = load("forecast_overload.json"), load("appliances.json")
    result = optimise(fc, apps)
    assert result["diagnostics"]["overloaded_slots"] == list(range(NUM_SLOTS))
    assert result["status"] == "INFEASIBLE"
    assert result["strategy"] == "milp"  # proven infeasible: not retried with greedy
    assert result["allocations"] == []
    assert "overloaded" in result["diagnostics"]["message"]


def test_partial_overload_places_nothing_in_overloaded_slots() -> None:
    fc, apps, tariff = scenario("essential_increase")
    result = optimise(fc, apps, tariff)
    overloaded = set(result["diagnostics"]["overloaded_slots"])
    assert overloaded
    assert result["status"] == "OPTIMAL"
    assert not {a["assigned_slot"] for a in result["allocations"]} & overloaded
    assert validate_schedule(fc, apps, result["allocations"]) == []


@pytest.mark.parametrize(
    ("baseline", "margin", "available_kw"),
    [pytest.param(25.0, 3.0, 32.0, id="normal"),
     pytest.param(40.0, 5.0, 15.0, id="cold_wave"),
     pytest.param(52.0, 5.0, 3.0, id="near_capacity")],
)
def test_milp_uses_exactly_the_safe_headroom(baseline: float, margin: float, available_kw: float) -> None:
    fc = forecast(baseline, margin)
    assert optimise(fc, [appliance(power_kw=available_kw)])["status"] == "OPTIMAL"
    too_big = optimise(fc, [appliance(power_kw=available_kw + 0.001)])
    assert too_big["status"] == "INFEASIBLE"
    assert too_big["allocations"] == []


# --------------------------------------------------------------------------- infeasible


def test_impossible_appliance_returns_infeasible_without_allocations() -> None:
    # 2-slot window, but each slot only fits one of the three 10 kW appliances (15 kW headroom).
    fc = forecast(40.0, 5.0)
    apps = [appliance(f"g{i}", earliest_slot=0, latest_slot=1) for i in range(3)]
    result = optimise(fc, apps)
    assert result["status"] == "INFEASIBLE"
    assert result["strategy"] == "milp"
    assert result["allocations"] == []
    assert result["optimised_peak_kw"] is None
    assert result["peak_reduction_percent"] is None
    assert result["capacity_violations"] is None
    assert result["diagnostics"]["message"]


def test_appliance_bigger_than_headroom_gives_reason_naming_it() -> None:
    result = optimise(forecast(40.0, 5.0), [appliance("big-heater", power_kw=20.0, latest_slot=2)])
    assert result["status"] == "INFEASIBLE"
    assert "'big-heater'" in result["diagnostics"]["message"]


# --------------------------------------------------------------------------- fallback


def test_tiny_time_limit_falls_back_to_greedy() -> None:
    fc, apps, tariff = scenario("cold_wave")
    result = optimise(fc, apps, tariff, time_limit_s=1e-9)
    assert result["status"] == "FEASIBLE"
    assert result["strategy"] == "greedy"
    assert "time limit" in result["diagnostics"]["message"]
    assert result["diagnostics"]["objective"] is None
    assert validate_schedule(fc, apps, result["allocations"]) == []


def test_solver_exception_falls_back_to_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("simulated HiGHS crash")

    monkeypatch.setattr(milp_module, "milp", boom)
    fc, apps, tariff = scenario("normal")
    result = optimise(fc, apps, tariff)
    assert (result["status"], result["strategy"]) == ("FEASIBLE", "greedy")
    assert "simulated HiGHS crash" in result["diagnostics"]["message"]
    assert validate_schedule(fc, apps, result["allocations"]) == []


def test_solver_error_status_falls_back_to_greedy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        milp_module, "milp",
        lambda *_, **__: SimpleNamespace(status=4, x=None, fun=None, message="simulated failure"),
    )
    fc, apps, tariff = scenario("normal")
    result = optimise(fc, apps, tariff)
    assert (result["status"], result["strategy"]) == ("FEASIBLE", "greedy")


def test_invalid_milp_schedule_is_never_published(monkeypatch: pytest.MonkeyPatch) -> None:
    # MILP claims OPTIMAL but puts every appliance in slot 0: the validator must reject it.
    def bad_solve(problem: Any, *_: Any, **__: Any) -> milp_module.MilpResult:
        assignment = {a.appliance_id: (0,) for a in problem.appliances}
        return milp_module.MilpResult(ScheduleOutcome("OPTIMAL", "milp", assignment), objective=1.0)

    monkeypatch.setattr(scheduler_module, "solve_milp", bad_solve)
    fc, apps, tariff = scenario("normal")
    result = optimise(fc, apps, tariff)
    assert (result["status"], result["strategy"]) == ("FEASIBLE", "greedy")
    assert "failed validation" in result["diagnostics"]["message"]
    assert validate_schedule(fc, apps, result["allocations"]) == []


def test_milp_failure_and_greedy_failure_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        scheduler_module, "solve_milp",
        lambda *_, **__: milp_module.MilpResult(ScheduleOutcome("ERROR", "milp", {}, "simulated")),
    )
    fc = forecast(40.0, 5.0)
    apps = [appliance(f"g{i}", earliest_slot=0, latest_slot=1) for i in range(3)]
    result = optimise(fc, apps)
    assert result["status"] == "ERROR"
    assert result["allocations"] == []


# --------------------------------------------------------------------------- output contract


@pytest.mark.parametrize("strategy", ["milp", "greedy", "uncontrolled"])
@pytest.mark.parametrize("name", [*SCENARIO_FIXTURES, "overload"])
def test_optimise_output_matches_contract_and_is_json(name: str, strategy: str) -> None:
    if name == "overload":
        fc, apps, tariff = load("forecast_overload.json"), load("appliances.json"), None
    else:
        fc, apps, tariff = scenario(name)
    result = optimise(fc, apps, tariff, strategy=strategy)
    ScheduleResponse.model_validate(result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["schema_version"] == "1.0"
    assert result["facility_id"] == fc["facility_id"]
    assert result["forecast_id"] == fc["forecast_id"]
    assert result["strategy"] == strategy
    assert result["diagnostics"]["solve_time_ms"] >= 0
    if result["status"] in ("OPTIMAL", "FEASIBLE"):
        assert validate_schedule(fc, apps, result["allocations"]) == []
    else:
        assert result["allocations"] == []


def test_milp_objective_is_reported_and_finite() -> None:
    fc, apps, tariff = scenario("normal")
    objective = optimise(fc, apps, tariff)["diagnostics"]["objective"]
    assert objective is not None and math.isfinite(objective)


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [({"strategy": "magic"}, "strategy"),
     ({"time_limit_s": 0}, "time_limit_s"),
     ({"time_limit_s": float("nan")}, "time_limit_s"),
     ({"tariff": [5.0] * 23}, "tariff"),
     ({"tariff": [float("nan")] * 24}, "tariff")],
)
def test_optimise_rejects_bad_arguments(kwargs: dict[str, Any], fragment: str) -> None:
    fc, apps, _ = scenario("normal")
    with pytest.raises(InputValidationError, match=fragment):
        optimise(fc, apps, **kwargs)


def test_optimise_rejects_invalid_forecast() -> None:
    fc, apps, _ = scenario("normal")
    bad = {**fc, "forecast": fc["forecast"][:23]}
    with pytest.raises(InputValidationError, match="24 slots"):
        optimise(bad, apps)


def test_optimise_is_deterministic() -> None:
    fc, apps, tariff = scenario("simultaneous_geysers")
    a, b = optimise(fc, apps, tariff), optimise(fc, apps, tariff)
    assert a["allocations"] == b["allocations"]
    assert a["diagnostics"]["objective"] == b["diagnostics"]["objective"]
