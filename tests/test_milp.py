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
from optimisation.metrics import peak_kw, schedule_metrics
from optimisation.milp import solve_milp
from optimisation.models import ScheduleOutcome, ScheduleResponse, to_allocations
from optimisation.problem import InputValidationError, build_problem
from optimisation.scheduler import optimise
from optimisation.uncontrolled import uncontrolled_assignment
from optimisation.validator import validate_schedule
from optimisation.scenarios.hostel import NUM_SLOTS, flat_forecast
from optimisation.scenarios.tariff import tariff_for_slots

FIXTURES = Path(__file__).parent / "fixtures"
SCENARIO_FIXTURES = [
    "normal", "cold_wave", "simultaneous_geysers", "reduced_capacity", "essential_increase",
    "greedy_trap",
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


# --------------------------------------------------------------------------- greedy trap


def test_greedy_trap_milp_beats_greedy_peak() -> None:
    fc, apps, tariff = scenario("greedy_trap")
    greedy = optimise(fc, apps, tariff, strategy="greedy")
    milp = optimise(fc, apps, tariff)
    assert milp["status"] == "OPTIMAL"
    assert validate_schedule(fc, apps, milp["allocations"]) == []
    # The trap: greedy either fails or lands on a strictly higher peak than the MILP.
    if greedy["status"] == "FEASIBLE":
        assert validate_schedule(fc, apps, greedy["allocations"]) == []
        assert milp["optimised_peak_kw"] < greedy["optimised_peak_kw"]
    else:
        assert greedy["status"] == "INFEASIBLE"
    assert milp["capacity_violations"] == 0


def test_greedy_trap_blocking_placements() -> None:
    fc, apps, tariff = scenario("greedy_trap")
    trap_ids = {"mess-boiler-preheat", "laundry-dryer-bank"}

    def slots(result: dict[str, Any]) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for a in result["allocations"]:
            if a["appliance_id"] in trap_ids:
                out.setdefault(a["appliance_id"], []).append(a["assigned_slot"])
        return out

    greedy = slots(optimise(fc, apps, tariff, strategy="greedy"))
    milp = slots(optimise(fc, apps, tariff))
    assert set(greedy["mess-boiler-preheat"]) & set(greedy["laundry-dryer-bank"])  # stacked
    assert not set(milp["mess-boiler-preheat"]) & set(milp["laundry-dryer-bank"])  # separated


# --------------------------------------------------------------------------- cost and delay


def test_diagnostics_report_cost_and_delay_from_metrics() -> None:
    fc, apps, tariff = scenario("cold_wave")
    result = optimise(fc, apps, tariff)
    problem = build_problem(fc, apps)
    assignment: dict[str, list[int]] = {}
    for a in result["allocations"]:
        assignment.setdefault(a["appliance_id"], []).append(a["assigned_slot"])
    expected = schedule_metrics(problem, {k: tuple(v) for k, v in assignment.items()}, tariff)
    diag = result["diagnostics"]
    assert diag["energy_cost_inr"] == expected["energy_cost_inr"] > 0
    assert diag["total_delay_slots"] == expected["total_delay_slots"]
    assert diag["priority_weighted_delay_slots"] == expected["priority_weighted_delay_slots"]
    assert diag["priority_weighted_delay_slots"] >= diag["total_delay_slots"]


def test_delay_counts_start_shift_weighted_by_priority() -> None:
    # Two 10 kW appliances requested at slot 0 with 15 kW headroom: one must move.
    # The MILP moves the low-priority one, by exactly 1 slot.
    fc = forecast(40.0, 5.0)
    apps = [appliance("hi", priority="high", requested_slot=0, earliest_slot=0, latest_slot=3),
            appliance("lo", priority="low", requested_slot=0, earliest_slot=0, latest_slot=3)]
    result = optimise(fc, apps)
    placed = {a["appliance_id"]: a["assigned_slot"] for a in result["allocations"]}
    assert placed == {"hi": 0, "lo": 1}
    assert result["diagnostics"]["total_delay_slots"] == 1
    assert result["diagnostics"]["priority_weighted_delay_slots"] == 1


def test_uncontrolled_has_zero_delay() -> None:
    apps = [appliance("a", requested_slot=2, earliest_slot=0, latest_slot=5),
            appliance("b", requested_slot=4, earliest_slot=1, latest_slot=8, priority="high")]
    result = optimise(forecast(20.0, 2.0), apps, strategy="uncontrolled")
    assert result["status"] == "FEASIBLE"
    assert result["diagnostics"]["total_delay_slots"] == 0
    assert result["diagnostics"]["priority_weighted_delay_slots"] == 0


def test_cost_is_null_without_tariff_and_metrics_null_when_infeasible() -> None:
    fc, apps, _ = scenario("normal")
    assert optimise(fc, apps)["diagnostics"]["energy_cost_inr"] is None
    diag = optimise(load("forecast_overload.json"), load("appliances.json"), [5.0] * 24)["diagnostics"]
    assert (diag["energy_cost_inr"], diag["total_delay_slots"], diag["priority_weighted_delay_slots"]) \
        == (None, None, None)


# --------------------------------------------------------------------------- baseline overload


def test_baseline_overload_with_valid_schedule_keeps_status_and_warns_admin() -> None:
    # Slots 1 and 2: safe baseline 62 kW > 60 kW. The appliance fits elsewhere.
    fc = forecast(20.0, 2.0)
    for t in (1, 2):
        fc["forecast"][t]["baseline_kw"], fc["forecast"][t]["uncertainty_kw"] = 58.0, 4.0
    apps = [appliance(requested_slot=1, earliest_slot=0, latest_slot=5)]
    result = optimise(fc, apps)
    assert result["status"] == "OPTIMAL"
    assert validate_schedule(fc, apps, result["allocations"]) == []
    assert result["diagnostics"]["baseline_overload_slots"] == [1, 2]
    assert result["diagnostics"]["overloaded_slots"] == [1, 2]
    assert result["capacity_violations"] == 2  # contract: safe baseline + flexible > capacity
    assert not {a["assigned_slot"] for a in result["allocations"]} & {1, 2}
    message = result["diagnostics"]["message"]
    assert "ADMINISTRATOR ACTION NEEDED" in message
    assert "baseline alone" in message and "[1, 2]" in message


def test_essential_increase_reports_baseline_overload_slots() -> None:
    fc, apps, tariff = scenario("essential_increase")
    result = optimise(fc, apps, tariff)
    diag = result["diagnostics"]
    assert result["status"] == "OPTIMAL"
    assert diag["baseline_overload_slots"] == list(build_problem(fc, apps).overloaded_slots) != []
    assert result["capacity_violations"] == len(diag["baseline_overload_slots"])
    assert "ADMINISTRATOR ACTION NEEDED" in diag["message"]


def test_no_overload_means_no_admin_warning() -> None:
    fc, apps, tariff = scenario("normal")
    diag = optimise(fc, apps, tariff)["diagnostics"]
    assert diag["baseline_overload_slots"] == []
    assert "ADMINISTRATOR" not in diag["message"]


# --------------------------------------------------------------------------- uncontrolled "before"


def test_infeasible_uncontrolled_still_reports_before_metrics() -> None:
    # Headroom 15 kW (40 + 5 safe vs 60). a runs slots 0-1, b runs slot 1:
    # slot 1 has 45 + 20 = 65 kW safe > 60 → 1 violation; point peak 40 + 20 = 60 kW.
    fc = forecast(40.0, 5.0)
    apps = [appliance("a", required_slots=2, requested_slot=0, earliest_slot=0, latest_slot=5),
            appliance("b", required_slots=1, requested_slot=1, earliest_slot=0, latest_slot=5)]
    result = optimise(fc, apps, [9.0] * NUM_SLOTS, strategy="uncontrolled")
    ScheduleResponse.model_validate(result)
    assert result["status"] == "INFEASIBLE"
    assert result["allocations"] == []  # never published
    assert result["original_peak_kw"] == result["optimised_peak_kw"] == 60.0
    assert result["peak_reduction_percent"] == 0.0
    assert result["capacity_violations"] == 1
    diag = result["diagnostics"]
    assert diag["energy_cost_inr"] == 270.0  # (2 x 10 + 1 x 10) kWh x 9 INR
    assert diag["total_delay_slots"] == 0
    assert diag["priority_weighted_delay_slots"] == 0
    assert "not published" in diag["message"]


@pytest.mark.parametrize("name", SCENARIO_FIXTURES)
def test_uncontrolled_metrics_match_direct_computation(name: str) -> None:
    fc, apps, tariff = scenario(name)
    problem = build_problem(fc, apps)
    expected = schedule_metrics(problem, uncontrolled_assignment(problem), tariff)
    result = optimise(fc, apps, tariff, strategy="uncontrolled")
    assert result["optimised_peak_kw"] == expected["optimised_peak_kw"] == expected["original_peak_kw"]
    assert result["capacity_violations"] == expected["capacity_violations"]
    assert result["diagnostics"]["energy_cost_inr"] == expected["energy_cost_inr"]
    assert result["diagnostics"]["total_delay_slots"] == 0
    if result["status"] == "INFEASIBLE":
        assert result["capacity_violations"] > 0 and result["allocations"] == []


def test_uncontrolled_overload_counts_every_slot() -> None:
    result = optimise(load("forecast_overload.json"), load("appliances.json"), strategy="uncontrolled")
    assert result["status"] == "INFEASIBLE"
    assert result["capacity_violations"] == NUM_SLOTS
    assert result["optimised_peak_kw"] == result["original_peak_kw"]


def test_failed_milp_and_greedy_metrics_stay_null() -> None:
    fc, apps = load("forecast_overload.json"), load("appliances.json")
    for strategy in ("milp", "greedy"):
        result = optimise(fc, apps, strategy=strategy)
        assert result["optimised_peak_kw"] is None
        assert result["capacity_violations"] is None
