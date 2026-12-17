"""Tests for optimisation/uncontrolled.py and optimisation/greedy.py.

Every greedy schedule is checked by the independent validator (optimisation/validator.py).
"""

import json
from pathlib import Path
from typing import Any

import pytest

from optimisation.greedy import greedy_schedule, placement_order
from optimisation.models import to_allocations
from optimisation.problem import Problem, build_problem
from optimisation.uncontrolled import uncontrolled_assignment
from optimisation.validator import validate_schedule
from optimisation.scenarios.hostel import NUM_SLOTS, flat_forecast

FIXTURES = Path(__file__).parent / "fixtures"
SCENARIO_FIXTURES = [
    "normal", "cold_wave", "simultaneous_geysers", "reduced_capacity", "essential_increase",
]


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def forecast(
    baseline: float, uncertainty: float, capacity: float = 60.0,
    overrides: dict[int, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Flat forecast; ``overrides`` maps slot → (baseline, uncertainty)."""
    fc = flat_forecast(baseline, uncertainty, capacity, forecast_id="fc-test", scenario="test")
    for t, (b, u) in (overrides or {}).items():
        fc["forecast"][t]["baseline_kw"], fc["forecast"][t]["uncertainty_kw"] = b, u
    return fc


def appliance(app_id: str = "app", **kw: Any) -> dict[str, Any]:
    base = {"appliance_id": app_id, "power_kw": 10.0, "required_slots": 1, "earliest_slot": 0,
            "latest_slot": 23, "priority": "medium", "essential": False, "interruptible": True}
    base.update(kw)
    return base


def run_greedy(fc: dict[str, Any], apps: list[dict[str, Any]]) -> tuple[Problem, Any, list[dict]]:
    problem = build_problem(fc, apps)
    outcome = greedy_schedule(problem)
    return problem, outcome, to_allocations(problem.appliances, outcome.assignment)


# --------------------------------------------------------------------------- uncontrolled


def test_uncontrolled_runs_consecutively_from_requested_slot() -> None:
    apps = [
        appliance("geyser", required_slots=2, earliest_slot=0, latest_slot=4, requested_slot=1),
        appliance("pump", required_slots=3, earliest_slot=5, latest_slot=20, interruptible=True),
    ]
    problem = build_problem(forecast(25.0, 3.0), apps)
    assert uncontrolled_assignment(problem) == {"geyser": (1, 2), "pump": (5, 6, 7)}


def test_uncontrolled_ignores_capacity() -> None:
    # 3 kW headroom, 10 kW appliance: uncontrolled still runs it at its requested slot.
    problem = build_problem(forecast(52.0, 5.0), [appliance(requested_slot=4, earliest_slot=2)])
    assert uncontrolled_assignment(problem) == {"app": (4,)}


# --------------------------------------------------------------------------- scenario fixtures


@pytest.mark.parametrize("name", SCENARIO_FIXTURES)
def test_greedy_passes_validator_on_every_scenario_fixture(name: str) -> None:
    fc, apps = load(f"forecast_{name}.json"), load(f"appliances_{name}.json")
    problem, outcome, allocations = run_greedy(fc, apps)
    assert outcome.status == "FEASIBLE", outcome.message
    assert outcome.strategy == "greedy"
    assert validate_schedule(fc, apps, allocations) == []
    assert {a.appliance_id for a in problem.appliances} == set(outcome.assignment)


def test_greedy_essential_increase_avoids_overloaded_slots() -> None:
    fc, apps = load("forecast_essential_increase.json"), load("appliances_essential_increase.json")
    problem, _, allocations = run_greedy(fc, apps)
    assert problem.overloaded_slots
    assert not {a["assigned_slot"] for a in allocations} & set(problem.overloaded_slots)


def test_overload_fixture_places_nothing_in_overloaded_slots() -> None:
    fc, apps = load("forecast_overload.json"), load("appliances.json")
    problem, outcome, allocations = run_greedy(fc, apps)
    assert problem.overloaded_slots == tuple(range(NUM_SLOTS))
    assert outcome.status == "INFEASIBLE"
    assert allocations == []
    assert "overloaded" in outcome.message


def test_greedy_skips_overloaded_slots_inside_window() -> None:
    # Slots 1-3 overloaded (safe 62 kW > 60); the 3-slot appliance must use 0 and 4-5.
    fc = forecast(20.0, 2.0, overrides={t: (58.0, 4.0) for t in (1, 2, 3)})
    apps = [appliance(required_slots=3, earliest_slot=0, latest_slot=5)]
    problem, outcome, allocations = run_greedy(fc, apps)
    assert problem.overloaded_slots == (1, 2, 3)
    assert outcome.assignment == {"app": (0, 4, 5)}
    assert validate_schedule(fc, apps, allocations) == []


# --------------------------------------------------------------------------- contract headroom


@pytest.mark.parametrize(
    ("baseline", "margin", "available_kw"),
    [pytest.param(25.0, 3.0, 32.0, id="normal"),
     pytest.param(40.0, 5.0, 15.0, id="cold_wave"),
     pytest.param(52.0, 5.0, 3.0, id="near_capacity")],
)
def test_greedy_uses_exactly_the_safe_headroom(baseline: float, margin: float, available_kw: float) -> None:
    fc = forecast(baseline, margin)
    fits = [appliance(power_kw=available_kw)]
    _, outcome, allocations = run_greedy(fc, fits)
    assert outcome.status == "FEASIBLE"
    assert validate_schedule(fc, fits, allocations) == []

    too_big = [appliance(power_kw=available_kw + 0.001)]
    _, outcome, allocations = run_greedy(fc, too_big)
    assert outcome.status == "INFEASIBLE"
    assert allocations == []
    assert "'app'" in outcome.message


def test_greedy_baseline_overload_contract_case() -> None:
    _, outcome, allocations = run_greedy(forecast(65.0, 5.0), [appliance(power_kw=0.1)])
    assert outcome.status == "INFEASIBLE"
    assert allocations == []


# --------------------------------------------------------------------------- placement rules


def test_placement_order_priority_then_power_then_id() -> None:
    apps = [
        appliance("low-big", priority="low", power_kw=20.0),
        appliance("high-small", priority="high", power_kw=1.0),
        appliance("med-b", priority="medium", power_kw=5.0),
        appliance("med-a", priority="medium", power_kw=5.0),
        appliance("med-big", priority="medium", power_kw=8.0),
    ]
    problem = build_problem(forecast(25.0, 3.0), apps)
    order = [problem.appliances[i].appliance_id for i in placement_order(problem)]
    assert order == ["high-small", "med-big", "med-a", "med-b", "low-big"]


def test_higher_priority_gets_the_scarce_slot() -> None:
    # Only slot 0 is allowed and holds one 10 kW load; the low-priority one cannot fit.
    apps = [appliance("low", priority="low", latest_slot=0),
            appliance("high", priority="high", latest_slot=0)]
    _, outcome, _ = run_greedy(forecast(40.0, 5.0), apps)
    assert outcome.status == "INFEASIBLE"
    assert "'low'" in outcome.message


def test_greedy_picks_lowest_safe_load_slots() -> None:
    fc = forecast(30.0, 2.0, overrides={4: (10.0, 1.0), 7: (12.0, 1.0), 2: (12.0, 1.0)})
    _, outcome, _ = run_greedy(fc, [appliance(required_slots=2, earliest_slot=0, latest_slot=9)])
    # Lowest safe load is slot 4 (11 kW), then slots 2 and 7 tie at 13 kW: earliest wins.
    assert outcome.assignment == {"app": (2, 4)}


def test_greedy_accounts_for_already_placed_load() -> None:
    fc = forecast(30.0, 2.0, overrides={4: (10.0, 1.0)})
    apps = [appliance("a", power_kw=10.0, priority="high"), appliance("b", power_kw=5.0)]
    _, outcome, _ = run_greedy(fc, apps)
    # a takes slot 4 (11 kW → 21 kW); b then goes to slot 4 again since 21 < 32.
    assert outcome.assignment == {"a": (4,), "b": (4,)}
    fc = forecast(30.0, 2.0, overrides={4: (10.0, 1.0), 5: (14.0, 1.0)})
    _, outcome, _ = run_greedy(fc, apps)
    assert outcome.assignment == {"a": (4,), "b": (5,)}  # 15 kW at slot 5 < 21 kW at slot 4


def test_non_interruptible_gets_contiguous_block() -> None:
    # Low-load slots 1 and 5 are not adjacent; a contiguous 3-slot block must be chosen.
    fc = forecast(30.0, 2.0, overrides={1: (5.0, 1.0), 5: (5.0, 1.0)})
    apps = [appliance(required_slots=3, earliest_slot=0, latest_slot=7, interruptible=False)]
    _, outcome, allocations = run_greedy(fc, apps)
    slots = outcome.assignment["app"]
    assert slots == tuple(range(slots[0], slots[0] + 3))
    assert slots == (0, 1, 2)  # max load 32 kW in all blocks; lowest total, then earliest
    assert validate_schedule(fc, apps, allocations) == []


def test_non_interruptible_infeasible_when_no_contiguous_block_fits() -> None:
    # Slot 2 overloaded splits the window [0, 4] into blocks of 2: a 3-slot run cannot fit,
    # though 4 free slots exist.
    fc = forecast(20.0, 2.0, overrides={2: (60.0, 5.0)})
    apps = [appliance(required_slots=3, earliest_slot=0, latest_slot=4, interruptible=False)]
    _, outcome, _ = run_greedy(fc, apps)
    assert outcome.status == "INFEASIBLE"
    assert "contiguous" in outcome.message
    interruptible = [appliance(required_slots=3, earliest_slot=0, latest_slot=4)]
    _, outcome, _ = run_greedy(fc, interruptible)
    assert outcome.status == "FEASIBLE"


def test_greedy_is_deterministic_and_does_not_touch_baseline() -> None:
    fc, apps = load("forecast_cold_wave.json"), load("appliances_cold_wave.json")
    problem = build_problem(fc, apps)
    before = (problem.safe_baseline_w, problem.available_w, problem.baseline_kw)
    assert greedy_schedule(problem) == greedy_schedule(problem)
    assert (problem.safe_baseline_w, problem.available_w, problem.baseline_kw) == before


def test_greedy_with_no_appliances_is_feasible_and_empty() -> None:
    _, outcome, allocations = run_greedy(forecast(25.0, 3.0), [])
    assert outcome.status == "FEASIBLE"
    assert allocations == []
