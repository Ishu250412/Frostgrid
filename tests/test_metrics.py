"""Tests for optimisation/metrics.py. Expected values are computed by hand in each test."""

import json
import math
from pathlib import Path
from typing import Any

import pytest

from optimisation.metrics import (
    capacity_violations,
    energy_cost,
    original_peak_kw,
    peak_kw,
    peak_reduction_percent,
    schedule_metrics,
)
from optimisation.problem import Problem, build_problem
from optimisation.scenarios.hostel import NUM_SLOTS, flat_forecast

FIXTURES = Path(__file__).parent / "fixtures"

APPS: list[dict[str, Any]] = [
    {"appliance_id": "geyser", "power_kw": 10.0, "required_slots": 2, "earliest_slot": 0,
     "latest_slot": 5, "requested_slot": 0, "priority": "high", "essential": False,
     "interruptible": True},
    {"appliance_id": "laundry", "power_kw": 6.0, "required_slots": 3, "earliest_slot": 0,
     "latest_slot": 8, "requested_slot": 1, "priority": "low", "essential": False,
     "interruptible": False},
]


def problem(baseline: float, margin: float, apps: list[dict[str, Any]] | None = None) -> Problem:
    fc = flat_forecast(baseline, margin, 60.0, forecast_id="fc-test", scenario="test")
    return build_problem(fc, APPS if apps is None else apps)


def test_original_peak_is_uncontrolled_with_point_baseline() -> None:
    # Uncontrolled: geyser 0-1, laundry 1-3 → slot 1 has 16 kW. Point baseline 40 (not 45).
    assert original_peak_kw(problem(40.0, 5.0)) == 56.0


def test_optimised_peak_uses_assignment() -> None:
    p = problem(40.0, 5.0)
    assert peak_kw(p, {"geyser": (0, 1), "laundry": (2, 3, 4)}) == 50.0
    assert peak_kw(p, {}) == 40.0


def test_peak_reduction_percent() -> None:
    assert peak_reduction_percent(56.0, 50.0) == 10.71
    assert peak_reduction_percent(50.0, 50.0) == 0.0
    assert peak_reduction_percent(50.0, 55.0) == -10.0  # reported honestly, not clipped


def test_peak_reduction_null_when_original_is_zero_or_missing() -> None:
    assert peak_reduction_percent(0.0, 0.0) is None
    assert peak_reduction_percent(None, 5.0) is None
    assert peak_reduction_percent(5.0, None) is None
    m = schedule_metrics(problem(0.0, 0.0, apps=[]), {})
    assert m["original_peak_kw"] == 0.0
    assert m["peak_reduction_percent"] is None


def test_capacity_violations_use_safe_baseline() -> None:
    p = problem(40.0, 5.0)  # safe headroom 15 kW
    # Slot 1: 10 + 6 = 16 kW > 15 kW (point 56 kW would be under 60 kW).
    assert capacity_violations(p, {"geyser": (0, 1), "laundry": (1, 2, 3)}) == 1
    assert capacity_violations(p, {"geyser": (0, 1), "laundry": (2, 3, 4)}) == 0


def test_capacity_violations_count_baseline_overload() -> None:
    fc = json.loads((FIXTURES / "forecast_overload.json").read_text(encoding="utf-8"))
    p = build_problem(fc, [])
    assert capacity_violations(p, {}) == NUM_SLOTS


def test_energy_cost_of_flexible_load() -> None:
    p = problem(40.0, 5.0)
    tariff = [9.0] * 4 + [7.0] * 20
    # geyser 10 kW × (9 + 9) + laundry 6 kW × (9 + 9 + 9) = 180 + 162 = 342 (1-hour slots).
    assert energy_cost(p, {"geyser": (0, 1), "laundry": (1, 2, 3)}, tariff) == 342.0
    # laundry 4-6 at 7: 180 + 126 = 306
    assert energy_cost(p, {"geyser": (0, 1), "laundry": (4, 5, 6)}, tariff) == 306.0
    assert energy_cost(p, {}, tariff) == 0.0


def test_energy_cost_null_without_tariff() -> None:
    assert energy_cost(problem(40.0, 5.0), {"geyser": (0, 1)}, None) is None


@pytest.mark.parametrize(
    "tariff", [[1.0] * 23, [1.0] * 25, [math.nan] + [1.0] * 23, [-1.0] + [1.0] * 23],
    ids=["short", "long", "nan", "negative"],
)
def test_energy_cost_rejects_bad_tariff(tariff: list[float]) -> None:
    with pytest.raises(ValueError, match="tariff"):
        energy_cost(problem(40.0, 5.0), {}, tariff)


def test_schedule_metrics_full() -> None:
    p = problem(40.0, 5.0)
    tariff = [9.0] * 4 + [7.0] * 20
    m = schedule_metrics(p, {"geyser": (0, 1), "laundry": (4, 5, 6)}, tariff)
    assert m == {
        "original_peak_kw": 56.0,
        "optimised_peak_kw": 50.0,
        "peak_reduction_percent": 10.71,
        "capacity_violations": 0,
        "original_capacity_violations": 1,
        "original_energy_cost_inr": 342.0,
        "energy_cost_inr": 306.0,
        # geyser starts at its requested slot 0; laundry starts at 4, requested 1 → 3 slots late.
        "total_delay_slots": 3,
        "priority_weighted_delay_slots": 3,  # laundry is low priority (weight 1)
    }


def test_schedule_metrics_failed_schedule_is_null_not_invented() -> None:
    m = schedule_metrics(problem(40.0, 5.0), None, [5.0] * 24)
    assert m["original_peak_kw"] == 56.0
    for key in ("optimised_peak_kw", "peak_reduction_percent", "capacity_violations",
                "energy_cost_inr", "total_delay_slots", "priority_weighted_delay_slots"):
        assert m[key] is None
