"""Tests for optimisation.risk (capacity risk of the uncontrolled run, telemetry replan trigger)."""

import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from optimisation.problem import InputValidationError
from optimisation.risk import assess_capacity_risk, needs_replan
from optimisation.scenarios.hostel import DEFAULT_START, flat_forecast

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def app(app_id: str, power: float, requested: int, required: int = 1) -> dict[str, Any]:
    return {"appliance_id": app_id, "power_kw": power, "required_slots": required,
            "earliest_slot": 0, "latest_slot": 23, "requested_slot": requested,
            "priority": "medium", "essential": False, "interruptible": True}


def flat(baseline: float = 25.0, margin: float = 3.0, capacity: float = 60.0) -> dict[str, Any]:
    return flat_forecast(baseline, margin, capacity, "fc-risk", "test")


# --------------------------------------------------------------------------- assess_capacity_risk


def test_no_risk_when_uncontrolled_run_fits() -> None:
    r = assess_capacity_risk(flat(), [app("a", 10.0, 3), app("b", 10.0, 4)])
    assert r == {"at_risk": False, "risk_slots": [], "baseline_overload_slots": [],
                 "max_safe_load_kw": 38.0}


def test_risk_when_requested_slots_stack_above_capacity() -> None:
    # Safe 28 kW + 3 × 12 kW at slot 5 = 64 > 60; the optimiser could spread them, risk is about
    # the uncontrolled run.
    r = assess_capacity_risk(flat(), [app(f"g{i}", 12.0, 5) for i in range(3)])
    assert r["at_risk"] is True
    assert r["risk_slots"] == [5]
    assert r["baseline_overload_slots"] == []
    assert r["max_safe_load_kw"] == 64.0


def test_capacity_boundary_is_not_risk() -> None:
    r = assess_capacity_risk(flat(), [app("a", 32.0, 0)])  # 28 + 32 = 60, exactly capacity
    assert r["at_risk"] is False and r["max_safe_load_kw"] == 60.0


def test_baseline_overload_is_risk_in_every_slot() -> None:
    r = assess_capacity_risk(load("forecast_overload.json"), load("appliances.json"))
    assert r["at_risk"] is True
    assert r["baseline_overload_slots"] == list(range(24))
    assert r["risk_slots"] == list(range(24))


def test_normal_fixture_uncontrolled_is_at_risk() -> None:
    # benchmark: normal uncontrolled has 1 capacity violation
    r = assess_capacity_risk(load("forecast_normal.json"), load("appliances.json"))
    assert r["at_risk"] is True and len(r["risk_slots"]) == 1


def test_assess_rejects_invalid_input() -> None:
    bad = flat()
    bad["forecast"] = bad["forecast"][:23]
    with pytest.raises(InputValidationError):
        assess_capacity_risk(bad, [])


# --------------------------------------------------------------------------- needs_replan


def tel(slot: int, baseline: float, flexible: float = 0.0, total: float | None = None,
        **over: Any) -> dict[str, Any]:
    rec = {
        "schema_version": "1.0", "facility_id": "hostel-01",
        "timestamp": (DEFAULT_START + timedelta(hours=slot)).isoformat(),
        "actual_baseline_kw": baseline, "actual_flexible_kw": flexible,
        "actual_total_kw": baseline + flexible if total is None else total,
        "source": "simulation",
    }
    rec.update(over)
    return rec


def test_no_replan_when_actuals_within_safe_baseline() -> None:
    r = needs_replan([tel(0, 27.0, 10.0), tel(1, 28.0)], flat())  # 28 == 25 + 3: not above
    assert r == {"replan": False, "reason": None, "slots": [], "violations": []}


def test_no_records_means_no_replan() -> None:
    assert needs_replan([], flat())["replan"] is False


def test_baseline_above_forecast_plus_margin_triggers() -> None:
    r = needs_replan([tel(0, 27.0), tel(2, 28.1)], flat())
    assert r["replan"] is True and r["slots"] == [2]
    (v,) = r["violations"]
    assert (v["kind"], v["actual_kw"], v["limit_kw"]) == ("baseline_above_forecast", 28.1, 28.0)
    assert "slot 2" in r["reason"]


def test_threshold_suppresses_small_exceedance() -> None:
    records = [tel(2, 29.0)]
    assert needs_replan(records, flat(), threshold_kw=1.0)["replan"] is False
    assert needs_replan(records, flat(), threshold_kw=0.5)["replan"] is True


def test_total_above_capacity_triggers_even_if_baseline_is_fine() -> None:
    r = needs_replan([tel(3, 25.0, 36.0)], flat())  # 61 kW total > 60
    assert r["replan"] is True and r["slots"] == [3]
    assert [v["kind"] for v in r["violations"]] == ["total_above_capacity"]


def test_both_kinds_in_one_slot_are_listed() -> None:
    r = needs_replan([tel(4, 40.0, 25.0)], flat())
    assert [v["kind"] for v in r["violations"]] == ["baseline_above_forecast", "total_above_capacity"]
    assert r["slots"] == [4]


def test_records_outside_horizon_and_incomplete_intervals_are_ignored() -> None:
    before = tel(-1, 99.0)  # before forecast start
    assert needs_replan([before], flat())["replan"] is False
    current = tel(5, 99.0)
    now = DEFAULT_START + timedelta(hours=5, minutes=30)  # slot 5 not finished yet
    assert needs_replan([current], flat(), now=now)["replan"] is False
    assert needs_replan([current], flat(), now=now + timedelta(minutes=30))["replan"] is True


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(tel(0, float("nan")), id="nan"),
        pytest.param(tel(0, -1.0), id="negative"),
        pytest.param(tel(0, 20.0, 5.0, total=30.0), id="total-mismatch"),
        pytest.param(tel(0, 20.0, facility_id="hostel-02"), id="wrong-facility"),
        pytest.param(tel(0, 20.0, schema_version="2.0"), id="unsupported-version"),
        pytest.param(tel(0, 20.0, timestamp="2026-12-18T06:00:00"), id="naive-timestamp"),
        pytest.param(tel(0, 20.0, timestamp=None), id="missing-timestamp"),
    ],
)
def test_needs_replan_rejects_invalid_telemetry(record: dict[str, Any]) -> None:
    with pytest.raises(InputValidationError):
        needs_replan([record], flat())


def test_needs_replan_rejects_duplicates_and_bad_threshold() -> None:
    with pytest.raises(InputValidationError, match="duplicate"):
        needs_replan([tel(0, 20.0), tel(0, 21.0)], flat())
    with pytest.raises(InputValidationError, match="threshold"):
        needs_replan([], flat(), threshold_kw=-1.0)
