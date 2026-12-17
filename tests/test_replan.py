"""Tests for optimisation.replan (replanning with executed / locked / rescheduled / missed)."""

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

import optimisation.scheduler as scheduler_mod
from optimisation.models import ScheduleResponse
from optimisation.problem import InputValidationError, build_problem
from optimisation.replan import replan
from optimisation.scenarios.hostel import DEFAULT_START, flat_forecast
from optimisation.scheduler import optimise
from optimisation.validator import validate_schedule

PREV_START = DEFAULT_START  # 06:00 IST


def fc(shift_h: int, baseline: float = 25.0, margin: float = 3.0, capacity: float = 60.0,
       forecast_id: str | None = None) -> dict[str, Any]:
    start = PREV_START + timedelta(hours=shift_h)
    return flat_forecast(baseline, margin, capacity, forecast_id or f"fc-{shift_h}", "test", start)


def app(app_id: str, power: float = 10.0, required: int = 1, earliest: int = 0, latest: int = 23,
        requested: int | None = None, interruptible: bool = True,
        priority: str = "medium") -> dict[str, Any]:
    a = {"appliance_id": app_id, "power_kw": power, "required_slots": required,
         "earliest_slot": earliest, "latest_slot": latest, "priority": priority,
         "essential": False, "interruptible": interruptible}
    if requested is not None:
        a["requested_slot"] = requested
    return a


def schedule(rows: dict[str, list[int]], apps: list[dict[str, Any]], version: int = 1,
             status: str = "FEASIBLE", forecast_id: str = "fc-0") -> dict[str, Any]:
    power = {a["appliance_id"]: a["power_kw"] for a in apps}
    return {
        "facility_id": "hostel-01", "forecast_id": forecast_id, "schedule_version": version,
        "status": status, "strategy": "milp",
        "allocations": [{"appliance_id": i, "assigned_slot": t, "power_kw": power[i]}
                        for i, slots in rows.items() for t in slots],
    }


def slots_of(result: dict[str, Any], app_id: str) -> list[int]:
    return sorted(r["assigned_slot"] for r in result["allocations"] if r["appliance_id"] == app_id)


def locked_rows_of(result: dict[str, Any]) -> list[dict[str, Any]]:
    locked_ids = set(result["diagnostics"]["locked_appliances"])
    return [r for r in result["allocations"] if r["appliance_id"] in locked_ids]


def revalidate(new_fc: dict[str, Any], result: dict[str, Any],
               allocations: list[dict[str, Any]] | None = None) -> list:
    """Independent check: flexible appliances from replan_appliances, locked rows as fixed."""
    diag = result["diagnostics"]
    locked_ids = set(diag["locked_appliances"])
    flexible = [a for a in diag["replan_appliances"] if a["appliance_id"] not in locked_ids]
    rows = result["allocations"] if allocations is None else allocations
    return validate_schedule(new_fc, flexible, rows, locked_allocations=locked_rows_of(result))


# --------------------------------------------------------------------------- executed / locked / remaining


def test_completed_appliance_is_executed_and_dropped() -> None:
    apps = [app("done", required=2, earliest=0, latest=5), app("later", earliest=0, latest=23)]
    prev = schedule({"done": [0, 1], "later": [10]}, apps)
    r = replan(fc(3), apps, prev, PREV_START)
    d = r["diagnostics"]
    assert d["executed_appliances"] == ["done"]
    assert d["rescheduled_appliances"] == ["later"]
    assert slots_of(r, "done") == []
    assert "done" not in {a["appliance_id"] for a in d["replan_appliances"]}


def test_partly_run_interruptible_keeps_only_remaining_slots() -> None:
    apps = [app("pump", power=4.0, required=3, earliest=0, latest=23, requested=0)]
    prev = schedule({"pump": [1, 2, 9]}, apps)
    r = replan(fc(3), apps, prev, PREV_START)
    d = r["diagnostics"]
    assert d["rescheduled_appliances"] == ["pump"] and d["executed_appliances"] == []
    (pump,) = d["replan_appliances"]
    assert (pump["required_slots"], pump["earliest_slot"], pump["latest_slot"]) == (1, 0, 20)
    assert len(slots_of(r, "pump")) == 1
    assert r["status"] in ("OPTIMAL", "FEASIBLE")


def test_running_non_interruptible_is_locked_in_place() -> None:
    # Laundry started at old slot 2 (08:00) and runs to slot 4; replan at 09:00 (shift 3).
    apps = [app("laundry", power=6.0, required=3, earliest=0, latest=10, interruptible=False)]
    prev = schedule({"laundry": [2, 3, 4]}, apps)
    # New forecast: slot 0 and 1 are the most loaded slots; the lock must still hold them.
    new = fc(3)
    new["forecast"][0]["baseline_kw"] = new["forecast"][1]["baseline_kw"] = 45.0
    r = replan(new, apps, prev, PREV_START)
    d = r["diagnostics"]
    assert d["locked_appliances"] == ["laundry"] and d["rescheduled_appliances"] == []
    assert slots_of(r, "laundry") == [0, 1]
    assert "locked while running (non-interruptible): ['laundry']" in d["message"]
    assert revalidate(new, r) == []


def test_not_started_non_interruptible_is_rescheduled_whole() -> None:
    apps = [app("laundry", power=6.0, required=3, earliest=0, latest=20, interruptible=False)]
    prev = schedule({"laundry": [5, 6, 7]}, apps)
    r = replan(fc(3), apps, prev, PREV_START)
    assert r["diagnostics"]["rescheduled_appliances"] == ["laundry"]
    s = slots_of(r, "laundry")
    assert len(s) == 3 and s[-1] - s[0] == 2


def test_locked_ids_keep_previous_future_slots() -> None:
    apps = [app("geyser", required=2, earliest=0, latest=20, requested=0)]
    prev = schedule({"geyser": [10, 12]}, apps)
    # The new forecast makes old slots 10 and 12 (new 7 and 9) the worst slots; locked anyway.
    new = fc(3)
    new["forecast"][7]["baseline_kw"] = new["forecast"][9]["baseline_kw"] = 40.0
    r = replan(new, apps, prev, PREV_START, locked_appliance_ids=["geyser"])
    assert slots_of(r, "geyser") == [7, 9]
    assert r["diagnostics"]["locked_appliances"] == ["geyser"]
    assert revalidate(new, r) == []
    # Without the lock the optimiser moves it off the loaded slots.
    free = replan(new, apps, prev, PREV_START)
    assert not set(slots_of(free, "geyser")) & {7, 9}


def test_locking_a_finished_appliance_just_reports_it_executed() -> None:
    apps = [app("done", required=1, earliest=0, latest=5)]
    r = replan(fc(3), apps, schedule({"done": [0]}, apps), PREV_START, locked_appliance_ids=["done"])
    assert r["diagnostics"]["executed_appliances"] == ["done"]
    assert r["diagnostics"]["locked_appliances"] == []


def test_locked_load_counts_toward_capacity_for_other_appliances() -> None:
    # Safe baseline 28 kW; locked 25 kW in new slot 0 leaves 7 kW there, so a 10 kW load avoids it.
    apps = [app("big", power=25.0, required=2, earliest=0, latest=5, interruptible=False),
            app("other", power=10.0, earliest=3, latest=5, requested=3)]
    prev = schedule({"big": [2, 3], "other": [4]}, apps)
    r = replan(fc(3), apps, prev, PREV_START)
    assert slots_of(r, "big") == [0]
    assert slots_of(r, "other") != [0] and r["status"] == "OPTIMAL"
    assert r["original_peak_kw"] >= 25.0 + 25.0  # locked load is in the "before" peak too
    assert revalidate(fc(3), r) == []


# --------------------------------------------------------------------------- shifting


def test_windows_and_requested_slot_shift_into_new_frame() -> None:
    apps = [
        app("passed-request", earliest=2, latest=10, requested=2),  # requested passed → earliest
        app("future-request", earliest=2, latest=10, requested=8),
        app("clipped", earliest=1, latest=23, requested=1, required=2),
    ]
    prev = schedule({}, apps, status="INFEASIBLE")
    r = replan(fc(4), apps, prev, PREV_START, strategy="uncontrolled")
    by_id = {a["appliance_id"]: a for a in r["diagnostics"]["replan_appliances"]}
    assert (by_id["passed-request"]["earliest_slot"], by_id["passed-request"]["latest_slot"],
            by_id["passed-request"]["requested_slot"]) == (0, 6, 0)
    assert by_id["future-request"]["requested_slot"] == 4
    assert (by_id["clipped"]["earliest_slot"], by_id["clipped"]["latest_slot"]) == (0, 19)
    # Uncontrolled = every appliance at its shifted requested slot.
    assert slots_of(r, "future-request") == [4]


def test_shift_uses_absolute_time_across_offsets() -> None:
    apps = [app("a", required=1, earliest=0, latest=23, requested=5)]
    prev = schedule({"a": [5]}, apps)
    utc_start = PREV_START.astimezone(timezone.utc).isoformat()  # 00:30Z, same instant
    r = replan(fc(2), apps, prev, utc_start, strategy="uncontrolled")
    assert r["diagnostics"]["replanned_from"]["shift_slots"] == 2
    assert slots_of(r, "a") == [3]


def test_zero_shift_reschedules_everything() -> None:
    apps = [app("a", earliest=0, latest=5)]
    r = replan(fc(0, forecast_id="fc-0b"), apps, schedule({"a": [0]}, apps), PREV_START)
    d = r["diagnostics"]
    assert d["replanned_from"]["shift_slots"] == 0
    assert d["rescheduled_appliances"] == ["a"] and d["executed_appliances"] == []


# --------------------------------------------------------------------------- version / ids


def test_version_increments_and_new_forecast_id_is_used() -> None:
    apps = [app("a", earliest=0, latest=23)]
    prev = schedule({"a": [10]}, apps, version=4, forecast_id="fc-old")
    r = replan(fc(3, forecast_id="fc-new"), apps, prev, PREV_START)
    assert r["forecast_id"] == "fc-new"
    assert r["schedule_version"] == 5
    assert r["diagnostics"]["replanned_from"] == {
        "forecast_id": "fc-old", "schedule_version": 4, "shift_slots": 3}
    ScheduleResponse.model_validate(r)


def test_replan_can_be_chained_with_replan_appliances() -> None:
    apps = [app("pump", power=4.0, required=3, earliest=0, latest=23, requested=0),
            app("laundry", power=6.0, required=3, earliest=0, latest=23, interruptible=False)]
    first = optimise(fc(0), apps)
    second = replan(fc(2), apps, first, PREV_START)
    third = replan(fc(5), second["diagnostics"]["replan_appliances"], second,
                   (PREV_START + timedelta(hours=2)).isoformat())
    assert third["schedule_version"] == 3
    assert third["diagnostics"]["replanned_from"]["forecast_id"] == "fc-2"
    assert third["status"] in ("OPTIMAL", "FEASIBLE")
    assert revalidate(fc(5), third) == []


# --------------------------------------------------------------------------- locked overload


def test_locked_overload_is_kept_reported_and_left_without_flexible_load() -> None:
    apps = [app("laundry", power=10.0, required=3, earliest=0, latest=10, interruptible=False),
            app("pump", power=2.0, required=2, earliest=0, latest=10, requested=0)]
    prev = schedule({"laundry": [2, 3, 4], "pump": [5, 6]}, apps)
    new = fc(3, baseline=50.0, margin=5.0)  # safe 55 kW; + 10 kW locked = 65 > 60
    r = replan(new, apps, prev, PREV_START)
    d = r["diagnostics"]
    assert d["locked_overload_slots"] == [0, 1]
    assert slots_of(r, "laundry") == [0, 1]  # kept as is
    assert not set(slots_of(r, "pump")) & {0, 1}
    assert len(slots_of(r, "pump")) == 2
    assert r["status"] in ("OPTIMAL", "FEASIBLE")
    assert r["capacity_violations"] == 2
    assert "LOCKED LOAD OVERLOAD" in d["message"]
    assert revalidate(new, r) == []


def test_locked_overload_blocking_every_option_is_infeasible() -> None:
    apps = [app("laundry", power=10.0, required=3, earliest=0, latest=10, interruptible=False),
            app("pump", power=2.0, required=2, earliest=3, latest=5)]
    prev = schedule({"laundry": [2, 3, 4], "pump": [3, 4]}, apps)
    # Pump window is new slots 0..2; 0 and 1 are locked overloads → only one usable slot.
    r = replan(fc(3, baseline=50.0, margin=5.0), apps, prev, PREV_START)
    assert r["status"] == "INFEASIBLE" and r["allocations"] == []
    assert r["diagnostics"]["locked_overload_slots"] == [0, 1]
    assert r["diagnostics"]["locked_appliances"] == ["laundry"]


# --------------------------------------------------------------------------- missed


def test_missed_appliances_are_reported_not_dropped_silently() -> None:
    apps = [
        app("passed", earliest=0, latest=2),  # window ends before new start (shift 4)
        app("too-short", required=3, earliest=2, latest=5),  # only new slots 0..1 left
        app("partial", required=3, earliest=0, latest=4),  # ran 1 slot, needs 2 in [0, 0]
        app("fine", earliest=0, latest=23),
    ]
    prev = schedule({"partial": [3]}, apps, status="FEASIBLE")
    r = replan(fc(4), apps, prev, PREV_START)
    d = r["diagnostics"]
    assert d["missed_appliances"] == ["passed", "too-short", "partial"]
    assert d["rescheduled_appliances"] == ["fine"]
    assert "MISSED" in d["message"] and "'partial'" in d["message"]
    assert "ran 1 of 3" in d["message"]
    assert r["status"] in ("OPTIMAL", "FEASIBLE")
    assert {a["appliance_id"] for a in d["replan_appliances"]} == {"fine"}


# --------------------------------------------------------------------------- validator + fallback


def test_replanned_schedule_passes_the_validator_and_locked_rows_are_fixed() -> None:
    apps = [app("laundry", power=6.0, required=3, earliest=0, latest=10, interruptible=False),
            app("geyser", required=2, earliest=0, latest=10)]
    prev = schedule({"laundry": [2, 3, 4], "geyser": [5, 6]}, apps)
    new = fc(3)
    r = replan(new, apps, prev, PREV_START)
    assert revalidate(new, r) == []

    moved = [dict(row) for row in r["allocations"]]
    for row in moved:
        if row["appliance_id"] == "laundry" and row["assigned_slot"] == 1:
            row["assigned_slot"] = 2
    assert {v.code for v in revalidate(new, r, moved)} == {"LOCKED_MOVED"}


def test_validator_rejects_missing_locked_row_and_locked_flexible_conflict() -> None:
    new = fc(0)
    locked = [{"appliance_id": "l", "assigned_slot": 0, "power_kw": 5.0},
              {"appliance_id": "l", "assigned_slot": 1, "power_kw": 5.0}]
    missing = validate_schedule(new, [], locked[:1], locked_allocations=locked)
    assert [v.code for v in missing] == ["LOCKED_MOVED"]
    conflict = validate_schedule(new, [app("l")], [], locked_allocations=locked)
    assert "LOCKED_CONFLICT" in {v.code for v in conflict}


def test_validator_flexible_load_in_locked_overload_slot_is_a_violation() -> None:
    new = fc(0, baseline=50.0, margin=5.0)
    locked = [{"appliance_id": "l", "assigned_slot": 0, "power_kw": 10.0}]
    ok = validate_schedule(new, [], locked, locked_allocations=locked)
    assert ok == []  # the locked overload alone is reported, not a violation
    bad = validate_schedule(new, [app("f", power=1.0)],
                            locked + [{"appliance_id": "f", "assigned_slot": 0, "power_kw": 1.0}],
                            locked_allocations=locked)
    assert [v.code for v in bad] == ["OVERLOADED_SLOT"]


def test_milp_failure_falls_back_to_greedy_with_locked_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated HiGHS crash")

    monkeypatch.setattr(scheduler_mod, "solve_milp", boom)
    apps = [app("laundry", power=6.0, required=3, earliest=0, latest=10, interruptible=False),
            app("geyser", required=2, earliest=0, latest=10)]
    prev = schedule({"laundry": [2, 3, 4], "geyser": [5, 6]}, apps)
    r = replan(fc(3), apps, prev, PREV_START)
    assert (r["status"], r["strategy"]) == ("FEASIBLE", "greedy")
    assert slots_of(r, "laundry") == [0, 1]
    assert "falling back to greedy" in r["diagnostics"]["message"]
    assert revalidate(fc(3), r) == []


def test_build_problem_rejects_locked_and_flexible_same_id() -> None:
    with pytest.raises(InputValidationError, match="both locked and flexible"):
        build_problem(fc(0), [app("x")], [{"appliance_id": "x", "assigned_slot": 0, "power_kw": 1.0}])


# --------------------------------------------------------------------------- invalid input


@pytest.mark.parametrize(
    ("start", "match"),
    [
        pytest.param(PREV_START + timedelta(hours=5), "cannot go backwards", id="backwards"),
        pytest.param(PREV_START + timedelta(minutes=30), "whole number", id="not-hour-aligned"),
        pytest.param(datetime(2026, 12, 18, 6, 0), "offset-aware", id="naive"),
        pytest.param("yesterday", "ISO 8601", id="not-a-timestamp"),
    ],
)
def test_rejects_bad_shift(start: Any, match: str) -> None:
    apps = [app("a")]
    with pytest.raises(InputValidationError, match=match):
        replan(fc(3), apps, schedule({"a": [5]}, apps), start)


def test_rejects_inconsistent_inputs() -> None:
    apps = [app("a", earliest=0, latest=10)]
    with pytest.raises(InputValidationError, match="not in appliances"):
        replan(fc(3), apps, schedule({"a": [5]}, apps), PREV_START, locked_appliance_ids=["zzz"])
    with pytest.raises(InputValidationError, match="unknown appliance"):
        replan(fc(3), apps, schedule({"a": [5], "ghost": [6]}, apps + [app("ghost")]), PREV_START)
    other = {**schedule({"a": [5]}, apps), "facility_id": "hostel-02"}
    with pytest.raises(InputValidationError, match="facility"):
        replan(fc(3), apps, other, PREV_START)
    with pytest.raises(InputValidationError, match="previous_schedule"):
        replan(fc(3), apps, {"facility_id": "hostel-01"}, PREV_START)
    split = [app("w", required=3, earliest=0, latest=10, interruptible=False)]
    with pytest.raises(InputValidationError, match="inconsistent"):
        replan(fc(3), split, schedule({"w": [1, 5, 6]}, split), PREV_START)


def test_rejects_invalid_new_forecast() -> None:
    apps = [app("a")]
    bad = fc(3)
    bad["forecast"][0]["baseline_kw"] = float("nan")
    with pytest.raises(InputValidationError):
        replan(bad, apps, schedule({"a": [5]}, apps), PREV_START)


def test_locked_overload_is_not_reported_as_baseline_overload() -> None:
    # Safe baseline 55 kW <= 60 (no baseline overload); + 10 kW locked = 65 (locked overload only).
    p = build_problem(fc(0, baseline=50.0, margin=5.0), [],
                      [{"appliance_id": "l", "assigned_slot": 0, "power_kw": 10.0}])
    assert p.overloaded_slots == ()
    assert p.locked_overload_slots == (0,)
    assert p.blocked_slots == (0,)
