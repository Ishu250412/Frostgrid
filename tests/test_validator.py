"""Tests for optimisation/validator.py: one deliberately broken schedule per violation type.

Base case: cold-wave contract numbers (baseline 40 kW, margin 5 kW, capacity 60 kW), so the
SAFE headroom is 15 kW per slot. A 10 kW geyser and a 6 kW laundry fit alone but not together
(16 kW > 15 kW), even though the POINT baseline would allow it (40 + 16 = 56 kW ≤ 60 kW).
"""

import copy
from typing import Any

import pytest

from optimisation.models import Allocation, Appliance
from optimisation.problem import InputValidationError
from optimisation.validator import Violation, validate_schedule
from optimisation.scenarios.hostel import flat_forecast


def forecast(overrides: dict[int, tuple[float, float]] | None = None) -> dict[str, Any]:
    fc = flat_forecast(40.0, 5.0, 60.0, forecast_id="fc-test", scenario="test")
    for t, (b, u) in (overrides or {}).items():
        fc["forecast"][t]["baseline_kw"], fc["forecast"][t]["uncertainty_kw"] = b, u
    return fc


APPLIANCES: list[dict[str, Any]] = [
    {"appliance_id": "geyser", "power_kw": 10.0, "required_slots": 2, "earliest_slot": 0,
     "latest_slot": 3, "requested_slot": 0, "priority": "high", "essential": False,
     "interruptible": True},
    {"appliance_id": "laundry", "power_kw": 6.0, "required_slots": 3, "earliest_slot": 0,
     "latest_slot": 8, "requested_slot": 2, "priority": "low", "essential": False,
     "interruptible": False},
]


def alloc(app_id: str, slot: int, power: float | None = None) -> dict[str, Any]:
    power = power if power is not None else {"geyser": 10.0, "laundry": 6.0}[app_id]
    return {"appliance_id": app_id, "assigned_slot": slot, "power_kw": power}


VALID = [alloc("geyser", 0), alloc("geyser", 1),
         alloc("laundry", 2), alloc("laundry", 3), alloc("laundry", 4)]


def codes(violations: list[Violation]) -> set[str]:
    return {v.code for v in violations}


def check(allocations: list[dict[str, Any]], apps: list[dict[str, Any]] | None = None,
          fc: dict[str, Any] | None = None) -> list[Violation]:
    return validate_schedule(fc or forecast(), apps if apps is not None else APPLIANCES, allocations)


# --------------------------------------------------------------------------- valid cases


def test_valid_schedule_has_no_violations() -> None:
    assert check(VALID) == []


def test_accepts_pydantic_models() -> None:
    apps = [Appliance.model_validate(a) for a in APPLIANCES]
    allocs = [Allocation.model_validate(a) for a in VALID]
    assert validate_schedule(forecast(), apps, allocs) == []


def test_order_of_allocations_does_not_matter() -> None:
    assert check(list(reversed(VALID))) == []


def test_overloaded_slot_without_flexible_load_is_not_a_violation() -> None:
    # Slot 10 safe baseline 62 kW > 60 kW: reported overload, but nothing is scheduled there.
    assert check(VALID, fc=forecast({10: (57.0, 5.0)})) == []


def test_exactly_at_capacity_is_valid() -> None:
    apps = copy.deepcopy(APPLIANCES)
    apps[1]["power_kw"] = 5.0  # 10 + 5 = 15 kW = safe headroom
    allocs = [alloc("geyser", 0), alloc("geyser", 1),
              alloc("laundry", 1, 5.0), alloc("laundry", 2, 5.0), alloc("laundry", 3, 5.0)]
    assert check(allocs, apps) == []


# --------------------------------------------------------------------------- one test per violation


def test_capacity_exceeded_uses_safe_baseline() -> None:
    allocs = [alloc("geyser", 0), alloc("geyser", 1),
              alloc("laundry", 1), alloc("laundry", 2), alloc("laundry", 3)]
    v = check(allocs)
    assert codes(v) == {"CAPACITY_EXCEEDED"}
    assert [x.slot for x in v] == [1]


def test_too_few_slots() -> None:
    v = check(VALID[1:])
    assert codes(v) == {"WRONG_SLOT_COUNT"}
    assert v[0].appliance_id == "geyser"


def test_too_many_slots() -> None:
    v = check(VALID + [alloc("laundry", 5)])  # contiguous 2-5, but 4 slots instead of 3
    assert codes(v) == {"WRONG_SLOT_COUNT"}


def test_missing_appliance_is_wrong_slot_count() -> None:
    v = check([a for a in VALID if a["appliance_id"] != "laundry"])
    assert codes(v) == {"WRONG_SLOT_COUNT"}
    assert v[0].appliance_id == "laundry"


def test_outside_window() -> None:
    v = check([alloc("geyser", 0), alloc("geyser", 5)] + VALID[2:])
    assert codes(v) == {"OUTSIDE_WINDOW"}
    assert (v[0].appliance_id, v[0].slot) == ("geyser", 5)


def test_not_contiguous() -> None:
    v = check(VALID[:2] + [alloc("laundry", 2), alloc("laundry", 3), alloc("laundry", 5)])
    assert codes(v) == {"NOT_CONTIGUOUS"}
    assert v[0].appliance_id == "laundry"


def test_interruptible_may_be_split() -> None:
    laundry_later = [alloc("laundry", 4), alloc("laundry", 5), alloc("laundry", 6)]
    assert check([alloc("geyser", 0), alloc("geyser", 3)] + laundry_later) == []


def test_essential_appliance_in_list() -> None:
    apps = APPLIANCES + [{"appliance_id": "kitchen", "power_kw": 5.0, "required_slots": 1,
                          "earliest_slot": 0, "latest_slot": 23, "priority": "high",
                          "essential": True, "interruptible": False}]
    v = check(VALID + [alloc("kitchen", 10, 5.0)], apps)
    assert codes(v) == {"ESSENTIAL_APPLIANCE"}
    assert {x.appliance_id for x in v} == {"kitchen"}
    # Listed but not scheduled is still rejected: it belongs in the baseline.
    assert codes(check(VALID, apps)) == {"ESSENTIAL_APPLIANCE"}


def test_load_in_overloaded_slot() -> None:
    fc = forecast({4: (57.0, 5.0)})  # safe 62 kW > 60 kW
    v = check(VALID, fc=fc)
    assert codes(v) == {"OVERLOADED_SLOT"}
    assert v[0].slot == 4


def test_duplicate_allocation_same_slot() -> None:
    v = check(VALID + [alloc("geyser", 0)])
    assert codes(v) == {"DUPLICATE_ALLOCATION"}
    assert (v[0].appliance_id, v[0].slot) == ("geyser", 0)


def test_unknown_appliance() -> None:
    assert codes(check(VALID + [alloc("geyser", 5) | {"appliance_id": "ghost"}])) == {"UNKNOWN_APPLIANCE"}


def test_slot_out_of_horizon() -> None:
    apps = copy.deepcopy(APPLIANCES)
    apps[0]["latest_slot"] = 30  # bad appliance data must not let a slot past the horizon through
    v = check([alloc("geyser", 0), alloc("geyser", 24)] + VALID[2:], apps)
    assert "SLOT_OUT_OF_RANGE" in codes(v)


def test_power_mismatch() -> None:
    v = check([alloc("geyser", 0, 9.0)] + VALID[1:])
    assert codes(v) == {"POWER_MISMATCH"}


@pytest.mark.parametrize(
    "row",
    [{"appliance_id": "geyser", "assigned_slot": "0", "power_kw": 10.0},
     {"appliance_id": "geyser", "assigned_slot": True, "power_kw": 10.0},
     {"appliance_id": "geyser", "assigned_slot": 0, "power_kw": float("nan")},
     {"assigned_slot": 0, "power_kw": 10.0},
     "not-a-row"],
)
def test_malformed_allocation(row: Any) -> None:
    assert "MALFORMED_ALLOCATION" in codes(check(VALID + [row]))


def test_malformed_appliance() -> None:
    apps = copy.deepcopy(APPLIANCES)
    del apps[1]["required_slots"]
    assert "MALFORMED_APPLIANCE" in codes(check(VALID, apps))


def test_invalid_forecast_raises_input_error() -> None:
    fc = forecast()
    fc["forecast"] = fc["forecast"][:23]
    with pytest.raises(InputValidationError):
        check(VALID, fc=fc)


def test_violation_serialises() -> None:
    v = check(VALID[1:])[0]
    assert v.to_dict() == {"code": "WRONG_SLOT_COUNT", "message": v.message,
                           "appliance_id": "geyser", "slot": None}
