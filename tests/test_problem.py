"""Tests for optimisation.models and optimisation.problem (contract scenarios + invalid input)."""

import copy
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from optimisation.models import Appliance, ScheduleResponse
from optimisation.problem import (
    InputValidationError,
    build_problem,
    kw_to_w_ceil,
    kw_to_w_floor,
    safe_baseline_w,
)

IST = timezone(timedelta(hours=5, minutes=30))
START = datetime(2026, 12, 18, 6, 0, tzinfo=IST)


def make_forecast(
    baseline: float | list[float],
    margin: float | list[float],
    capacity: float = 60.0,
    n: int = 24,
) -> dict[str, Any]:
    baselines = baseline if isinstance(baseline, list) else [baseline] * n
    margins = margin if isinstance(margin, list) else [margin] * n
    return {
        "schema_version": "1.0",
        "facility_id": "hostel-01",
        "forecast_id": "fc-test",
        "model_version": "mock-v1",
        "forecast_source": "mock",
        "generated_at": START.isoformat(),
        "slot_minutes": 60,
        "horizon_hours": 24,
        "forecast": [
            {
                "timestamp": (START + timedelta(hours=i)).isoformat(),
                "baseline_kw": baselines[i],
                "uncertainty_kw": margins[i],
                "capacity_kw": capacity,
            }
            for i in range(n)
        ],
    }


def make_appliance(**overrides: Any) -> dict[str, Any]:
    app = {
        "appliance_id": "geyser-01",
        "power_kw": 10.0,
        "required_slots": 1,
        "earliest_slot": 0,
        "latest_slot": 3,
        "priority": "high",
        "essential": False,
        "interruptible": False,
    }
    app.update(overrides)
    return app


# --------------------------------------------------------------------------- contract scenarios


@pytest.mark.parametrize(
    ("baseline", "margin", "capacity", "expected_available_kw"),
    [
        pytest.param(25.0, 3.0, 60.0, 32.0, id="normal"),
        pytest.param(40.0, 5.0, 60.0, 15.0, id="cold_wave"),
        pytest.param(52.0, 5.0, 60.0, 3.0, id="near_capacity"),
    ],
)
def test_contract_scenarios_available_capacity(
    baseline: float, margin: float, capacity: float, expected_available_kw: float
) -> None:
    p = build_problem(make_forecast(baseline, margin, capacity), [make_appliance()])
    assert p.num_slots == 24
    assert p.capacity_w == 60_000
    assert p.safe_baseline_w == (kw_to_w_ceil(baseline + margin),) * 24
    assert p.available_kw == (expected_available_kw,) * 24
    assert p.overloaded_slots == ()


def test_baseline_overload_all_slots_reported_not_rejected() -> None:
    p = build_problem(make_forecast(65.0, 5.0, 60.0), [make_appliance()])
    assert p.available_kw == (-10.0,) * 24  # negative: not clipped
    assert p.overloaded_slots == tuple(range(24))
    assert p.baseline_kw == (65.0,) * 24  # point baseline untouched
    assert p.uncertainty_kw == (5.0,) * 24  # margin untouched


def test_baseline_overload_single_slot_reported() -> None:
    baselines = [25.0] * 24
    margins = [3.0] * 24
    baselines[7], margins[7] = 65.0, 5.0
    p = build_problem(make_forecast(baselines, margins), [])
    assert p.overloaded_slots == (7,)
    assert p.available_w[7] == -10_000
    assert all(p.available_w[t] == 32_000 for t in range(24) if t != 7)


def test_exactly_at_capacity_is_not_overloaded() -> None:
    p = build_problem(make_forecast(55.0, 5.0, 60.0), [])
    assert p.available_w == (0,) * 24
    assert p.overloaded_slots == ()


def test_forecast_source_ml_and_seasonal_accepted() -> None:
    for source in ("ml", "seasonal_naive", "mock"):
        fc = make_forecast(25.0, 3.0)
        fc["forecast_source"] = source
        assert build_problem(fc, []).forecast_id == "fc-test"


def test_extra_forecast_fields_ignored() -> None:
    fc = make_forecast(25.0, 3.0)
    fc["notes"] = "added by ML later"
    fc["forecast"][0]["temperature_c"] = 4.0
    assert build_problem(fc, []).num_slots == 24


# --------------------------------------------------------------------------- unit conversion


def test_kw_to_w_rounding_direction() -> None:
    assert kw_to_w_ceil(25.0) == 25_000
    assert kw_to_w_ceil(25.1) == 25_100  # float noise must not push it to 25101
    assert kw_to_w_ceil(25.0001) == 25_001  # sub-watt rounds UP
    assert kw_to_w_floor(60.0) == 60_000
    assert kw_to_w_floor(59.9999) == 59_999  # sub-watt rounds DOWN
    assert kw_to_w_floor(0.1 + 0.2) == 300  # 0.30000000000000004 → 300


def test_safe_baseline_ceil() -> None:
    assert safe_baseline_w(25.0, 3.0) == 28_000
    assert safe_baseline_w(0.1, 0.2) == 300  # decimal sum 0.3 kW, no float noise (0.1+0.2 != 0.3)
    assert safe_baseline_w(0.1, 0.2001) == 301  # sub-watt rounds UP
    assert safe_baseline_w(35.0, 4.0) == 39_000  # contract example → 21 kW available


def test_fractional_capacity_floor_and_baseline_ceil() -> None:
    p = build_problem(make_forecast(25.0004, 3.0, 59.9996), [])
    assert p.capacity_w == 59_999
    assert p.safe_baseline_w[0] == 28_001
    assert p.available_w[0] == 31_998


def test_appliance_power_rounded_up() -> None:
    p = build_problem(make_forecast(25.0, 3.0), [make_appliance(power_kw=2.0005)])
    assert p.power_w == (2_001,)


# --------------------------------------------------------------------------- appliances


def test_requested_slot_defaults_to_earliest() -> None:
    app = Appliance.model_validate(make_appliance(earliest_slot=2, latest_slot=5))
    assert app.requested_slot == 2


def test_requested_slot_explicit() -> None:
    app = Appliance.model_validate(make_appliance(requested_slot=3))
    assert app.requested_slot == 3


def test_essential_defaults_false() -> None:
    raw = make_appliance()
    del raw["essential"]
    assert Appliance.model_validate(raw).essential is False


# --------------------------------------------------------------------------- invalid forecast


def _invalid_forecasts() -> list[Any]:
    cases = []

    def case(id_: str, mutate: Any, code: str = "INVALID_REQUEST") -> None:
        fc = make_forecast(25.0, 3.0)
        mutate(fc)
        cases.append(pytest.param(fc, code, id=id_))

    case("nan_baseline", lambda f: f["forecast"][3].update(baseline_kw=math.nan))
    case("inf_uncertainty", lambda f: f["forecast"][3].update(uncertainty_kw=math.inf))
    case("nan_capacity", lambda f: f["forecast"][0].update(capacity_kw=math.nan))
    case("negative_baseline", lambda f: f["forecast"][0].update(baseline_kw=-1.0))
    case("negative_uncertainty", lambda f: f["forecast"][0].update(uncertainty_kw=-0.5))
    case("zero_capacity", lambda f: [s.update(capacity_kw=0.0) for s in f["forecast"]])
    case("varying_capacity", lambda f: f["forecast"][5].update(capacity_kw=50.0))
    case("23_slots", lambda f: f["forecast"].pop())
    case("25_slots", lambda f: f["forecast"].append(dict(f["forecast"][-1])))
    case("empty_forecast", lambda f: f.update(forecast=[]))
    case("unsupported_version", lambda f: f.update(schema_version="2.0"), "UNSUPPORTED_SCHEMA")
    case("missing_version", lambda f: f.pop("schema_version"), "UNSUPPORTED_SCHEMA")
    case("slot_minutes_30", lambda f: f.update(slot_minutes=30))
    case("horizon_48", lambda f: f.update(horizon_hours=48))
    case("bad_source", lambda f: f.update(forecast_source="guess"))
    case("empty_forecast_id", lambda f: f.update(forecast_id="  "))
    case("missing_facility", lambda f: f.pop("facility_id"))
    case("naive_timestamp", lambda f: f["forecast"][0].update(timestamp="2026-12-18T06:00:00"))
    case("naive_generated_at", lambda f: f.update(generated_at="2026-12-18T06:00:00"))
    case("not_hour_aligned", lambda f: [
        s.update(timestamp=(START + timedelta(hours=i, minutes=15)).isoformat())
        for i, s in enumerate(f["forecast"])
    ])
    case("gap_in_slots", lambda f: f["forecast"][10].update(
        timestamp=(START + timedelta(hours=11)).isoformat()))
    case("duplicate_slot", lambda f: f["forecast"][10].update(
        timestamp=f["forecast"][9]["timestamp"]))
    case("reversed_order", lambda f: f["forecast"].reverse())
    case("string_baseline", lambda f: f["forecast"][0].update(baseline_kw="lots"))
    return cases


@pytest.mark.parametrize(("forecast", "code"), _invalid_forecasts())
def test_invalid_forecast_rejected(forecast: dict[str, Any], code: str) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        build_problem(forecast, [make_appliance()])
    err = exc_info.value
    assert err.error_code == code
    assert err.retryable is False
    assert err.message.startswith("forecast")  # message points at the offending field


def test_unsupported_version_message_is_clear() -> None:
    fc = make_forecast(25.0, 3.0)
    fc["schema_version"] = "2.0"
    with pytest.raises(InputValidationError, match=r"unsupported schema_version '2.0'"):
        build_problem(fc, [])


def test_wrong_slot_count_message_is_clear() -> None:
    fc = make_forecast(25.0, 3.0, n=23)
    with pytest.raises(InputValidationError, match=r"exactly 24 slots, got 23"):
        build_problem(fc, [])


def test_forecast_not_a_dict_rejected() -> None:
    with pytest.raises(InputValidationError, match="forecast must be an object"):
        build_problem([1, 2, 3], [])  # type: ignore[arg-type]


def test_error_payload_shape() -> None:
    fc = make_forecast(25.0, 3.0)
    fc["schema_version"] = "9.9"
    with pytest.raises(InputValidationError) as exc_info:
        build_problem(fc, [])
    payload = exc_info.value.to_payload("hostel-01")
    assert payload["error_code"] == "UNSUPPORTED_SCHEMA"
    assert payload["retryable"] is False
    assert set(payload) == {"schema_version", "facility_id", "error_code", "message", "retryable"}


def test_input_not_mutated() -> None:
    fc = make_forecast(25.0, 3.0)
    apps = [make_appliance()]
    fc_copy, apps_copy = copy.deepcopy(fc), copy.deepcopy(apps)
    build_problem(fc, apps)
    assert fc == fc_copy
    assert apps == apps_copy


# --------------------------------------------------------------------------- invalid appliances


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        pytest.param({"essential": True}, "essential", id="essential"),
        pytest.param({"earliest_slot": 5, "latest_slot": 3}, "after latest_slot", id="window_reversed"),
        pytest.param({"required_slots": 5}, "exceeds window", id="window_too_short"),
        pytest.param({"required_slots": 0}, "required_slots", id="zero_slots"),
        pytest.param({"latest_slot": 24}, "outside the horizon", id="beyond_horizon"),
        pytest.param({"earliest_slot": -1}, "earliest_slot", id="negative_slot"),
        pytest.param({"earliest_slot": 1.5}, "earliest_slot", id="fractional_slot"),
        pytest.param({"required_slots": True}, "required_slots", id="bool_as_int"),
        pytest.param({"power_kw": 0.0}, "power_kw", id="zero_power"),
        pytest.param({"power_kw": -3.0}, "power_kw", id="negative_power"),
        pytest.param({"power_kw": math.nan}, "power_kw", id="nan_power"),
        pytest.param({"power_kw": math.inf}, "power_kw", id="inf_power"),
        pytest.param({"priority": "urgent"}, "priority", id="bad_priority"),
        pytest.param({"interruptible": "yes"}, "interruptible", id="non_bool_flag"),
        pytest.param({"requested_slot": 4}, "requested_slot", id="requested_after_window"),
        pytest.param({"earliest_slot": 2, "requested_slot": 1}, "requested_slot", id="requested_before_window"),
        pytest.param({"required_slots": 2, "requested_slot": 3}, "requested_slot", id="requested_run_overflows"),
        pytest.param({"appliance_id": ""}, "appliance_id", id="empty_id"),
        pytest.param({"colour": "red"}, "colour", id="unknown_field"),
    ],
)
def test_invalid_appliance_rejected(overrides: dict[str, Any], fragment: str) -> None:
    with pytest.raises(InputValidationError) as exc_info:
        build_problem(make_forecast(25.0, 3.0), [make_appliance(**overrides)])
    assert exc_info.value.error_code == "INVALID_REQUEST"
    assert "appliances[0]" in exc_info.value.message
    assert fragment in exc_info.value.message


def test_missing_required_appliance_field() -> None:
    raw = make_appliance()
    del raw["interruptible"]
    with pytest.raises(InputValidationError, match=r"appliances\[0\]\.interruptible"):
        build_problem(make_forecast(25.0, 3.0), [raw])


def test_duplicate_appliance_ids_rejected() -> None:
    with pytest.raises(InputValidationError, match="duplicate appliance_id 'geyser-01'"):
        build_problem(make_forecast(25.0, 3.0), [make_appliance(), make_appliance()])


def test_all_appliance_errors_reported_together() -> None:
    apps = [make_appliance(appliance_id="a", power_kw=-1), make_appliance(appliance_id="b", latest_slot=30)]
    with pytest.raises(InputValidationError) as exc_info:
        build_problem(make_forecast(25.0, 3.0), apps)
    assert "appliances[0]" in exc_info.value.message
    assert "appliances[1]" in exc_info.value.message


def test_appliances_not_a_list_rejected() -> None:
    with pytest.raises(InputValidationError, match="must be a list"):
        build_problem(make_forecast(25.0, 3.0), make_appliance())  # type: ignore[arg-type]


# --------------------------------------------------------------------------- schedule model


def test_schedule_response_contract_example() -> None:
    s = ScheduleResponse.model_validate(
        {
            "schema_version": "1.0",
            "facility_id": "hostel-01",
            "forecast_id": "fc-001",
            "schedule_version": 1,
            "status": "FEASIBLE",
            "strategy": "milp",
            "original_peak_kw": 82.0,
            "optimised_peak_kw": 57.0,
            "peak_reduction_percent": 30.49,
            "capacity_violations": 0,
            "allocations": [{"appliance_id": "geyser-01", "assigned_slot": 2, "power_kw": 10.0}],
        }
    )
    dumped = s.model_dump(mode="json")
    assert dumped["diagnostics"] == {
        "overloaded_slots": [], "baseline_overload_slots": [], "solve_time_ms": None,
        "objective": None, "energy_cost_inr": None, "total_delay_slots": None,
        "priority_weighted_delay_slots": None, "message": None,
        "locked_overload_slots": [], "replanned_from": None, "executed_appliances": None,
        "locked_appliances": None, "rescheduled_appliances": None, "missed_appliances": None,
        "replan_appliances": None,
    }


def test_schedule_response_null_metrics_for_error() -> None:
    s = ScheduleResponse(
        facility_id="hostel-01", forecast_id="fc-001", schedule_version=1,
        status="ERROR", strategy="milp",
    )
    d = s.model_dump(mode="json")
    assert d["original_peak_kw"] is None
    assert d["peak_reduction_percent"] is None
    assert d["capacity_violations"] is None
    assert d["allocations"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"status": "INFEASIBLE",
                      "allocations": [{"appliance_id": "g", "assigned_slot": 0, "power_kw": 1.0}]},
                     id="infeasible_with_allocations"),
        pytest.param({"original_peak_kw": 0.0, "peak_reduction_percent": 0.0}, id="pct_with_zero_peak"),
        pytest.param({"status": "DONE"}, id="bad_status"),
        pytest.param({"strategy": "magic"}, id="bad_strategy"),
        pytest.param({"schema_version": "2.0"}, id="bad_version"),
        pytest.param({"optimised_peak_kw": math.nan}, id="nan_metric"),
    ],
)
def test_schedule_response_rejects_invalid(overrides: dict[str, Any]) -> None:
    base = {"facility_id": "hostel-01", "forecast_id": "fc-001", "schedule_version": 1,
            "status": "OPTIMAL", "strategy": "milp"}
    base.update(overrides)
    with pytest.raises(ValueError):
        ScheduleResponse.model_validate(base)
