"""Integration check: the ML forecaster's sample response feeds the optimiser unchanged.

``tests/fixtures/ml_forecast_sample.json`` is a byte-identical copy of
``ml/tests/fixtures/sample_forecast_response.json`` from branch ``feature/ml-forecast`` at commit
433f609 (git blob 82faf90e). It is a real model output (``forecast_source: "ml"``) for a
cold-wave day starting 2025-01-15 00:00 IST. Do not edit it by hand: re-copy it from the ML
branch when the ML output changes.

Appliance windows are configured in local clock hours and mapped onto this forecast's slots with
``appliances_for_forecast``, so slot 0 is 00:00 here (not 06:00 as in the simulated scenarios).
"""

import json
from pathlib import Path
from typing import Any

import pytest

from optimisation.models import ForecastResponse, ScheduleResponse
from optimisation.problem import build_problem
from optimisation.scheduler import optimise
from optimisation.validator import validate_schedule
from optimisation.scenarios.hostel import appliances_for_forecast, flexible_appliance_specs
from optimisation.scenarios.tariff import tariff_for_slots

SAMPLE = Path(__file__).parent / "fixtures" / "ml_forecast_sample.json"


@pytest.fixture(scope="module")
def raw() -> dict[str, Any]:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def apps(raw: dict[str, Any]) -> list[dict[str, Any]]:
    return appliances_for_forecast(flexible_appliance_specs(), raw).appliances


@pytest.fixture(scope="module")
def tariff(raw: dict[str, Any]) -> list[float]:
    fc = ForecastResponse.model_validate(raw)
    return tariff_for_slots(fc.forecast[0].timestamp, len(fc.forecast))


def test_sample_parses_into_our_forecast_model(raw: dict[str, Any]) -> None:
    fc = ForecastResponse.model_validate(raw)
    assert fc.schema_version == "1.0"
    assert fc.forecast_source == "ml"
    assert fc.facility_id == "hostel-01"
    assert len(fc.forecast) == fc.expected_slots == 24
    assert all(s.timestamp.utcoffset() is not None for s in fc.forecast)
    assert {s.capacity_kw for s in fc.forecast} == {60.0}


def test_sample_uses_only_contract_fields(raw: dict[str, Any]) -> None:
    # Our model ignores unknown fields; this catches a rename that would otherwise go unnoticed.
    assert set(raw) == set(ForecastResponse.model_fields)
    for slot in raw["forecast"]:
        assert set(slot) == {"timestamp", "baseline_kw", "uncertainty_kw", "capacity_kw"}


def test_appliance_windows_follow_local_clock_from_midnight_start(raw: dict[str, Any]) -> None:
    apps, clipped = appliances_for_forecast(flexible_appliance_specs(), raw)
    by_id = {a["appliance_id"]: a for a in apps}
    assert raw["forecast"][0]["timestamp"].startswith("2025-01-15T00:00")
    morning = by_id["geyser-group-a-morning"]
    assert (morning["earliest_slot"], morning["latest_slot"]) == (6, 10)  # 06:00-10:00 IST
    evening = by_id["geyser-group-a-evening"]
    assert (evening["earliest_slot"], evening["latest_slot"]) == (16, 22)  # 16:00-22:00 IST
    # Overnight windows run past 23:59 and are cut at the horizon end, but still fit.
    assert [(c["appliance_id"], c["slots"], c["dropped"]) for c in clipped] == [
        ("mess-dishwasher", [22, 23], False),
        ("shuttle-ev-charger", [20, 23], False),
    ]
    assert len(apps) == len(flexible_appliance_specs())


def test_sample_has_no_baseline_overload(raw: dict[str, Any], apps: list[dict[str, Any]]) -> None:
    problem = build_problem(raw, apps)
    assert problem.overloaded_slots == ()
    assert min(problem.available_kw) > 0


@pytest.mark.parametrize("strategy", ["milp", "greedy"])
def test_optimise_returns_valid_schedule_on_ml_forecast(
    raw: dict[str, Any], apps: list[dict[str, Any]], tariff: list[float], strategy: str
) -> None:
    result = optimise(raw, apps, tariff, strategy=strategy)
    ScheduleResponse.model_validate(result)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["status"] == ("OPTIMAL" if strategy == "milp" else "FEASIBLE")
    assert result["strategy"] == strategy
    assert result["forecast_id"] == raw["forecast_id"]
    assert result["capacity_violations"] == 0
    assert result["diagnostics"]["baseline_overload_slots"] == []
    assert validate_schedule(raw, apps, result["allocations"]) == []


def test_milp_peak_not_above_greedy_or_uncontrolled(
    raw: dict[str, Any], apps: list[dict[str, Any]], tariff: list[float]
) -> None:
    milp = optimise(raw, apps, tariff)
    greedy = optimise(raw, apps, tariff, strategy="greedy")
    assert milp["optimised_peak_kw"] <= greedy["optimised_peak_kw"]
    assert milp["optimised_peak_kw"] <= milp["original_peak_kw"]
