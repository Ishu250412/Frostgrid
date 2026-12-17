"""Tests for optimisation/scenarios/: hostel model, tariff, scenarios and the generated fixtures."""

import itertools
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from optimisation.models import ForecastResponse
from optimisation.problem import Problem, build_problem, parse_appliances
from optimisation.scenarios.hostel import (
    DEFAULT_CAPACITY_KW,
    DEFAULT_START,
    ESSENTIAL_LOAD_NAMES,
    IST,
    NUM_SLOTS,
    appliances_for_forecast,
    flat_forecast,
    flexible_appliance_specs,
)
from optimisation.scenarios.scenarios import (
    SCENARIO_NAMES,
    Scenario,
    all_scenarios,
    build_scenario,
    contract_fixture_files,
    fixture_files,
)
from optimisation.scenarios.tariff import TARIFF_BANDS, band_for_hour, tariff_for_slots

FIXTURES = Path(__file__).parent / "fixtures"
EXPECTED_SCENARIOS = {
    "normal", "cold_wave", "simultaneous_geysers", "reduced_capacity", "essential_increase",
    "greedy_trap",
}


@pytest.fixture(scope="module")
def scenarios() -> dict[str, Scenario]:
    return all_scenarios()


@pytest.fixture(scope="module")
def problems(scenarios: dict[str, Scenario]) -> dict[str, Problem]:
    return {name: build_problem(sc.forecast, sc.appliances) for name, sc in scenarios.items()}


def requested_flexible_kw(problem: Problem) -> list[float]:
    """Flexible load per slot if every appliance runs at its requested_slot (uncontrolled)."""
    load = [0.0] * problem.num_slots
    for app in problem.appliances:
        for t in range(app.requested_slot, app.requested_slot + app.required_slots):
            load[t] += app.power_kw
    return load


def has_feasible_schedule(problem: Problem) -> bool:
    """Exhaustive search (small instances only): can every appliance be placed so that
    safe baseline + flexible load <= capacity, with nothing in an overloaded slot?"""

    def options(app: Any) -> list[tuple[int, ...]]:
        if app.interruptible:
            window = range(app.earliest_slot, app.latest_slot + 1)
            return list(itertools.combinations(window, app.required_slots))
        last_start = app.latest_slot - app.required_slots + 1
        return [tuple(range(s, s + app.required_slots)) for s in range(app.earliest_slot, last_start + 1)]

    order = sorted(range(len(problem.appliances)), key=lambda i: len(options(problem.appliances[i])))
    used = [0] * problem.num_slots

    def place(k: int) -> bool:
        if k == len(order):
            return True
        i = order[k]
        p = problem.power_w[i]
        for slots in options(problem.appliances[i]):
            if all(used[t] + p <= problem.available_w[t] for t in slots):
                for t in slots:
                    used[t] += p
                if place(k + 1):
                    return True
                for t in slots:
                    used[t] -= p
        return False

    return place(0)


# --------------------------------------------------------------------------- scenario shape


def test_all_requested_scenarios_exist() -> None:
    assert set(SCENARIO_NAMES) == EXPECTED_SCENARIOS


def test_unknown_scenario_rejected() -> None:
    with pytest.raises(ValueError, match="unknown scenario"):
        build_scenario("heatwave")


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_forecast_passes_forecast_model(name: str, scenarios: dict[str, Scenario]) -> None:
    fc = scenarios[name].forecast
    model = ForecastResponse.model_validate(fc)
    assert model.forecast_source == "mock"
    assert model.facility_id == "hostel-01"
    assert len(model.forecast) == NUM_SLOTS
    assert fc["source"] == "simulation"
    assert fc["scenario"] == name
    assert scenarios[name].source == "simulation"


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_appliances_pass_appliance_model(name: str, scenarios: dict[str, Scenario]) -> None:
    apps = parse_appliances(scenarios[name].appliances, num_slots=NUM_SLOTS)
    assert apps, "scenario must have flexible appliances"
    assert all(not a.essential for a in apps)


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_timestamps_start_at_06_ist_and_are_offset_aware(
    name: str, scenarios: dict[str, Scenario]
) -> None:
    stamps = [datetime.fromisoformat(s["timestamp"]) for s in scenarios[name].forecast["forecast"]]
    assert stamps[0] == datetime(2026, 12, 18, 6, 0, tzinfo=IST)
    assert all(s.utcoffset() == timedelta(hours=5, minutes=30) for s in stamps)


def test_essential_loads_are_not_in_appliance_list() -> None:
    ids = {a["appliance_id"] for a in flexible_appliance_specs()}
    for essential in ESSENTIAL_LOAD_NAMES:
        assert not any(essential.replace("_", "-") in i for i in ids)


def test_default_appliance_list_has_required_loads() -> None:
    by_id = {a["appliance_id"]: a for a in flexible_appliance_specs()}
    geysers = [a for i, a in by_id.items() if i.startswith("geyser-group-")]
    assert {i.split("-")[2] for i in by_id if i.startswith("geyser-group-")} == {"a", "b"}
    assert all(g["power_kw"] == 10.0 for g in geysers)
    assert by_id["laundry-01"]["power_kw"] == 6.0
    assert by_id["laundry-01"]["interruptible"] is False


def test_scenarios_are_deterministic() -> None:
    assert all_scenarios() == all_scenarios()


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_default_06_start_clips_no_window(name: str, scenarios: dict[str, Scenario]) -> None:
    assert scenarios[name].clipped_windows == []


# --------------------------------------------------------------------------- local hours → slots


def forecast_at(hour: int, minute: int = 0) -> dict[str, Any]:
    start = DEFAULT_START.replace(hour=hour, minute=minute)
    return flat_forecast(25.0, 3.0, 60.0, forecast_id="t", scenario="t", start=start)


def spec(**overrides: Any) -> dict[str, Any]:
    base = {"appliance_id": "x", "power_kw": 1.0, "required_slots": 2, "earliest_hour": 6,
            "latest_hour": 10, "requested_hour": 7, "priority": "low", "essential": False,
            "interruptible": True}
    return {**base, **overrides}


def windows(apps: list[dict[str, Any]]) -> dict[str, tuple[int, int, int]]:
    return {a["appliance_id"]: (a["earliest_slot"], a["latest_slot"], a["requested_slot"])
            for a in apps}


def test_06_start_maps_default_specs_to_expected_slots() -> None:
    apps, clipped = appliances_for_forecast(flexible_appliance_specs(), forecast_at(6))
    assert clipped == []
    assert windows(apps) == {
        "geyser-group-a-morning": (0, 4, 0), "geyser-group-b-morning": (0, 4, 1),
        "geyser-group-a-evening": (10, 16, 12), "geyser-group-b-evening": (10, 16, 13),
        "laundry-01": (3, 15, 5), "water-pump-overhead": (0, 23, 0),
        "mess-dishwasher": (16, 22, 16), "shuttle-ev-charger": (14, 23, 14),
    }
    # Contract shape: hour fields replaced by slot fields, nothing else changed.
    for app, sp in zip(apps, flexible_appliance_specs()):
        assert not {"earliest_hour", "latest_hour", "requested_hour"} & set(app)
        assert {k: v for k, v in app.items() if not k.endswith("_slot")} == \
            {k: v for k, v in sp.items() if not k.endswith("_hour")}
    parse_appliances(apps, num_slots=NUM_SLOTS)


def test_midnight_start_keeps_geysers_in_the_morning_and_clips_overnight_loads() -> None:
    apps, clipped = appliances_for_forecast(flexible_appliance_specs(), forecast_at(0))
    w = windows(apps)
    assert w["geyser-group-a-morning"] == (6, 10, 6)  # 06:00-10:00 local
    assert w["geyser-group-b-evening"] == (16, 22, 19)
    assert w["water-pump-overhead"] == (0, 23, 6)  # any-hour window is never clipped
    assert w["mess-dishwasher"] == (22, 23, 22)
    assert w["shuttle-ev-charger"] == (20, 23, 20)
    assert clipped == [
        {"appliance_id": "mess-dishwasher", "window_local": "22:00-04:00",
         "unclipped_slots": [22, 28], "slots": [22, 23], "required_slots": 2, "dropped": False},
        {"appliance_id": "shuttle-ev-charger", "window_local": "20:00-05:00",
         "unclipped_slots": [20, 29], "slots": [20, 23], "required_slots": 4, "dropped": False},
    ]
    parse_appliances(apps, num_slots=NUM_SLOTS)


def test_window_clipped_at_horizon_start() -> None:
    # Start 08:00; window 06:00-10:00 requested 08:00 -> slots -2..2, clipped to 0..2.
    apps, clipped = appliances_for_forecast([spec(requested_hour=8)], forecast_at(8))
    assert windows(apps) == {"x": (0, 2, 0)}
    assert clipped[0]["unclipped_slots"] == [-2, 2] and clipped[0]["slots"] == [0, 2]


def test_clipped_window_too_short_is_dropped_and_reported() -> None:
    # Start 07:00: requested 06:00 is slot 23; window 06:00-10:00 -> slots 23..27, clipped to 23.
    apps, clipped = appliances_for_forecast(
        [spec(required_slots=1, requested_hour=6)], forecast_at(7))
    assert windows(apps) == {"x": (23, 23, 23)}
    apps, clipped = appliances_for_forecast([spec(requested_hour=6)], forecast_at(7))
    assert apps == []  # 2 slots needed, 1 left
    assert clipped[0]["dropped"] is True and clipped[0]["slots"] == [23, 23]


def test_requested_slot_moves_back_when_clipping_cuts_the_requested_run() -> None:
    # Start 09:00: requested 08:00 is slot 23; window 06:00-10:00 -> slots 21..25, clipped to
    # 21..23. A 2-slot run from slot 23 would leave the horizon, so it starts at 22.
    apps, clipped = appliances_for_forecast(
        [spec(requested_hour=8, required_slots=2)], forecast_at(9))
    assert windows(apps) == {"x": (21, 23, 22)}
    assert clipped[0]["requested_slot_from"] == 23 and clipped[0]["requested_slot"] == 22


def test_requested_hour_defaults_to_earliest_hour() -> None:
    sp = spec()
    del sp["requested_hour"]
    apps, _ = appliances_for_forecast([sp], forecast_at(6))
    assert windows(apps) == {"x": (0, 4, 0)}


def test_forecast_start_is_read_in_ist_whatever_the_offset() -> None:
    fc = forecast_at(6)
    for slot in fc["forecast"]:  # same instants, written in UTC
        slot["timestamp"] = datetime.fromisoformat(slot["timestamp"]).astimezone(
            timezone.utc).isoformat()
    apps, _ = appliances_for_forecast([spec()], fc)
    assert windows(apps) == {"x": (0, 4, 1)}


@pytest.mark.parametrize("overrides, match", [
    ({"earliest_hour": 24}, "integer hour"),
    ({"latest_hour": 6.5}, "integer hour"),
    ({"requested_hour": True}, "integer hour"),
    ({"requested_hour": 10}, "does not fit"),  # 2-slot run from 10:00 leaves the window
    ({"requested_hour": 11}, "does not fit"),
    ({"earliest_slot": 0}, "local hours"),
])
def test_invalid_specs_rejected(overrides: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        appliances_for_forecast([spec(**overrides)], forecast_at(6))


def test_forecast_must_be_offset_aware_on_the_hour_and_24_slots() -> None:
    naive = forecast_at(6)
    naive["forecast"][0]["timestamp"] = "2026-12-18T06:00:00"
    with pytest.raises(ValueError, match="offset-aware"):
        appliances_for_forecast([spec()], naive)
    with pytest.raises(ValueError, match="on the hour"):
        appliances_for_forecast([spec()], forecast_at(6, minute=30))
    short = forecast_at(6)
    short["forecast"] = short["forecast"][:23]
    with pytest.raises(ValueError, match="24 slots"):
        appliances_for_forecast([spec()], short)


# --------------------------------------------------------------------------- scenario behaviour


def test_normal_has_no_baseline_overload(problems: dict[str, Problem]) -> None:
    p = problems["normal"]
    assert p.capacity_kw == DEFAULT_CAPACITY_KW
    assert p.overloaded_slots == ()


def test_cold_wave_raises_baseline_and_margin(problems: dict[str, Problem]) -> None:
    normal, cold = problems["normal"], problems["cold_wave"]
    assert all(c > n for c, n in zip(cold.baseline_kw, normal.baseline_kw))
    assert all(c > n for c, n in zip(cold.uncertainty_kw, normal.uncertainty_kw))


def test_cold_wave_overloads_when_every_appliance_runs_at_requested_slot(
    problems: dict[str, Problem],
) -> None:
    p = problems["cold_wave"]
    flexible = requested_flexible_kw(p)
    point_total = [b + f for b, f in zip(p.baseline_kw, flexible)]
    assert max(point_total) > p.capacity_kw
    # ...but the baseline alone fits, so the overload is caused by flexible-load timing.
    assert p.overloaded_slots == ()


def test_simultaneous_geysers_stack_every_group(scenarios: dict[str, Scenario]) -> None:
    by_id = {a["appliance_id"]: a for a in scenarios["simultaneous_geysers"].appliances}
    for session in ("morning", "evening"):
        requested = {by_id[f"geyser-group-{g}-{session}"]["requested_slot"] for g in "abc"}
        assert len(requested) == 1, f"{session} geysers should share one requested slot"
    assert by_id["geyser-group-a-morning"]["requested_slot"] == 0  # 06:00
    normal = {a["appliance_id"]: a for a in scenarios["normal"].appliances}
    assert normal["geyser-group-a-morning"]["requested_slot"] != normal["geyser-group-b-morning"]["requested_slot"]
    assert "geyser-group-c-morning" not in normal


def test_simultaneous_geysers_uncontrolled_peak_above_normal(problems: dict[str, Problem]) -> None:
    def peak(p: Problem) -> float:
        return max(b + f for b, f in zip(p.baseline_kw, requested_flexible_kw(p)))

    assert peak(problems["simultaneous_geysers"]) > peak(problems["normal"])


def test_reduced_capacity_lowers_capacity_only(problems: dict[str, Problem]) -> None:
    normal, reduced = problems["normal"], problems["reduced_capacity"]
    assert reduced.capacity_kw < normal.capacity_kw
    assert reduced.baseline_kw == normal.baseline_kw
    assert reduced.uncertainty_kw == normal.uncertainty_kw


def test_essential_increase_reports_baseline_overload(problems: dict[str, Problem]) -> None:
    normal, inc = problems["normal"], problems["essential_increase"]
    assert all(i >= n for i, n in zip(inc.baseline_kw, normal.baseline_kw))
    assert inc.overloaded_slots, "safe baseline should exceed capacity in some slots"
    for t in inc.overloaded_slots:
        assert inc.available_w[t] < 0
        # Overload is reported as data, never clipped.
        assert inc.baseline_kw[t] + inc.uncertainty_kw[t] > inc.capacity_kw


def test_greedy_trap_adds_two_non_interruptible_loads_to_normal_day(
    scenarios: dict[str, Scenario],
) -> None:
    trap, normal = scenarios["greedy_trap"], scenarios["normal"]
    assert trap.forecast["forecast"] == normal.forecast["forecast"]
    extra = trap.appliances[len(normal.appliances):]
    assert trap.appliances[: len(normal.appliances)] == normal.appliances
    assert {a["appliance_id"] for a in extra} == {"mess-boiler-preheat", "laundry-dryer-bank"}
    for app in extra:
        assert app["interruptible"] is False and app["essential"] is False
        assert app["latest_slot"] - app["earliest_slot"] + 1 <= 4  # tight window


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_every_scenario_has_a_feasible_schedule(name: str, problems: dict[str, Problem]) -> None:
    assert has_feasible_schedule(problems[name])


# --------------------------------------------------------------------------- tariff


def test_tariff_bands_cover_each_hour_once() -> None:
    for hour in range(24):
        assert sum(b.start_hour <= hour < b.end_hour for b in TARIFF_BANDS) == 1
    with pytest.raises(ValueError):
        band_for_hour(24)


def test_tariff_has_24_positive_prices_aligned_to_local_hour() -> None:
    tariff = tariff_for_slots()
    assert len(tariff) == NUM_SLOTS
    assert all(p > 0 for p in tariff)
    # Slot 0 = 06:00 (morning peak), slot 12 = 18:00 (evening peak), slot 18 = 00:00 (off-peak).
    assert tariff[0] == band_for_hour(6).price_per_kwh
    assert tariff[12] == band_for_hour(18).price_per_kwh
    assert tariff[18] == band_for_hour(0).price_per_kwh
    assert tariff[12] > tariff[4] > tariff[18]


def test_tariff_rejects_naive_start() -> None:
    with pytest.raises(ValueError, match="offset-aware"):
        tariff_for_slots(datetime(2026, 12, 18, 6, 0))


# --------------------------------------------------------------------------- fixtures on disk


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_fixtures_match_generator(name: str, scenarios: dict[str, Scenario]) -> None:
    """Fails if fixtures are stale: regenerate with `python -m optimisation.scenarios.scenarios`."""
    for filename, payload in fixture_files(scenarios[name]).items():
        path = FIXTURES / filename
        assert path.exists(), f"missing fixture {path}"
        assert json.loads(path.read_text(encoding="utf-8")) == payload, f"{filename} is stale"


def test_contract_fixtures_match_generator() -> None:
    for filename, payload in contract_fixture_files().items():
        path = FIXTURES / filename
        assert path.exists(), f"missing fixture {path}"
        assert json.loads(path.read_text(encoding="utf-8")) == payload, f"{filename} is stale"


def test_overload_fixture_is_flat_65_5_60_and_fully_overloaded() -> None:
    forecast = json.loads((FIXTURES / "forecast_overload.json").read_text(encoding="utf-8"))
    assert forecast["source"] == "simulation"
    assert len(forecast["forecast"]) == NUM_SLOTS
    for slot in forecast["forecast"]:
        assert (slot["baseline_kw"], slot["uncertainty_kw"], slot["capacity_kw"]) == (65.0, 5.0, 60.0)
    apps = json.loads((FIXTURES / "appliances.json").read_text(encoding="utf-8"))
    problem = build_problem(forecast, apps)  # overload is valid data, not an input error
    assert problem.overloaded_slots == tuple(range(NUM_SLOTS))
    assert set(problem.available_w) == {-10_000}


@pytest.mark.parametrize("name", sorted(EXPECTED_SCENARIOS))
def test_fixtures_build_a_problem(name: str) -> None:
    forecast = json.loads((FIXTURES / f"forecast_{name}.json").read_text(encoding="utf-8"))
    apps = json.loads((FIXTURES / f"appliances_{name}.json").read_text(encoding="utf-8"))
    problem = build_problem(forecast, apps)
    assert problem.num_slots == NUM_SLOTS


# --------------------------------------------------------------------------- replanning scenario


def test_cold_wave_midday_replans_against_the_new_forecast() -> None:
    from optimisation.scenarios.replanning import build_replan_scenario
    from optimisation.validator import validate_schedule

    sc = build_replan_scenario("cold_wave_midday")
    assert sc.source == "simulation"
    assert sc.previous_schedule["status"] in ("OPTIMAL", "FEASIBLE")
    assert sc.new_forecast["forecast"][0]["timestamp"] == "2026-12-18T10:00:00+05:30"
    assert sc.new_forecast["forecast_id"] != sc.previous_schedule["forecast_id"]

    r = sc.run()
    d = r["diagnostics"]
    assert r["status"] in ("OPTIMAL", "FEASIBLE")
    assert r["forecast_id"] == sc.new_forecast["forecast_id"]
    assert r["schedule_version"] == sc.previous_schedule["schedule_version"] + 1
    assert d["replanned_from"]["shift_slots"] == 4
    locked = set(d["locked_appliances"])
    flexible = [a for a in d["replan_appliances"] if a["appliance_id"] not in locked]
    locked_rows = [x for x in r["allocations"] if x["appliance_id"] in locked]
    assert validate_schedule(sc.new_forecast, flexible, r["allocations"],
                             locked_allocations=locked_rows) == []
    every = {*d["executed_appliances"], *d["locked_appliances"], *d["rescheduled_appliances"],
             *d["missed_appliances"]}
    assert every == {a["appliance_id"] for a in sc.original.appliances}


def test_cold_wave_midday_lock_comes_from_the_running_non_interruptible_rule() -> None:
    from optimisation.scenarios.replanning import build_replan_scenario

    sc = build_replan_scenario("cold_wave_midday")
    assert sc.locked_appliance_ids == []  # no explicit operator lock
    r = sc.run()
    d = r["diagnostics"]
    assert d["locked_appliances"] == ["laundry-01"]
    by_id = {a["appliance_id"]: a for a in sc.original.appliances}
    assert by_id["laundry-01"]["interruptible"] is False
    # Genuinely mid-run at 10:00 (old slot 4): started before it, still running in it.
    prev = sorted(x["assigned_slot"] for x in sc.previous_schedule["allocations"]
                  if x["appliance_id"] == "laundry-01")
    assert min(prev) < 4 <= max(prev)
    assert "locked while running (non-interruptible): ['laundry-01']" in d["message"]
    assert "locked on request: []" in d["message"]
    # Remaining slots stay exactly where they were, shifted into the new frame.
    now = sorted(x["assigned_slot"] for x in r["allocations"] if x["appliance_id"] == "laundry-01")
    assert now == [t - 4 for t in prev if t >= 4]
    # No interruptible appliance is locked.
    assert all(by_id[i]["interruptible"] is False for i in d["locked_appliances"])


def test_cold_wave_midday_keeping_old_plan_violates_and_replan_fixes_it() -> None:
    from optimisation.scenarios.replanning import build_replan_scenario

    sc = build_replan_scenario("cold_wave_midday")
    keep = sc.keep_previous_plan()
    assert keep["capacity_violations"] > 0
    assert keep["diagnostics"]["locked_overload_slots"]  # the old plan's load is what overflows
    assert keep["diagnostics"]["baseline_overload_slots"] == []  # the replan has a way out
    r = sc.run("milp")
    assert r["status"] in ("OPTIMAL", "FEASIBLE") and r["strategy"] == "milp"
    assert r["capacity_violations"] == 0
    assert r["diagnostics"]["locked_overload_slots"] == []


def test_unknown_replan_scenario_is_rejected() -> None:
    from optimisation.scenarios.replanning import build_replan_scenario

    with pytest.raises(ValueError, match="unknown replan scenario"):
        build_replan_scenario("nope")
