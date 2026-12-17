"""Named simulation scenarios: a mock forecast, a flexible appliance list and a tariff each.

Regenerate the JSON fixtures with::

    python -m optimisation.scenarios.scenarios            # writes tests/fixtures/
    python -m optimisation.scenarios.scenarios OUT_DIR

All output is simulated (``"source": "simulation"``, ``forecast_source: "mock"``).
"""

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from optimisation.scenarios.hostel import (
    COLD_WAVE_WEATHER,
    DEFAULT_START,
    SOURCE,
    HostelDay,
    _by_hour,
    appliances_for_forecast,
    build_forecast,
    flat_forecast,
    flexible_appliance_specs,
)
from optimisation.scenarios.tariff import tariff_for_slots

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    description: str
    forecast: dict[str, Any]
    appliances: list[dict[str, Any]]
    tariff: list[float]
    clipped_windows: list[dict[str, Any]]  # appliance windows cut by the horizon (see hostel.py)
    source: str = SOURCE


STACKED_GEYSER_GROUPS: tuple[str, ...] = ("a", "b", "c")


def _stacked_geysers(apps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annex geyser group C is added, and every geyser group in a session is requested at
    the session's first requested hour (06:00 and 18:00).

    With only groups A and B, stacking cannot beat ``normal``: there A (06:00-08:00) and
    B (07:00-09:00) already overlap at 07:00, so the uncontrolled peak would be identical.
    """
    for session in ("morning", "evening"):
        template = next(a for a in apps if a["appliance_id"] == f"geyser-group-a-{session}")
        apps.append({**template, "appliance_id": f"geyser-group-c-{session}"})
        by_id = {app["appliance_id"]: app for app in apps}
        for group in STACKED_GEYSER_GROUPS:
            by_id[f"geyser-group-{group}-{session}"]["requested_hour"] = template["requested_hour"]
    return apps


def overload_forecast(start=DEFAULT_START) -> dict[str, Any]:
    """Contract scenario 'baseline overload': flat 65 kW baseline, 5 kW margin, 60 kW capacity.

    Every slot is a baseline overload (safe baseline 70 kW > 60 kW), so no flexible load may
    be placed anywhere. Written to ``tests/fixtures/forecast_overload.json``.
    """
    forecast_id = f"sim-overload-{start.strftime('%Y%m%dT%H%M')}"
    return flat_forecast(65.0, 5.0, 60.0, forecast_id=forecast_id, scenario="overload", start=start)


# Exam-week emergency loads, classified ESSENTIAL (so baseline): extra common-room heaters
# kept on through the evening and the mess running a late-night service.
EXAM_WEEK_EXTRA_ESSENTIAL = {
    "common_room_heaters": _by_hour({(17, 23): 12.0}, 0.0),
    "mess_late_service": _by_hour({(20, 21): 10.0}, 0.0),
}


def _greedy_trap(apps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Two large non-interruptible loads with tight, overlapping morning windows.

    09:00-13:00 has low baseline, lowest at 10:00-12:00. Greedy places the high-priority boiler
    preheat first, in the block with the lowest worst-slot load (10:00-12:00); every remaining
    dryer block (10:00-12:00 or 11:00-13:00) then overlaps it at 11:00, stacking 40 kW there.
    A lower-peak valid schedule exists: boiler 09:00-11:00, dryers 11:00-13:00.
    """
    return apps + [
        # Mess steam-kettle boiler preheat before lunch; a preheat cycle cannot be paused.
        {"appliance_id": "mess-boiler-preheat", "power_kw": 20.0, "required_slots": 2,
         "earliest_hour": 9, "latest_hour": 12, "requested_hour": 9,
         "priority": "high", "essential": False, "interruptible": False},
        # Laundry tumble-dryer bank (4 x 5 kW) running one drying cycle on the morning wash.
        {"appliance_id": "laundry-dryer-bank", "power_kw": 20.0, "required_slots": 2,
         "earliest_hour": 10, "latest_hour": 12, "requested_hour": 10,
         "priority": "medium", "essential": False, "interruptible": False},
    ]


@dataclass(frozen=True, slots=True)
class _Spec:
    description: str
    day: HostelDay
    # Edits the default local-hour appliance specs; slots are assigned per forecast afterwards.
    appliances: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] = lambda apps: apps


_SPECS: dict[str, _Spec] = {
    "normal": _Spec(
        "Typical winter day (6-16 °C), 60 kW capacity, staggered geyser requests.",
        HostelDay(),
    ),
    "cold_wave": _Spec(
        "Cold wave (-2 to 6 °C): space heating raises the essential baseline and the "
        "forecast margin widens. Running every appliance at its requested slot "
        "overloads the 60 kW capacity.",
        HostelDay(weather=COLD_WAVE_WEATHER, uncertainty_relative=0.09),
    ),
    "simultaneous_geysers": _Spec(
        "Normal weather, but the annex geyser group C is switched on too and all three "
        "geyser groups are requested at the same slot (06:00 and 18:00), drawing 30 kW at "
        "once. The uncontrolled peak is above the normal scenario's.",
        HostelDay(),
        _stacked_geysers,
    ),
    "reduced_capacity": _Spec(
        "Normal weather with capacity derated to 45 kW (one feeder under maintenance).",
        HostelDay(capacity_kw=45.0),
    ),
    "essential_increase": _Spec(
        "Exam week: extra essential load (common-room heaters, late mess service) in the "
        "evening. The safe baseline alone exceeds capacity in some slots; those slots are "
        "a baseline overload and no flexible load may run there.",
        HostelDay(extra_essential=EXAM_WEEK_EXTRA_ESSENTIAL),
    ),
    "greedy_trap": _Spec(
        "Normal weather plus two 20 kW non-interruptible loads (mess boiler preheat, laundry "
        "dryer bank) with tight overlapping morning windows. Greedy's placement of the "
        "high-priority boiler blocks the dryers into the same slot; a lower-peak valid "
        "schedule exists (found by the MILP).",
        HostelDay(),
        _greedy_trap,
    ),
}

SCENARIO_NAMES: tuple[str, ...] = tuple(_SPECS)


def build_scenario(name: str, start=DEFAULT_START) -> Scenario:
    """Build one scenario. Deterministic for a given name and start."""
    try:
        spec = _SPECS[name]
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIO_NAMES)}")
    day = replace(spec.day, start=start)
    forecast_id = f"sim-{name.replace('_', '-')}-{start.strftime('%Y%m%dT%H%M')}"
    forecast = build_forecast(day, forecast_id=forecast_id, scenario=name)
    appliances, clipped = appliances_for_forecast(spec.appliances(flexible_appliance_specs()), forecast)
    return Scenario(
        name=name,
        description=spec.description,
        forecast=forecast,
        appliances=appliances,
        tariff=tariff_for_slots(start),
        clipped_windows=clipped,
    )


def all_scenarios(start=DEFAULT_START) -> dict[str, Scenario]:
    return {name: build_scenario(name, start) for name in SCENARIO_NAMES}


def fixture_files(scenario: Scenario) -> dict[str, Any]:
    """File name → JSON payload for one scenario."""
    files: dict[str, Any] = {
        f"forecast_{scenario.name}.json": scenario.forecast,
        f"appliances_{scenario.name}.json": scenario.appliances,
    }
    if scenario.name == "normal":
        files["appliances.json"] = scenario.appliances  # default list named in CLAUDE.md
    return files


def contract_fixture_files(start=DEFAULT_START) -> dict[str, Any]:
    """Flat forecasts for contract test scenarios that are not hostel-model scenarios."""
    return {"forecast_overload.json": overload_forecast(start)}


def _dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def write_fixtures(out_dir: Path = DEFAULT_FIXTURE_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    files: dict[str, Any] = {}
    for scenario in all_scenarios().values():
        files.update(fixture_files(scenario))
    files.update(contract_fixture_files())
    for filename, payload in files.items():
        path = out_dir / filename
        path.write_text(_dump(payload), encoding="utf-8")
        written.append(path)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FIXTURE_DIR
    for p in write_fixtures(target):
        print(p)
