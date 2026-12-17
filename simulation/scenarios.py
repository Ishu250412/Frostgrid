"""Named simulation scenarios: a mock forecast, a flexible appliance list and a tariff each.

Regenerate the JSON fixtures with::

    python -m simulation.scenarios            # writes tests/fixtures/
    python -m simulation.scenarios OUT_DIR

All output is simulated (``"source": "simulation"``, ``forecast_source: "mock"``).
"""

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from simulation.hostel import (
    COLD_WAVE_WEATHER,
    DEFAULT_START,
    SOURCE,
    HostelDay,
    _by_hour,
    build_forecast,
    flat_forecast,
    flexible_appliances,
)
from simulation.tariff import tariff_for_slots

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures"


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    description: str
    forecast: dict[str, Any]
    appliances: list[dict[str, Any]]
    tariff: list[float]
    source: str = SOURCE


STACKED_GEYSER_GROUPS: tuple[str, ...] = ("a", "b", "c")


def _stacked_geysers(apps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Annex geyser group C is added, and every geyser group in a session is requested at
    the session's first requested slot (06:00 and 18:00 with the default start).

    With only groups A and B, stacking cannot beat ``normal``: there A (slots 0-1) and
    B (slots 1-2) already overlap in slot 1, so the uncontrolled peak would be identical.
    """
    for session in ("morning", "evening"):
        template = next(a for a in apps if a["appliance_id"] == f"geyser-group-a-{session}")
        apps.append({**template, "appliance_id": f"geyser-group-c-{session}"})
        by_id = {app["appliance_id"]: app for app in apps}
        for group in STACKED_GEYSER_GROUPS:
            by_id[f"geyser-group-{group}-{session}"]["requested_slot"] = template["requested_slot"]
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

    Slots 3-6 (09:00-12:00) have low baseline, lowest at slots 4-5. Greedy places the
    high-priority boiler preheat first, in the block with the lowest worst-slot load (4-5);
    every remaining dryer block (4-5 or 5-6) then overlaps it in slot 5, stacking 40 kW there.
    A lower-peak valid schedule exists: boiler 3-4, dryers 5-6.
    """
    return apps + [
        # Mess steam-kettle boiler preheat before lunch; a preheat cycle cannot be paused.
        {"appliance_id": "mess-boiler-preheat", "power_kw": 20.0, "required_slots": 2,
         "earliest_slot": 3, "latest_slot": 6, "requested_slot": 3,
         "priority": "high", "essential": False, "interruptible": False},
        # Laundry tumble-dryer bank (4 x 5 kW) running one drying cycle on the morning wash.
        {"appliance_id": "laundry-dryer-bank", "power_kw": 20.0, "required_slots": 2,
         "earliest_slot": 4, "latest_slot": 6, "requested_slot": 4,
         "priority": "medium", "essential": False, "interruptible": False},
    ]


@dataclass(frozen=True, slots=True)
class _Spec:
    description: str
    day: HostelDay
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
    return Scenario(
        name=name,
        description=spec.description,
        forecast=build_forecast(day, forecast_id=forecast_id, scenario=name),
        appliances=spec.appliances(flexible_appliances()),
        tariff=tariff_for_slots(start),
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
