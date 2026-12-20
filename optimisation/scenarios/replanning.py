"""Replanning scenarios (SIMULATED): a published schedule, then a new forecast mid-horizon.

``cold_wave_midday``: the ``normal`` day's MILP schedule (forecast from 06:00) is published, with
one scenario-specific appliance request: the laundry (non-interruptible, 3 slots) is a morning wash
in 08:00-11:00, so every valid placement starts before 10:00 and is still running at 10:00. At 10:00
a SEVERE cold-wave forecast (-8 to 0 °C, 12 % margin) arrives, starting 10:00 (shift 4 slots).

Nothing is passed in ``locked_appliance_ids``: the laundry is locked by the replan rule for a
running non-interruptible appliance. Everything not yet executed is replanned against the new
forecast with ``optimisation.replan.replan``. Keeping the previous plan against the new forecast
breaks capacity; the replan does not. The running appliance is found from the published schedule,
not hard-coded.
"""

from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any

from optimisation.replan import replan
from optimisation.scenarios.hostel import (
    IST,
    SLOT_MINUTES,
    SOURCE,
    HostelDay,
    Weather,
    appliances_for_forecast,
    build_forecast,
    flexible_appliance_specs,
)
from optimisation.scenarios.scenarios import Scenario, build_scenario
from optimisation.scenarios.tariff import tariff_for_slots
from optimisation.scheduler import optimise

COLD_WAVE_MIDDAY_REPLAN_AT = datetime(2026, 12, 18, 10, 0, tzinfo=IST)
# Harsher than the ``cold_wave`` scenario (-2 to 6 °C, 9 % margin): with this forecast the
# previous plan exceeds capacity, which is the point of the scenario.
SEVERE_COLD_WAVE_DAY = HostelDay(weather=Weather(t_min_c=-8.0, t_max_c=0.0), uncertainty_relative=0.12)
MORNING_WASH = {"earliest_hour": 8, "latest_hour": 11, "requested_hour": 8}


@dataclass(frozen=True, slots=True)
class ReplanScenario:
    name: str
    description: str
    original: Scenario  # forecast, appliances (previous frame), tariff
    previous_schedule: dict[str, Any]  # published MILP schedule for ``original``
    previous_forecast_start: str
    new_forecast: dict[str, Any]
    new_tariff: list[float]
    locked_appliance_ids: list[str]  # explicit operator locks (none in cold_wave_midday)
    source: str = SOURCE

    def run(self, strategy: str = "milp", time_limit_s: float = 5.0) -> dict[str, Any]:
        """The replanned schedule for ``strategy``."""
        return replan(
            self.new_forecast, self.original.appliances, self.previous_schedule,
            self.previous_forecast_start, self.locked_appliance_ids, self.new_tariff,
            strategy=strategy, time_limit_s=time_limit_s,
        )

    def keep_previous_plan(self) -> dict[str, Any]:
        """No re-optimisation: every remaining slot of the previous plan is locked in place and
        evaluated against the new forecast (the "do nothing" comparison)."""
        all_ids = [a["appliance_id"] for a in self.original.appliances]
        return replan(
            self.new_forecast, self.original.appliances, self.previous_schedule,
            self.previous_forecast_start, all_ids, self.new_tariff,
        )


def running_non_interruptible(
    schedule: dict[str, Any], appliances: list[dict[str, Any]], shift: int
) -> list[str]:
    """Non-interruptible appliances that started before slot ``shift`` and run in slot ``shift``."""
    slots: dict[str, set[int]] = {}
    for row in schedule["allocations"]:
        slots.setdefault(row["appliance_id"], set()).add(row["assigned_slot"])
    return sorted(
        a["appliance_id"] for a in appliances
        if not a["interruptible"]
        and shift in slots.get(a["appliance_id"], ())
        and min(slots[a["appliance_id"]]) < shift
    )


def _morning_wash_specs() -> list[dict[str, Any]]:
    specs = flexible_appliance_specs()
    for spec in specs:
        if spec["appliance_id"] == "laundry-01":
            spec.update(MORNING_WASH)
    return specs


def cold_wave_midday() -> ReplanScenario:
    normal = build_scenario("normal")
    appliances, clipped = appliances_for_forecast(_morning_wash_specs(), normal.forecast)
    original = replace(
        normal, name="cold_wave_midday_original", appliances=appliances, clipped_windows=clipped,
        description="Normal day, laundry requested as a morning wash (08:00-11:00).",
    )
    previous = optimise(original.forecast, original.appliances, original.tariff, strategy="milp")
    if previous["status"] not in ("OPTIMAL", "FEASIBLE"):
        raise RuntimeError(f"normal MILP schedule is {previous['status']}; cannot build scenario")
    previous_start = original.forecast["forecast"][0]["timestamp"]
    start = COLD_WAVE_MIDDAY_REPLAN_AT
    shift = (start - datetime.fromisoformat(previous_start)) // timedelta(minutes=SLOT_MINUTES)
    running = running_non_interruptible(previous, original.appliances, shift)
    if not running:
        raise RuntimeError("no non-interruptible appliance is mid-run at the replan time")

    new_forecast = build_forecast(
        replace(SEVERE_COLD_WAVE_DAY, start=start),
        forecast_id=f"sim-cold-wave-midday-{start.strftime('%Y%m%dT%H%M')}",
        scenario="cold_wave_midday",
    )
    return ReplanScenario(
        name="cold_wave_midday",
        description=(
            "The normal day's MILP schedule (06:00 forecast; laundry requested as a morning wash, "
            "08:00-11:00) is published. At 10:00 a severe cold-wave forecast (-8 to 0 °C, 12 % "
            f"margin) arrives starting 10:00. {', '.join(map(repr, running))} started before 10:00 "
            "and cannot be interrupted, so the replan keeps its remaining slots (locked by rule, "
            "not by request). Keeping the previous plan would exceed capacity under the new "
            "forecast; everything not yet executed is replanned."
        ),
        original=original,
        previous_schedule=previous,
        previous_forecast_start=previous_start,
        new_forecast=new_forecast,
        new_tariff=tariff_for_slots(start),
        locked_appliance_ids=[],
    )


REPLAN_SCENARIOS = {"cold_wave_midday": cold_wave_midday}
REPLAN_SCENARIO_NAMES: tuple[str, ...] = tuple(REPLAN_SCENARIOS)


def build_replan_scenario(name: str) -> ReplanScenario:
    if name not in REPLAN_SCENARIOS:
        raise ValueError(
            f"unknown replan scenario {name!r}; choose from {', '.join(REPLAN_SCENARIO_NAMES)}"
        )
    return REPLAN_SCENARIOS[name]()
