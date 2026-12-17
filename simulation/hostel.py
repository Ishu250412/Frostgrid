"""Synthetic winter hostel (``hostel-01``) used to generate mock forecasts and appliance lists.

Everything here is SIMULATED data, labelled ``"source": "simulation"``. No meter data is used.

Load classification (contract section 2):
- Essential / non-controllable loads (lighting, mess kitchen, base services, room plug loads,
  temperature-driven space heating) make up the BASELINE forecast.
- Flexible loads (geyser groups, laundry, tank pump, dishwasher, shuttle charger) are the
  APPLIANCE list the optimiser schedules. They never appear in the baseline.

Slot ``t`` starts at ``forecast_start + t hours``; with the default 06:00 start, slot 0 is
06:00-07:00 IST and slot 23 is 05:00-06:00 the next morning.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

SOURCE = "simulation"
SCHEMA_VERSION = "1.0"
FACILITY_ID = "hostel-01"
TIMEZONE_NAME = "Asia/Kolkata"
# Asia/Kolkata has no DST, so a fixed +05:30 offset is exact and needs no tzdata on Windows.
IST = timezone(timedelta(hours=5, minutes=30), TIMEZONE_NAME)

DEFAULT_CAPACITY_KW = 60.0
OCCUPANCY = 200
SLOT_MINUTES = 60
HORIZON_HOURS = 24
NUM_SLOTS = HORIZON_HOURS * 60 // SLOT_MINUTES
DEFAULT_START = datetime(2026, 12, 18, 6, 0, tzinfo=IST)
MODEL_VERSION = "sim-hostel-v1"

# Space heating is essential (occupants' room heaters, common rooms) and therefore baseline.
HEATING_SETPOINT_C = 18.0
HEATING_KW_PER_DEGC = 1.2


# --------------------------------------------------------------------------- weather


@dataclass(frozen=True, slots=True)
class Weather:
    """Daily temperature curve: minimum at 05:00, maximum at 14:00 local time."""

    t_min_c: float
    t_max_c: float

    def temperature_c(self, hour: int) -> float:
        span = self.t_max_c - self.t_min_c
        if 5 <= hour <= 14:
            frac = (hour - 5) / 9
            return self.t_min_c + span * (1 - math.cos(math.pi * frac)) / 2
        frac = ((hour - 14) % 24) / 15
        return self.t_max_c - span * (1 - math.cos(math.pi * frac)) / 2


NORMAL_WEATHER = Weather(t_min_c=6.0, t_max_c=16.0)
COLD_WAVE_WEATHER = Weather(t_min_c=-2.0, t_max_c=6.0)


# --------------------------------------------------------------------------- essential loads


def _by_hour(ranges: Mapping[tuple[int, int], float], default: float) -> tuple[float, ...]:
    """Build a 24-value hour-of-day profile from inclusive (start, end) hour ranges."""
    profile = [default] * 24
    for (start, end), kw in ranges.items():
        for h in range(start, end + 1):
            profile[h] = kw
    return tuple(profile)


# Hour-of-day profiles (index = local hour 0..23), kW.
BASE_SERVICES_KW = _by_hour({}, 6.0)  # fridges, Wi-Fi, security, pressure booster pumps
LIGHTING_KW = _by_hour({(6, 6): 4.0, (7, 8): 3.0, (9, 16): 2.0, (17, 17): 5.0,
                        (18, 22): 8.0, (23, 23): 5.0}, 3.0)
MESS_KITCHEN_KW = _by_hour({(6, 6): 5.0, (7, 9): 8.0, (12, 14): 9.0, (19, 21): 10.0}, 2.0)
PLUG_LOADS_KW = _by_hour({(6, 8): 4.0, (9, 16): 3.0, (17, 23): 6.0}, 2.0)
# Fraction of residents indoors (drives heating demand).
PRESENCE = _by_hour({(8, 8): 0.7, (9, 16): 0.4, (17, 21): 0.8}, 1.0)

ESSENTIAL_LOAD_NAMES: tuple[str, ...] = (
    "base_services", "lighting", "mess_kitchen", "plug_loads", "space_heating",
)


def space_heating_kw(hour: int, temperature_c: float) -> float:
    return HEATING_KW_PER_DEGC * max(0.0, HEATING_SETPOINT_C - temperature_c) * PRESENCE[hour]


def essential_loads_kw(
    hour: int,
    weather: Weather,
    extra_essential: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, float]:
    """Breakdown of essential (baseline) load in one local hour, kW."""
    loads = {
        "base_services": BASE_SERVICES_KW[hour],
        "lighting": LIGHTING_KW[hour],
        "mess_kitchen": MESS_KITCHEN_KW[hour],
        "plug_loads": PLUG_LOADS_KW[hour],
        "space_heating": space_heating_kw(hour, weather.temperature_c(hour)),
    }
    for name, profile in (extra_essential or {}).items():
        loads[name] = profile[hour]
    return loads


def baseline_kw(
    hour: int,
    weather: Weather,
    extra_essential: Mapping[str, Sequence[float]] | None = None,
) -> float:
    return round(sum(essential_loads_kw(hour, weather, extra_essential).values()), 1)


def uncertainty_kw(baseline: float, relative: float) -> float:
    """Additive upper-demand margin: 1.5 kW floor plus a fraction of the baseline."""
    return round(1.5 + relative * baseline, 1)


# --------------------------------------------------------------------------- flexible loads


def flexible_appliances() -> list[dict[str, Any]]:
    """Default flexible appliance list (contract appliance shape + ``requested_slot``).

    Slots are relative to a 06:00 forecast start. Fresh dicts every call (safe to mutate).
    """
    return [
        # Geyser groups heat storage tanks; a tank holds heat, so heating may be split.
        {"appliance_id": "geyser-group-a-morning", "power_kw": 10.0, "required_slots": 2,
         "earliest_slot": 0, "latest_slot": 4, "requested_slot": 0,
         "priority": "high", "essential": False, "interruptible": True},
        {"appliance_id": "geyser-group-b-morning", "power_kw": 10.0, "required_slots": 2,
         "earliest_slot": 0, "latest_slot": 4, "requested_slot": 1,
         "priority": "high", "essential": False, "interruptible": True},
        {"appliance_id": "geyser-group-a-evening", "power_kw": 10.0, "required_slots": 2,
         "earliest_slot": 10, "latest_slot": 16, "requested_slot": 12,
         "priority": "high", "essential": False, "interruptible": True},
        {"appliance_id": "geyser-group-b-evening", "power_kw": 10.0, "required_slots": 2,
         "earliest_slot": 10, "latest_slot": 16, "requested_slot": 13,
         "priority": "high", "essential": False, "interruptible": True},
        # A wash cycle cannot be paused mid-way.
        {"appliance_id": "laundry-01", "power_kw": 6.0, "required_slots": 3,
         "earliest_slot": 3, "latest_slot": 15, "requested_slot": 5,
         "priority": "low", "essential": False, "interruptible": False},
        {"appliance_id": "water-pump-overhead", "power_kw": 4.0, "required_slots": 2,
         "earliest_slot": 0, "latest_slot": 23, "requested_slot": 0,
         "priority": "medium", "essential": False, "interruptible": True},
        {"appliance_id": "mess-dishwasher", "power_kw": 3.5, "required_slots": 2,
         "earliest_slot": 16, "latest_slot": 22, "requested_slot": 16,
         "priority": "medium", "essential": False, "interruptible": False},
        {"appliance_id": "shuttle-ev-charger", "power_kw": 3.3, "required_slots": 4,
         "earliest_slot": 14, "latest_slot": 23, "requested_slot": 14,
         "priority": "low", "essential": False, "interruptible": True},
    ]


# --------------------------------------------------------------------------- forecast


@dataclass(frozen=True, slots=True)
class HostelDay:
    """Inputs for one simulated 24-hour forecast."""

    weather: Weather = NORMAL_WEATHER
    capacity_kw: float = DEFAULT_CAPACITY_KW
    uncertainty_relative: float = 0.06
    extra_essential: Mapping[str, Sequence[float]] = field(default_factory=dict)
    start: datetime = DEFAULT_START


def build_forecast(day: HostelDay, forecast_id: str, scenario: str) -> dict[str, Any]:
    """Contract-shaped mock forecast (section 4), labelled as simulation.

    ``generated_at`` equals ``start`` so output is deterministic.
    """
    if day.start.utcoffset() is None:
        raise ValueError("start must be offset-aware")
    slots = []
    for t in range(NUM_SLOTS):
        ts = day.start + timedelta(minutes=SLOT_MINUTES * t)
        base = baseline_kw(ts.astimezone(IST).hour, day.weather, day.extra_essential)
        slots.append({
            "timestamp": ts.isoformat(),
            "baseline_kw": base,
            "uncertainty_kw": uncertainty_kw(base, day.uncertainty_relative),
            "capacity_kw": day.capacity_kw,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "facility_id": FACILITY_ID,
        "forecast_id": forecast_id,
        "model_version": MODEL_VERSION,
        "forecast_source": "mock",
        "generated_at": day.start.isoformat(),
        "slot_minutes": SLOT_MINUTES,
        "horizon_hours": HORIZON_HOURS,
        "source": SOURCE,
        "scenario": scenario,
        "forecast": slots,
    }


def flat_forecast(
    baseline: float,
    uncertainty: float,
    capacity_kw: float,
    forecast_id: str,
    scenario: str,
    start: datetime = DEFAULT_START,
) -> dict[str, Any]:
    """Contract-shaped forecast with the same baseline/margin/capacity in every slot.

    Used for the contract test scenarios (e.g. 65 / 5 / 60 baseline overload), not derived
    from the hostel load model.
    """
    if start.utcoffset() is None:
        raise ValueError("start must be offset-aware")
    slots = [
        {
            "timestamp": (start + timedelta(minutes=SLOT_MINUTES * t)).isoformat(),
            "baseline_kw": baseline,
            "uncertainty_kw": uncertainty,
            "capacity_kw": capacity_kw,
        }
        for t in range(NUM_SLOTS)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "facility_id": FACILITY_ID,
        "forecast_id": forecast_id,
        "model_version": MODEL_VERSION,
        "forecast_source": "mock",
        "generated_at": start.isoformat(),
        "slot_minutes": SLOT_MINUTES,
        "horizon_hours": HORIZON_HOURS,
        "source": SOURCE,
        "scenario": scenario,
        "forecast": slots,
    }
