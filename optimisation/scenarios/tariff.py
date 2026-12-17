"""Synthetic time-of-day tariff for ``hostel-01`` (SIMULATED, not a real utility tariff).

Prices are in INR/kWh, one value per forecast slot, looked up by the slot's local start hour.
The optimiser uses only relative differences between slots.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

from optimisation.scenarios.hostel import DEFAULT_START, IST, NUM_SLOTS, SLOT_MINUTES

SOURCE = "simulation"
CURRENCY = "INR"


@dataclass(frozen=True, slots=True)
class TariffBand:
    name: str
    start_hour: int  # inclusive, local time
    end_hour: int  # exclusive, local time
    price_per_kwh: float


# Covers all 24 hours exactly once.
TARIFF_BANDS: tuple[TariffBand, ...] = (
    TariffBand("off_peak", 0, 6, 5.0),
    TariffBand("morning_peak", 6, 10, 9.0),
    TariffBand("standard", 10, 18, 7.0),
    TariffBand("evening_peak", 18, 22, 10.0),
    TariffBand("off_peak", 22, 24, 5.0),
)


def band_for_hour(hour: int) -> TariffBand:
    for band in TARIFF_BANDS:
        if band.start_hour <= hour < band.end_hour:
            return band
    raise ValueError(f"hour {hour} is outside 0..23")


def tariff_for_slots(start: datetime = DEFAULT_START, num_slots: int = NUM_SLOTS) -> list[float]:
    """Price per kWh for each slot, by the slot's local (IST) start hour."""
    if start.utcoffset() is None:
        raise ValueError("start must be offset-aware")
    step = timedelta(minutes=SLOT_MINUTES)
    return [
        band_for_hour((start + step * t).astimezone(IST).hour).price_per_kwh
        for t in range(num_slots)
    ]
