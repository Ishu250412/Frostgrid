"""Independent schedule validator.

Checks a published-shape schedule (allocation rows) against the forecast and the appliance
list. It shares no code with the schedulers: it reads appliances as plain mappings (so it can
also catch an essential appliance or malformed rows that the pydantic models would reject
earlier) and recomputes per-slot load from the allocations themselves. Only the forecast is
parsed with the contract model, and the kW→W conversions are the documented conservative ones
from ``optimisation.problem`` (safe baseline and power rounded up, capacity rounded down).

``validate_schedule`` returns a list of violations; an empty list means the schedule is valid.
A baseline overload with no flexible load in it is NOT a schedule violation (it is reported
as ``overloaded_slots``); placing any flexible load in such a slot is.

Replanning: ``locked_allocations`` are FIXED rows (operations already running or pinned). They
are not checked against an appliance window or slot count (they are not in ``appliances``), but
the schedule must contain exactly those rows, unchanged (``LOCKED_MOVED`` otherwise), and their
load counts in every capacity check. A slot where safe baseline + locked load alone exceeds
capacity is a locked-load overload: like a baseline overload it is not a violation by itself,
but any flexible load placed there is.
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel

from optimisation.models import ForecastResponse
from optimisation.problem import kw_to_w_ceil, kw_to_w_floor, parse_forecast, safe_baseline_w

ViolationCode = Literal[
    "MALFORMED_APPLIANCE",
    "DUPLICATE_APPLIANCE",
    "ESSENTIAL_APPLIANCE",
    "MALFORMED_ALLOCATION",
    "UNKNOWN_APPLIANCE",
    "SLOT_OUT_OF_RANGE",
    "DUPLICATE_ALLOCATION",
    "POWER_MISMATCH",
    "OUTSIDE_WINDOW",
    "WRONG_SLOT_COUNT",
    "NOT_CONTIGUOUS",
    "OVERLOADED_SLOT",
    "CAPACITY_EXCEEDED",
    "MALFORMED_LOCKED",
    "LOCKED_CONFLICT",
    "LOCKED_MOVED",
]


@dataclass(frozen=True, slots=True)
class Violation:
    code: ViolationCode
    message: str
    appliance_id: str | None = None
    slot: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _App:
    appliance_id: str
    power_w: int
    required_slots: int
    earliest_slot: int
    latest_slot: int
    interruptible: bool


def _as_mapping(obj: Any) -> Mapping[str, Any] | None:
    if isinstance(obj, BaseModel):
        return obj.model_dump()
    return obj if isinstance(obj, Mapping) else None


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_positive_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _read_appliances(
    appliances: Iterable[Any], violations: list[Violation]
) -> dict[str, _App]:
    apps: dict[str, _App] = {}
    for i, raw in enumerate(appliances):
        row = _as_mapping(raw)
        app_id = row.get("appliance_id") if row is not None else None
        label = app_id if isinstance(app_id, str) else None
        if row is None or not isinstance(app_id, str) or not app_id:
            violations.append(Violation("MALFORMED_APPLIANCE", f"appliances[{i}] has no appliance_id"))
            continue
        if row.get("essential") is True:
            violations.append(Violation(
                "ESSENTIAL_APPLIANCE",
                f"{app_id!r} is essential; essential loads are in the baseline and must not be "
                "scheduled as flexible load", label,
            ))
            continue
        ints = ("required_slots", "earliest_slot", "latest_slot")
        if (
            not _is_positive_number(row.get("power_kw"))
            or not all(_is_int(row.get(k)) for k in ints)
            or row["required_slots"] < 1
            or not isinstance(row.get("interruptible"), bool)
        ):
            violations.append(Violation(
                "MALFORMED_APPLIANCE", f"appliances[{i}] ({app_id!r}) has missing or invalid fields",
                label,
            ))
            continue
        if app_id in apps:
            violations.append(Violation("DUPLICATE_APPLIANCE", f"duplicate appliance_id {app_id!r}", label))
            continue
        apps[app_id] = _App(
            appliance_id=app_id,
            power_w=kw_to_w_ceil(row["power_kw"]),
            required_slots=row["required_slots"],
            earliest_slot=row["earliest_slot"],
            latest_slot=row["latest_slot"],
            interruptible=row["interruptible"],
        )
    return apps


def _read_locked(
    locked_allocations: Iterable[Any], num_slots: int, apps: Mapping[str, _App],
    violations: list[Violation],
) -> dict[tuple[str, int], int]:
    """(appliance_id, slot) → power in W for each well-formed locked row."""
    locked: dict[tuple[str, int], int] = {}
    for i, raw in enumerate(locked_allocations):
        row = _as_mapping(raw)
        app_id = row.get("appliance_id") if row is not None else None
        slot = row.get("assigned_slot") if row is not None else None
        power = row.get("power_kw") if row is not None else None
        if (not isinstance(app_id, str) or not app_id or not _is_int(slot)
                or not _is_positive_number(power) or not 0 <= slot < num_slots):
            violations.append(Violation(
                "MALFORMED_LOCKED",
                f"locked_allocations[{i}] needs appliance_id (str), assigned_slot in "
                f"0..{num_slots - 1}, power_kw (> 0)",
            ))
            continue
        if app_id in apps:
            violations.append(Violation(
                "LOCKED_CONFLICT",
                f"{app_id!r} is both locked and in the flexible appliance list", app_id, slot,
            ))
            continue
        if (app_id, slot) in locked:
            violations.append(Violation(
                "MALFORMED_LOCKED", f"locked {app_id!r} appears twice in slot {slot}", app_id, slot
            ))
            continue
        locked[(app_id, slot)] = kw_to_w_ceil(power)
    return locked


def validate_schedule(
    forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | BaseModel],
    allocations: Iterable[Mapping[str, Any] | BaseModel],
    locked_allocations: Iterable[Mapping[str, Any] | BaseModel] | None = None,
) -> list[Violation]:
    """All rule violations of ``allocations``; ``[]`` means valid.

    ``locked_allocations`` (replanning) are fixed rows that ``allocations`` must contain
    unchanged; their load counts toward capacity. Raises ``InputValidationError`` if the
    forecast itself is invalid (that is bad input, not a schedule violation).
    """
    fc = parse_forecast(forecast)
    num_slots = len(fc.forecast)
    capacity_w = kw_to_w_floor(fc.forecast[0].capacity_kw)
    safe_w = [safe_baseline_w(s.baseline_kw, s.uncertainty_kw) for s in fc.forecast]
    overloaded = {t for t, s in enumerate(safe_w) if s > capacity_w}

    violations: list[Violation] = []
    apps = _read_appliances(appliances, violations)
    essential_ids = {v.appliance_id for v in violations if v.code == "ESSENTIAL_APPLIANCE"}
    locked = _read_locked(locked_allocations or (), num_slots, apps, violations)
    locked_ids = {app_id for app_id, _ in locked}
    locked_w = [0] * num_slots
    for (_, t), w in locked.items():
        locked_w[t] += w
    locked_overloaded = {
        t for t in range(num_slots) if locked_w[t] and safe_w[t] + locked_w[t] > capacity_w
    }
    seen_locked: set[tuple[str, int]] = set()

    slots_by_app: dict[str, set[int]] = defaultdict(set)
    row_count: Counter[tuple[str, int]] = Counter()
    for i, raw in enumerate(allocations):
        row = _as_mapping(raw)
        app_id = row.get("appliance_id") if row is not None else None
        slot = row.get("assigned_slot") if row is not None else None
        power = row.get("power_kw") if row is not None else None
        if not isinstance(app_id, str) or not _is_int(slot) or not _is_positive_number(power):
            violations.append(Violation(
                "MALFORMED_ALLOCATION",
                f"allocations[{i}] needs appliance_id (str), assigned_slot (int), power_kw (> 0)",
            ))
            continue
        if app_id in locked_ids:
            key = (app_id, slot)
            if key not in locked or key in seen_locked or kw_to_w_ceil(power) != locked[key]:
                violations.append(Violation(
                    "LOCKED_MOVED",
                    f"locked {app_id!r} has an allocation in slot {slot} ({power} kW) that is not "
                    "one of its locked rows", app_id, slot,
                ))
            seen_locked.add(key)
            continue
        if app_id in essential_ids:
            violations.append(Violation(
                "ESSENTIAL_APPLIANCE", f"essential appliance {app_id!r} is allocated in slot {slot}",
                app_id, slot,
            ))
            continue
        app = apps.get(app_id)
        if app is None:
            violations.append(Violation(
                "UNKNOWN_APPLIANCE", f"allocation for unknown appliance {app_id!r}", app_id, slot
            ))
            continue
        if not 0 <= slot < num_slots:
            violations.append(Violation(
                "SLOT_OUT_OF_RANGE", f"{app_id!r} allocated to slot {slot}, outside 0..{num_slots - 1}",
                app_id, slot,
            ))
            continue
        row_count[(app_id, slot)] += 1
        if row_count[(app_id, slot)] == 2:
            violations.append(Violation(
                "DUPLICATE_ALLOCATION", f"{app_id!r} has more than one allocation in slot {slot}",
                app_id, slot,
            ))
        if kw_to_w_ceil(power) != app.power_w:
            violations.append(Violation(
                "POWER_MISMATCH",
                f"{app_id!r} slot {slot}: allocation power {power} kW differs from appliance power",
                app_id, slot,
            ))
        if not app.earliest_slot <= slot <= app.latest_slot:
            violations.append(Violation(
                "OUTSIDE_WINDOW",
                f"{app_id!r} allocated to slot {slot}, outside window "
                f"[{app.earliest_slot}, {app.latest_slot}]", app_id, slot,
            ))
        slots_by_app[app_id].add(slot)

    for app_id, app in apps.items():
        slots = sorted(slots_by_app.get(app_id, ()))
        if len(slots) != app.required_slots:
            violations.append(Violation(
                "WRONG_SLOT_COUNT",
                f"{app_id!r} runs in {len(slots)} slot(s), requires exactly {app.required_slots}",
                app_id,
            ))
        if not app.interruptible and slots and slots[-1] - slots[0] + 1 != len(slots):
            violations.append(Violation(
                "NOT_CONTIGUOUS", f"{app_id!r} is not interruptible but runs in slots {slots}", app_id
            ))

    for app_id, slot in sorted(set(locked) - seen_locked):
        violations.append(Violation(
            "LOCKED_MOVED", f"locked {app_id!r} is missing from slot {slot}", app_id, slot
        ))

    # Per-slot load from appliance power (not the row's power_kw), each (appliance, slot) once.
    flexible_w = [0] * num_slots
    for app_id, slots in slots_by_app.items():
        for t in slots:
            flexible_w[t] += apps[app_id].power_w
    for t in range(num_slots):
        if flexible_w[t] == 0:
            continue
        if t in overloaded:
            violations.append(Violation(
                "OVERLOADED_SLOT",
                f"slot {t} is a baseline overload (safe baseline {safe_w[t]} W > capacity "
                f"{capacity_w} W) but has {flexible_w[t]} W of flexible load", slot=t,
            ))
        elif t in locked_overloaded:
            violations.append(Violation(
                "OVERLOADED_SLOT",
                f"slot {t} is a locked-load overload (safe baseline {safe_w[t]} W + locked "
                f"{locked_w[t]} W > capacity {capacity_w} W) but has {flexible_w[t]} W of "
                "flexible load", slot=t,
            ))
        elif safe_w[t] + locked_w[t] + flexible_w[t] > capacity_w:
            locked_part = f" + locked {locked_w[t]} W" if locked_w[t] else ""
            violations.append(Violation(
                "CAPACITY_EXCEEDED",
                f"slot {t}: safe baseline {safe_w[t]} W{locked_part} + flexible {flexible_w[t]} W "
                f"> capacity {capacity_w} W", slot=t,
            ))
    return violations
