"""Replanning: re-optimise a published schedule when a new forecast arrives mid-horizon.

``replan(new_forecast, appliances, previous_schedule, previous_forecast_start, ...) -> dict``

``appliances`` and ``previous_schedule`` are in the PREVIOUS slot frame (indices relative to
``previous_forecast_start``). Everything is converted through absolute timestamps:
``shift`` = whole slots from ``previous_forecast_start`` to the new forecast's first timestamp,
so old slot ``s`` is new slot ``s - shift``. Backward or non-slot-aligned shifts are rejected.

Each appliance falls into exactly one group:

- **executed**: its previous allocations before the new start already cover ``required_slots``.
  It is finished and dropped.
- **locked**: its remaining slots stay exactly where they were (shifted into the new frame):
  a non-interruptible appliance that started before the new start and is still running, or an
  appliance in ``locked_appliance_ids``. Locked load is fixed solver input.
- **rescheduled**: re-optimised with ``required_slots`` reduced by slots already executed
  (interruptible appliances that ran partly), its window shifted and clipped to the new horizon,
  and ``requested_slot`` shifted (moved to the new earliest slot if it has passed).
- **missed**: not finished and its window has passed (or what is left of it is too short for the
  remaining slots). Reported in ``diagnostics.missed_appliances`` with the reason; never dropped
  silently.

If safe baseline + locked load exceeds capacity in a slot, the locked load is kept, the slot is
reported in ``diagnostics.locked_overload_slots`` and no flexible load is placed there.

The result is a contract schedule with the NEW ``forecast_id``, ``schedule_version`` = previous
+ 1, and allocations that include the locked rows. It goes through the same strategy, validator
(locked rows checked as fixed) and MILP → greedy → INFEASIBLE/ERROR fallback as ``optimise``.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from pydantic import ValidationError

from optimisation.models import Allocation, Appliance, ForecastResponse, ScheduleResponse
from optimisation.problem import (
    InputValidationError,
    _format_validation_error,
    build_problem,
    parse_appliances,
    parse_forecast,
)
from optimisation.scheduler import schedule_problem


@dataclass(frozen=True, slots=True)
class ReplanPlan:
    """How each appliance is treated in the new frame (ids in input order)."""

    shift: int
    executed: list[str] = field(default_factory=list)
    locked: list[str] = field(default_factory=list)
    locked_running: list[str] = field(default_factory=list)  # auto-locked non-interruptible
    locked_rows: list[Allocation] = field(default_factory=list)  # new frame
    locked_appliances: list[Appliance] = field(default_factory=list)  # window = locked slots
    rescheduled: list[Appliance] = field(default_factory=list)  # new frame
    missed: dict[str, str] = field(default_factory=dict)  # appliance_id → reason


# --------------------------------------------------------------------------- input parsing


def _parse_start(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise InputValidationError(
                f"previous_forecast_start {value!r} is not an ISO 8601 timestamp"
            ) from exc
    if not isinstance(value, datetime):
        raise InputValidationError(
            f"previous_forecast_start must be a timestamp, got {type(value).__name__}"
        )
    if value.utcoffset() is None:
        raise InputValidationError("previous_forecast_start must be offset-aware")
    return value


def shift_slots(previous_start: datetime | str, new_start: datetime, slot_minutes: int) -> int:
    """Whole slots from ``previous_start`` to ``new_start``. Rejects backward or partial shifts."""
    delta = new_start - _parse_start(previous_start)
    step = timedelta(minutes=slot_minutes)
    if delta < timedelta(0):
        raise InputValidationError(
            f"new forecast starts at {new_start.isoformat()}, before the previous forecast "
            f"start {_parse_start(previous_start).isoformat()}; replanning cannot go backwards"
        )
    if delta % step:
        raise InputValidationError(
            f"the new forecast start is {delta} after the previous forecast start, not a whole "
            f"number of {slot_minutes}-minute slots"
        )
    return delta // step


def parse_previous_schedule(
    previous_schedule: Mapping[str, Any] | ScheduleResponse, facility_id: str
) -> ScheduleResponse:
    if isinstance(previous_schedule, ScheduleResponse):
        prev = previous_schedule
    elif isinstance(previous_schedule, Mapping):
        try:
            prev = ScheduleResponse.model_validate(dict(previous_schedule))
        except ValidationError as exc:
            raise InputValidationError(
                _format_validation_error("previous_schedule", exc)
            ) from exc
    else:
        raise InputValidationError(
            f"previous_schedule must be an object, got {type(previous_schedule).__name__}"
        )
    if prev.facility_id != facility_id:
        raise InputValidationError(
            f"previous_schedule is for facility {prev.facility_id!r}, the new forecast for "
            f"{facility_id!r}"
        )
    return prev


def _parse_locked_ids(
    locked_appliance_ids: Iterable[str] | None, apps: Sequence[Appliance]
) -> frozenset[str]:
    if locked_appliance_ids is None:
        return frozenset()
    if isinstance(locked_appliance_ids, (str, bytes)) or not isinstance(locked_appliance_ids, Iterable):
        raise InputValidationError("locked_appliance_ids must be a list of appliance ids")
    ids = list(locked_appliance_ids)
    known = {a.appliance_id for a in apps}
    unknown = sorted(str(i) for i in ids if i not in known)
    if unknown:
        raise InputValidationError(f"locked_appliance_ids {unknown} are not in appliances")
    return frozenset(ids)


def _previous_slots(
    prev: ScheduleResponse, apps: Sequence[Appliance], num_slots: int
) -> dict[str, list[int]]:
    """appliance_id → sorted previous slots (old frame)."""
    known = {a.appliance_id for a in apps}
    slots: dict[str, set[int]] = {a.appliance_id: set() for a in apps}
    errors: list[str] = []
    for row in prev.allocations:
        if row.appliance_id not in known:
            errors.append(f"previous_schedule allocates unknown appliance {row.appliance_id!r}")
        elif row.assigned_slot >= num_slots:
            errors.append(f"previous_schedule allocates {row.appliance_id!r} to slot "
                          f"{row.assigned_slot}, outside 0..{num_slots - 1}")
        else:
            slots[row.appliance_id].add(row.assigned_slot)
    if errors:
        raise InputValidationError("; ".join(errors))
    return {k: sorted(v) for k, v in slots.items()}


# --------------------------------------------------------------------------- classification


def _inconsistent(app_id: str, detail: str) -> InputValidationError:
    return InputValidationError(f"previous_schedule is inconsistent for {app_id!r}: {detail}")


def _shifted(app: Appliance, **update: int) -> Appliance:
    """A validated copy of ``app`` with new slot fields (``model_copy`` would skip validation)."""
    return Appliance.model_validate({**app.model_dump(), **update})


def _lock(plan: ReplanPlan, app: Appliance, future: Sequence[int]) -> None:
    plan.locked.append(app.appliance_id)
    plan.locked_rows.extend(
        Allocation(appliance_id=app.appliance_id, assigned_slot=t, power_kw=app.power_kw)
        for t in future
    )
    plan.locked_appliances.append(_shifted(
        app, required_slots=len(future), earliest_slot=future[0], latest_slot=future[-1],
        requested_slot=future[0],
    ))


def _reschedule(plan: ReplanPlan, app: Appliance, remaining: int, executed: int) -> None:
    shift = plan.shift
    earliest = max(app.earliest_slot - shift, 0)
    latest = app.latest_slot - shift
    progress = f"ran {executed} of {app.required_slots} slot(s)"
    if latest < 0:
        plan.missed[app.appliance_id] = (
            f"window [{app.earliest_slot}, {app.latest_slot}] (previous frame) ended before the "
            f"new forecast start; {progress}"
        )
        return
    if latest - earliest + 1 < remaining:
        plan.missed[app.appliance_id] = (
            f"only slots [{earliest}, {latest}] of its window are left, too few for the "
            f"{remaining} remaining slot(s); {progress}"
        )
        return
    requested = min(max(app.requested_slot - shift, earliest), latest - remaining + 1)
    plan.rescheduled.append(_shifted(
        app, required_slots=remaining, earliest_slot=earliest, latest_slot=latest,
        requested_slot=requested,
    ))


def classify(
    apps: Sequence[Appliance],
    previous_slots: Mapping[str, Sequence[int]],
    shift: int,
    locked_ids: frozenset[str],
) -> ReplanPlan:
    """Split appliances into executed / locked / rescheduled / missed for the new frame."""
    plan = ReplanPlan(shift=shift)
    for app in apps:
        app_id = app.appliance_id
        slots = previous_slots.get(app_id, [])
        executed = [s for s in slots if s < shift]
        future = [s - shift for s in slots if s >= shift]
        remaining = app.required_slots - len(executed)

        if remaining <= 0:
            plan.executed.append(app_id)
            continue

        running = not app.interruptible and bool(executed)
        if running:
            # Started before the new start and not finished: must continue where it is.
            if not future:
                raise _inconsistent(app_id, f"non-interruptible, started in slot {executed[0]} "
                                            "but has no slots left after the new start")
            block = executed + [s + shift for s in future]
            if block[-1] - block[0] + 1 != len(block):
                raise _inconsistent(app_id, f"non-interruptible but scheduled in slots {slots}")
            plan.locked_running.append(app_id)
        if running or app_id in locked_ids:
            if len(future) != remaining:
                raise _inconsistent(app_id, f"cannot lock: {len(future)} future slot(s) "
                                            f"scheduled, {remaining} still required")
            _lock(plan, app, future)
            continue

        _reschedule(plan, app, remaining, len(executed))
    return plan


# --------------------------------------------------------------------------- public API


def _summary_note(prev: ScheduleResponse, plan: ReplanPlan) -> str:
    requested = [i for i in plan.locked if i not in plan.locked_running]
    parts = [
        f"replanned from forecast {prev.forecast_id!r} schedule v{prev.schedule_version}, "
        f"shifted {plan.shift} slot(s)",
        f"executed (dropped): {plan.executed}",
        f"locked while running (non-interruptible): {plan.locked_running}",
        f"locked on request: {requested}",
        f"rescheduled: {[a.appliance_id for a in plan.rescheduled]}",
    ]
    if plan.missed:
        parts.append("MISSED: " + "; ".join(f"{k!r}: {v}" for k, v in plan.missed.items()))
    return "; ".join(parts)


def replan(
    new_forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | Appliance],
    previous_schedule: Mapping[str, Any] | ScheduleResponse,
    previous_forecast_start: datetime | str,
    locked_appliance_ids: Iterable[str] | None = None,
    tariff: Sequence[float] | None = None,
    strategy: str = "milp",
    time_limit_s: float = 5.0,
) -> dict[str, Any]:
    """Re-optimise ``previous_schedule`` against ``new_forecast`` (see module docstring).

    ``tariff`` is per slot of the NEW forecast. Raises ``InputValidationError`` for invalid input
    (including a previous schedule that contradicts the appliance list).
    """
    fc = parse_forecast(new_forecast)
    num_slots = len(fc.forecast)
    shift = shift_slots(previous_forecast_start, fc.forecast[0].timestamp, fc.slot_minutes)
    prev = parse_previous_schedule(previous_schedule, fc.facility_id)
    apps = parse_appliances(list(appliances), num_slots=num_slots)  # previous frame, same length
    locked_ids = _parse_locked_ids(locked_appliance_ids, apps)

    plan = classify(apps, _previous_slots(prev, apps, num_slots), shift, locked_ids)
    problem = build_problem(fc, plan.rescheduled, locked_allocations=plan.locked_rows)
    in_frame = sorted([*plan.rescheduled, *plan.locked_appliances], key=lambda a: a.appliance_id)
    return schedule_problem(
        fc, problem, tariff, strategy, time_limit_s,
        schedule_version=prev.schedule_version + 1,
        notes=[_summary_note(prev, plan)],
        extra_diagnostics={
            "replanned_from": {"forecast_id": prev.forecast_id,
                               "schedule_version": prev.schedule_version, "shift_slots": shift},
            "executed_appliances": plan.executed,
            "locked_appliances": plan.locked,
            "rescheduled_appliances": [a.appliance_id for a in plan.rescheduled],
            "missed_appliances": list(plan.missed),
            "replan_appliances": [a.model_dump(mode="json") for a in in_frame],
        },
    )
