"""Problem construction: input validation, unit conversion and per-slot capacity.

The solver works in integer watts. Conversions are conservative:
safe baseline and appliance power are rounded UP, capacity is rounded DOWN.
Decimal arithmetic on the float's shortest repr avoids float noise
(e.g. ``25.1 * 1000 == 25100.000000000004`` would otherwise ceil to 25101 W).

Baseline overload (safe baseline > capacity) is valid data: it is reported in
``Problem.overloaded_slots``, never clipped and never raised as an error.

LOCKED load (replanning: operations already running or pinned by the operator, see
``optimisation.replan``) is fixed input: it is added to the load of its slots and can never move.
If safe baseline + locked load exceeds capacity in a slot, the locked load is kept, the slot is
reported in ``Problem.locked_overload_slots``, and no flexible load may be placed there.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Literal

from pydantic import ValidationError

from optimisation.models import Allocation, Appliance, ForecastResponse

W_PER_KW = 1000

ErrorCode = Literal["INVALID_REQUEST", "UNSUPPORTED_SCHEMA"]


class InputValidationError(ValueError):
    """Invalid optimiser input. Not retryable: the input must be corrected."""

    def __init__(self, message: str, error_code: ErrorCode = "INVALID_REQUEST") -> None:
        super().__init__(message)
        self.message = message
        self.error_code: ErrorCode = error_code
        self.retryable = False

    def to_payload(self, facility_id: str | None = None) -> dict[str, Any]:
        """Error payload shaped like contract section 8."""
        return {
            "schema_version": "1.0",
            "facility_id": facility_id,
            "error_code": self.error_code,
            "message": self.message,
            "retryable": self.retryable,
        }


# --------------------------------------------------------------------------- conversion


def _kw_to_w_decimal(kw: float) -> Decimal:
    return Decimal(repr(float(kw))) * W_PER_KW


def kw_to_w_ceil(kw: float) -> int:
    """kW → integer W, rounded up (conservative for loads)."""
    return int(_kw_to_w_decimal(kw).to_integral_value(rounding=ROUND_CEILING))


def kw_to_w_floor(kw: float) -> int:
    """kW → integer W, rounded down (conservative for capacity)."""
    return int(_kw_to_w_decimal(kw).to_integral_value(rounding=ROUND_FLOOR))


def w_to_kw(w: int) -> float:
    return w / W_PER_KW


# --------------------------------------------------------------------------- per-slot maths


def safe_baseline_w(baseline_kw: float, uncertainty_kw: float) -> int:
    """Conservative baseline in W: ceil((baseline + uncertainty) * 1000)."""
    total = Decimal(repr(float(baseline_kw))) + Decimal(repr(float(uncertainty_kw)))
    return int((total * W_PER_KW).to_integral_value(rounding=ROUND_CEILING))


def available_capacity_w(
    capacity_w: int, safe_baselines_w: Sequence[int], locked_w: Sequence[int] | None = None
) -> tuple[int, ...]:
    """Headroom for flexible load per slot, after safe baseline and locked load.
    Negative means overload (never clipped)."""
    locked = locked_w if locked_w is not None else [0] * len(safe_baselines_w)
    return tuple(capacity_w - s - lk for s, lk in zip(safe_baselines_w, locked, strict=True))


def overloaded_slots(available_w: Sequence[int]) -> tuple[int, ...]:
    """Slots where safe baseline alone exceeds capacity."""
    return tuple(t for t, a in enumerate(available_w) if a < 0)


# --------------------------------------------------------------------------- validation


def _format_validation_error(prefix: str, exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_url=False):
        loc = ".".join(str(p) for p in err["loc"])
        where = f"{prefix}.{loc}" if loc else prefix
        parts.append(f"{where}: {err['msg']}")
    return "; ".join(parts)


def _is_schema_version_error(exc: ValidationError) -> bool:
    return any(err["loc"][:1] == ("schema_version",) for err in exc.errors(include_url=False))


def parse_forecast(forecast: Mapping[str, Any] | ForecastResponse) -> ForecastResponse:
    if isinstance(forecast, ForecastResponse):
        return forecast
    if not isinstance(forecast, Mapping):
        raise InputValidationError(f"forecast must be an object, got {type(forecast).__name__}")
    try:
        return ForecastResponse.model_validate(dict(forecast))
    except ValidationError as exc:
        code: ErrorCode = "UNSUPPORTED_SCHEMA" if _is_schema_version_error(exc) else "INVALID_REQUEST"
        raise InputValidationError(_format_validation_error("forecast", exc), code) from exc


def parse_appliances(
    appliances: Iterable[Mapping[str, Any] | Appliance], num_slots: int
) -> tuple[Appliance, ...]:
    if isinstance(appliances, (str, bytes, Mapping)) or not isinstance(appliances, Iterable):
        raise InputValidationError("appliances must be a list of appliance objects")

    parsed: list[Appliance] = []
    errors: list[str] = []
    for i, raw in enumerate(appliances):
        try:
            app = raw if isinstance(raw, Appliance) else Appliance.model_validate(raw)
        except ValidationError as exc:
            errors.append(_format_validation_error(f"appliances[{i}]", exc))
            continue
        if app.latest_slot >= num_slots:
            errors.append(
                f"appliances[{i}].latest_slot: {app.latest_slot} is outside the horizon "
                f"(slots 0..{num_slots - 1})"
            )
            continue
        parsed.append(app)

    seen: set[str] = set()
    for app in parsed:
        if app.appliance_id in seen:
            errors.append(f"duplicate appliance_id {app.appliance_id!r}")
        seen.add(app.appliance_id)

    if errors:
        raise InputValidationError("; ".join(errors))
    return tuple(parsed)


def parse_locked_allocations(
    rows: Iterable[Mapping[str, Any] | Allocation] | None, num_slots: int
) -> tuple[Allocation, ...]:
    """Locked (fixed) allocation rows, validated and ordered by slot then appliance_id."""
    if rows is None:
        return ()
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise InputValidationError("locked_allocations must be a list of allocation objects")
    parsed: list[Allocation] = []
    errors: list[str] = []
    seen: set[tuple[str, int]] = set()
    for i, raw in enumerate(rows):
        try:
            row = raw if isinstance(raw, Allocation) else Allocation.model_validate(raw)
        except ValidationError as exc:
            errors.append(_format_validation_error(f"locked_allocations[{i}]", exc))
            continue
        if row.assigned_slot >= num_slots:
            errors.append(f"locked_allocations[{i}].assigned_slot: {row.assigned_slot} is outside "
                          f"the horizon (slots 0..{num_slots - 1})")
            continue
        key = (row.appliance_id, row.assigned_slot)
        if key in seen:
            errors.append(f"locked_allocations: {row.appliance_id!r} appears twice in slot "
                          f"{row.assigned_slot}")
        seen.add(key)
        parsed.append(row)
    if errors:
        raise InputValidationError("; ".join(errors))
    return tuple(sorted(parsed, key=lambda r: (r.assigned_slot, r.appliance_id)))


# --------------------------------------------------------------------------- problem


@dataclass(frozen=True, slots=True)
class Problem:
    """Validated, solver-ready problem. Integer watts for everything the solver touches."""

    facility_id: str
    forecast_id: str
    slot_minutes: int
    timestamps: tuple[datetime, ...]
    baseline_kw: tuple[float, ...]  # point forecast (for peak metrics)
    uncertainty_kw: tuple[float, ...]
    capacity_kw: float
    capacity_w: int  # floor
    safe_baseline_w: tuple[int, ...]  # ceil(baseline + uncertainty)
    available_w: tuple[int, ...]  # capacity_w - safe_baseline_w; may be negative
    overloaded_slots: tuple[int, ...]
    appliances: tuple[Appliance, ...]
    power_w: tuple[int, ...]  # ceil(power_kw), aligned with appliances
    # Replanning: fixed load that cannot move (empty / zeros for a normal schedule).
    locked: tuple[Allocation, ...] = ()
    locked_w: tuple[int, ...] = ()  # per slot, Σ ceil(power_kw) of locked rows
    locked_kw: tuple[float, ...] = ()  # per slot, Σ power_kw of locked rows (for peak metrics)
    locked_overload_slots: tuple[int, ...] = ()  # locked load present, safe + locked > capacity

    @property
    def num_slots(self) -> int:
        return len(self.timestamps)

    @property
    def available_kw(self) -> tuple[float, ...]:
        return tuple(w_to_kw(a) for a in self.available_w)

    @property
    def safe_baseline_kw(self) -> tuple[float, ...]:
        return tuple(w_to_kw(s) for s in self.safe_baseline_w)

    @property
    def fixed_w(self) -> tuple[int, ...]:
        """Safe baseline + locked load per slot, W: the load flexible appliances add to."""
        if not self.locked_w:
            return self.safe_baseline_w
        return tuple(s + lk for s, lk in zip(self.safe_baseline_w, self.locked_w))

    @property
    def point_fixed_kw(self) -> tuple[float, ...]:
        """Point baseline + locked load per slot, kW (for peak metrics)."""
        if not self.locked_kw:
            return self.baseline_kw
        return tuple(b + lk for b, lk in zip(self.baseline_kw, self.locked_kw))

    @property
    def blocked_slots(self) -> tuple[int, ...]:
        """Slots where no flexible load may go: baseline overload or locked-load overload."""
        return tuple(t for t, a in enumerate(self.available_w) if a < 0)


def build_problem(
    forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | Appliance],
    locked_allocations: Iterable[Mapping[str, Any] | Allocation] | None = None,
) -> Problem:
    """Validate inputs and build the per-slot capacity picture.

    ``locked_allocations`` (replanning) are fixed load rows; their appliance ids must not also be
    in ``appliances``. Raises InputValidationError for malformed input. A baseline overload or a
    locked-load overload is NOT an error.
    """
    fc = parse_forecast(forecast)
    slots = fc.forecast
    num_slots = len(slots)
    apps = parse_appliances(appliances, num_slots=num_slots)
    locked = parse_locked_allocations(locked_allocations, num_slots)
    both = sorted({r.appliance_id for r in locked} & {a.appliance_id for a in apps})
    if both:
        raise InputValidationError(
            f"appliances {both} are both locked and flexible; a locked appliance cannot move"
        )

    capacity_kw = slots[0].capacity_kw  # constant across horizon (validated)
    capacity_w = kw_to_w_floor(capacity_kw)
    safe_w = tuple(safe_baseline_w(s.baseline_kw, s.uncertainty_kw) for s in slots)
    locked_w = [0] * num_slots
    locked_kw = [0.0] * num_slots
    for row in locked:
        locked_w[row.assigned_slot] += kw_to_w_ceil(row.power_kw)
        locked_kw[row.assigned_slot] += row.power_kw
    avail_w = available_capacity_w(capacity_w, safe_w, locked_w)
    locked_overload = tuple(
        t for t in range(num_slots) if locked_w[t] > 0 and safe_w[t] + locked_w[t] > capacity_w
    )

    return Problem(
        facility_id=fc.facility_id,
        forecast_id=fc.forecast_id,
        slot_minutes=fc.slot_minutes,
        timestamps=tuple(s.timestamp for s in slots),
        baseline_kw=tuple(s.baseline_kw for s in slots),
        uncertainty_kw=tuple(s.uncertainty_kw for s in slots),
        capacity_kw=capacity_kw,
        capacity_w=capacity_w,
        safe_baseline_w=safe_w,
        available_w=avail_w,
        overloaded_slots=overloaded_slots(available_capacity_w(capacity_w, safe_w)),  # baseline only
        appliances=apps,
        power_w=tuple(kw_to_w_ceil(a.power_kw) for a in apps),
        locked=locked,
        locked_w=tuple(locked_w) if locked else (),
        locked_kw=tuple(locked_kw) if locked else (),
        locked_overload_slots=locked_overload,
    )
