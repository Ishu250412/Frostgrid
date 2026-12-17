"""Problem construction: input validation, unit conversion and per-slot capacity.

The solver works in integer watts. Conversions are conservative:
safe baseline and appliance power are rounded UP, capacity is rounded DOWN.
Decimal arithmetic on the float's shortest repr avoids float noise
(e.g. ``25.1 * 1000 == 25100.000000000004`` would otherwise ceil to 25101 W).

Baseline overload (safe baseline > capacity) is valid data: it is reported in
``Problem.overloaded_slots``, never clipped and never raised as an error.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Literal

from pydantic import ValidationError

from optimisation.models import Appliance, ForecastResponse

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


def available_capacity_w(capacity_w: int, safe_baselines_w: Sequence[int]) -> tuple[int, ...]:
    """Headroom for flexible load per slot. Negative means baseline overload (not clipped)."""
    return tuple(capacity_w - s for s in safe_baselines_w)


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

    @property
    def num_slots(self) -> int:
        return len(self.timestamps)

    @property
    def available_kw(self) -> tuple[float, ...]:
        return tuple(w_to_kw(a) for a in self.available_w)

    @property
    def safe_baseline_kw(self) -> tuple[float, ...]:
        return tuple(w_to_kw(s) for s in self.safe_baseline_w)


def build_problem(
    forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | Appliance],
) -> Problem:
    """Validate inputs and build the per-slot capacity picture.

    Raises InputValidationError for malformed input. A baseline overload is NOT an error.
    """
    fc = parse_forecast(forecast)
    slots = fc.forecast
    apps = parse_appliances(appliances, num_slots=len(slots))

    capacity_kw = slots[0].capacity_kw  # constant across horizon (validated)
    capacity_w = kw_to_w_floor(capacity_kw)
    safe_w = tuple(safe_baseline_w(s.baseline_kw, s.uncertainty_kw) for s in slots)
    avail_w = available_capacity_w(capacity_w, safe_w)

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
        overloaded_slots=overloaded_slots(avail_w),
        appliances=apps,
        power_w=tuple(kw_to_w_ceil(a.power_kw) for a in apps),
    )
