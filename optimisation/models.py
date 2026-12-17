"""Pydantic v2 data models for the FrostGrid optimisation interface.

Follows docs/ML_INTERFACE_CONTRACT.md (schema version 1.0) plus one agreed addition:
``Appliance.requested_slot`` (defaults to ``earliest_slot``).

Units: power in kW, slots are zero-based hourly indices relative to forecast start.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StringConstraints,
    field_validator,
    model_validator,
)

SUPPORTED_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})
SCHEMA_VERSION = "1.0"

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeFiniteKw = Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
PositiveFiniteKw = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
SlotIndex = Annotated[StrictInt, Field(ge=0)]

Priority = Literal["low", "medium", "high"]
ForecastSource = Literal["ml", "seasonal_naive", "mock"]
ScheduleStatus = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "ERROR"]
Strategy = Literal["uncontrolled", "greedy", "milp"]

# Weight of one slot of delay in the MILP objective and the priority-weighted delay metric.
PRIORITY_WEIGHT: dict[str, int] = {"high": 3, "medium": 2, "low": 1}


def _check_schema_version(value: str) -> str:
    if value not in SUPPORTED_SCHEMA_VERSIONS:
        supported = ", ".join(sorted(SUPPORTED_SCHEMA_VERSIONS))
        raise ValueError(f"unsupported schema_version {value!r}; supported: {supported}")
    return value


# --------------------------------------------------------------------------- forecast


class ForecastSlot(BaseModel):
    """One hourly forecast record. ``timestamp`` marks the START of the slot."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    timestamp: AwareDatetime
    baseline_kw: NonNegativeFiniteKw
    uncertainty_kw: NonNegativeFiniteKw
    capacity_kw: PositiveFiniteKw


class ForecastResponse(BaseModel):
    """ML forecast response (contract section 4).

    Unknown extra fields are ignored so that additive changes by the ML workstream do not
    break the optimiser; every field the optimiser relies on is validated strictly.
    A baseline above capacity is valid data (it signals risk) and is NOT rejected here.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    schema_version: str
    facility_id: NonEmptyStr
    forecast_id: NonEmptyStr
    model_version: NonEmptyStr
    forecast_source: ForecastSource
    generated_at: AwareDatetime
    slot_minutes: Literal[60]
    horizon_hours: Literal[24]
    forecast: list[ForecastSlot]

    _check_version = field_validator("schema_version")(_check_schema_version)

    @property
    def expected_slots(self) -> int:
        return self.horizon_hours * 60 // self.slot_minutes

    @model_validator(mode="after")
    def _check_slots(self) -> "ForecastResponse":
        n = len(self.forecast)
        if n != self.expected_slots:
            raise ValueError(f"forecast must contain exactly {self.expected_slots} slots, got {n}")

        first = self.forecast[0].timestamp
        if (first.minute, first.second, first.microsecond) != (0, 0, 0):
            raise ValueError(f"forecast[0].timestamp {first.isoformat()} is not hour-aligned")

        step = timedelta(minutes=self.slot_minutes)
        for i in range(1, n):
            prev, cur = self.forecast[i - 1].timestamp, self.forecast[i].timestamp
            if cur - prev != step:
                raise ValueError(
                    f"forecast[{i}].timestamp {cur.isoformat()} is not exactly "
                    f"{self.slot_minutes} min after forecast[{i - 1}] ({prev.isoformat()}); "
                    "slots must be ordered, unique and contiguous"
                )

        capacities = {slot.capacity_kw for slot in self.forecast}
        if len(capacities) != 1:
            raise ValueError(
                f"capacity_kw must be constant across the horizon in v1, got {sorted(capacities)}"
            )
        return self


# --------------------------------------------------------------------------- appliance


class Appliance(BaseModel):
    """A FLEXIBLE appliance to schedule. Essential loads belong in the baseline.

    ``latest_slot`` is inclusive. ``requested_slot`` is when the user would start it if
    uncontrolled; it must leave room for ``required_slots`` contiguous slots in the window.
    The upper bound against the forecast horizon is checked in ``problem.build_problem``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    appliance_id: NonEmptyStr
    power_kw: PositiveFiniteKw
    required_slots: Annotated[StrictInt, Field(ge=1)]
    earliest_slot: SlotIndex
    latest_slot: SlotIndex
    requested_slot: SlotIndex | None = None
    priority: Priority
    essential: StrictBool = False
    interruptible: StrictBool

    @model_validator(mode="after")
    def _check_window(self) -> "Appliance":
        if self.essential:
            raise ValueError(
                f"appliance {self.appliance_id!r} is essential; essential loads are already in "
                "the baseline and must not be passed as flexible appliances"
            )
        if self.earliest_slot > self.latest_slot:
            raise ValueError(
                f"earliest_slot ({self.earliest_slot}) is after latest_slot ({self.latest_slot})"
            )
        window = self.latest_slot - self.earliest_slot + 1
        if self.required_slots > window:
            raise ValueError(
                f"required_slots ({self.required_slots}) exceeds window "
                f"[{self.earliest_slot}, {self.latest_slot}] of {window} slot(s)"
            )
        if self.requested_slot is None:
            # Frozen model: bypass __setattr__ to apply the agreed default.
            object.__setattr__(self, "requested_slot", self.earliest_slot)
        last_start = self.latest_slot - self.required_slots + 1
        if not self.earliest_slot <= self.requested_slot <= last_start:
            raise ValueError(
                f"requested_slot ({self.requested_slot}) must be in "
                f"[{self.earliest_slot}, {last_start}] so the requested run fits the window"
            )
        return self


# --------------------------------------------------------------------------- schedule


class Allocation(BaseModel):
    """One appliance operating in one slot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    appliance_id: NonEmptyStr
    assigned_slot: SlotIndex
    power_kw: PositiveFiniteKw


class ReplannedFrom(BaseModel):
    """The schedule a replan replaces (see ``optimisation.replan``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    forecast_id: NonEmptyStr
    schedule_version: Annotated[StrictInt, Field(ge=1)]
    shift_slots: Annotated[StrictInt, Field(ge=0)]  # whole slots from the old to the new start


class Diagnostics(BaseModel):
    """Schedule diagnostics. The replan-only fields stay ``None`` for a first schedule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    overloaded_slots: list[SlotIndex] = Field(default_factory=list)
    # Same slots as overloaded_slots: safe baseline alone > capacity (administrator action needed).
    baseline_overload_slots: list[SlotIndex] = Field(default_factory=list)
    # Replanning: slots where safe baseline + LOCKED load > capacity (locked load kept, no
    # flexible load placed there). Always empty when nothing is locked.
    locked_overload_slots: list[SlotIndex] = Field(default_factory=list)
    solve_time_ms: NonNegativeFiniteKw | None = None
    objective: Annotated[float, Field(allow_inf_nan=False)] | None = None
    energy_cost_inr: NonNegativeFiniteKw | None = None  # flexible energy only; null without tariff
    total_delay_slots: Annotated[StrictInt, Field(ge=0)] | None = None
    priority_weighted_delay_slots: Annotated[StrictInt, Field(ge=0)] | None = None
    message: str | None = None
    # ---- replanning only (None otherwise)
    replanned_from: ReplannedFrom | None = None
    executed_appliances: list[NonEmptyStr] | None = None  # finished before the new start: dropped
    locked_appliances: list[NonEmptyStr] | None = None  # fixed slots (running or pinned)
    rescheduled_appliances: list[NonEmptyStr] | None = None  # re-optimised in the new frame
    missed_appliances: list[NonEmptyStr] | None = None  # window passed before they could finish
    # The appliance list in THIS schedule's slot frame (rescheduled with remaining slots, locked
    # with their fixed slots as window). Pass it as ``appliances`` to a further replan.
    replan_appliances: list[Appliance] | None = None


class ScheduleResponse(BaseModel):
    """Schedule response (contract section 6). Unavailable metrics are ``None`` (null)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    facility_id: NonEmptyStr
    forecast_id: NonEmptyStr
    schedule_version: Annotated[StrictInt, Field(ge=1)]
    status: ScheduleStatus
    strategy: Strategy
    original_peak_kw: NonNegativeFiniteKw | None = None
    optimised_peak_kw: NonNegativeFiniteKw | None = None
    peak_reduction_percent: Annotated[float, Field(allow_inf_nan=False)] | None = None
    capacity_violations: Annotated[StrictInt, Field(ge=0)] | None = None
    allocations: list[Allocation] = Field(default_factory=list)
    diagnostics: Diagnostics = Field(default_factory=Diagnostics)

    _check_version = field_validator("schema_version")(_check_schema_version)

    @model_validator(mode="after")
    def _check_consistency(self) -> "ScheduleResponse":
        if self.status in ("INFEASIBLE", "ERROR") and self.allocations:
            raise ValueError(f"a {self.status} schedule must not carry allocations")
        if self.original_peak_kw == 0 and self.peak_reduction_percent is not None:
            raise ValueError("peak_reduction_percent must be null when original_peak_kw is 0")
        return self


# --------------------------------------------------------------------------- scheduler outcome

# appliance_id → sorted, distinct operating slots.
Assignment = Mapping[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class ScheduleOutcome:
    """What a scheduling strategy produced, before metrics and the response are assembled.

    ``assignment`` is empty unless ``status`` is OPTIMAL or FEASIBLE. A strategy's status is a
    claim; the scheduler must still run ``optimisation.validator`` before publishing.
    """

    status: ScheduleStatus
    strategy: Strategy
    assignment: Assignment
    message: str | None = None


def to_allocations(
    appliances: Sequence[Appliance], assignment: Assignment
) -> list[dict[str, Any]]:
    """One allocation per appliance per operating slot, ordered by slot then appliance_id."""
    power = {a.appliance_id: a.power_kw for a in appliances}
    rows = [
        {"appliance_id": app_id, "assigned_slot": t, "power_kw": power[app_id]}
        for app_id, slots in assignment.items()
        for t in slots
    ]
    return sorted(rows, key=lambda r: (r["assigned_slot"], r["appliance_id"]))
