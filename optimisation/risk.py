"""Capacity-risk checks for orchestration (Step Functions Choice states).

- ``assess_capacity_risk(forecast, appliances)``: would the UNCONTROLLED run (every appliance at
  its requested slot) break capacity? Uses the conservative safe baseline (forecast +
  uncertainty) in integer watts, like the optimiser and validator.
- ``needs_replan(telemetry_records, forecast, threshold_kw=0.0)``: did a completed interval
  (telemetry, contract section 7) come in above the forecast's safe baseline (+ threshold) or
  above capacity? Then a new forecast + replan is due.

Both return plain JSON-compatible dicts and raise ``InputValidationError`` for invalid input.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from optimisation.metrics import flexible_load_w
from optimisation.models import SUPPORTED_SCHEMA_VERSIONS, Appliance, ForecastResponse
from optimisation.problem import InputValidationError, build_problem, parse_forecast, w_to_kw
from optimisation.uncontrolled import uncontrolled_assignment

# Contract section 7: total must equal baseline + flexible "within numerical tolerance".
TELEMETRY_TOTAL_TOLERANCE_KW = 1e-3
TELEMETRY_VALUE_FIELDS: tuple[str, ...] = ("actual_baseline_kw", "actual_flexible_kw", "actual_total_kw")


# --------------------------------------------------------------------------- capacity risk


def assess_capacity_risk(
    forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | Appliance],
) -> dict[str, Any]:
    """Risk of the uncontrolled run.

    - ``risk_slots``: slots where safe baseline + uncontrolled flexible load > capacity
      (includes baseline-overload slots).
    - ``baseline_overload_slots``: slots where the safe baseline alone > capacity.
    - ``at_risk``: ``risk_slots`` is not empty.
    - ``max_safe_load_kw``: max over slots of safe baseline + uncontrolled flexible load, kW.
    """
    problem = build_problem(forecast, list(appliances))
    flex_w = flexible_load_w(problem, uncontrolled_assignment(problem))
    safe_load_w = [s + f for s, f in zip(problem.safe_baseline_w, flex_w)]
    risk_slots = [t for t, load in enumerate(safe_load_w) if load > problem.capacity_w]
    return {
        "at_risk": bool(risk_slots),
        "risk_slots": risk_slots,
        "baseline_overload_slots": list(problem.overloaded_slots),
        "max_safe_load_kw": w_to_kw(max(safe_load_w)),
    }


# --------------------------------------------------------------------------- telemetry


def _dec(value: float) -> Decimal:
    """Exact decimal of a float's shortest repr (no float noise in comparisons)."""
    return Decimal(repr(float(value)))


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _parse_record(i: int, raw: Any, facility_id: str) -> tuple[datetime, dict[str, float]]:
    where = f"telemetry_records[{i}]"
    if not isinstance(raw, Mapping):
        raise InputValidationError(f"{where} must be an object")
    version = raw.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise InputValidationError(f"{where}.schema_version: unsupported {version!r}",
                                   "UNSUPPORTED_SCHEMA")
    if raw.get("facility_id") != facility_id:
        raise InputValidationError(
            f"{where}.facility_id {raw.get('facility_id')!r} does not match forecast {facility_id!r}"
        )
    try:
        ts = datetime.fromisoformat(raw["timestamp"]) if isinstance(raw.get("timestamp"), str) \
            else None
    except ValueError:
        ts = None
    if ts is None or ts.utcoffset() is None:
        raise InputValidationError(f"{where}.timestamp must be an offset-aware ISO 8601 timestamp")
    values: dict[str, float] = {}
    for key in TELEMETRY_VALUE_FIELDS:
        v = raw.get(key)
        if not _is_number(v) or v < 0:
            raise InputValidationError(f"{where}.{key} must be a finite non-negative number, got {v!r}")
        values[key] = float(v)
    gap = abs(values["actual_baseline_kw"] + values["actual_flexible_kw"] - values["actual_total_kw"])
    if gap > TELEMETRY_TOTAL_TOLERANCE_KW:
        raise InputValidationError(
            f"{where}: actual_total_kw {values['actual_total_kw']} != actual_baseline_kw + "
            f"actual_flexible_kw ({values['actual_baseline_kw']} + {values['actual_flexible_kw']})"
        )
    return ts, values


def needs_replan(
    telemetry_records: Sequence[Mapping[str, Any]],
    forecast: Mapping[str, Any] | ForecastResponse,
    threshold_kw: float = 0.0,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Should the facility replan, given completed telemetry intervals?

    A completed interval triggers a replan when ``actual_baseline_kw > baseline_kw +
    uncertainty_kw + threshold_kw`` (the forecast's safe baseline was too low) or
    ``actual_total_kw > capacity_kw``. Each record's ``timestamp`` is the START of a completed
    interval (contract section 7); records outside the forecast horizon are ignored, and with
    ``now`` given, intervals not yet ended at ``now`` are ignored too. Comparisons are exact
    (decimal), so a value equal to the limit does not trigger.

    Returns ``{"replan", "reason", "slots", "violations"}``; ``reason`` is None when no replan
    is needed; ``violations`` lists each trigger (slot, timestamp, kind, actual_kw, limit_kw).
    """
    fc = parse_forecast(forecast)
    if not _is_number(threshold_kw) or threshold_kw < 0:
        raise InputValidationError(f"threshold_kw must be a finite non-negative number, got {threshold_kw!r}")
    if now is not None and (not isinstance(now, datetime) or now.utcoffset() is None):
        raise InputValidationError("now must be an offset-aware datetime")
    if isinstance(telemetry_records, (str, bytes, Mapping)) or not isinstance(telemetry_records, Iterable):
        raise InputValidationError("telemetry_records must be a list of telemetry objects")

    step = timedelta(minutes=fc.slot_minutes)
    slot_of = {s.timestamp: t for t, s in enumerate(fc.forecast)}
    seen: set[datetime] = set()
    violations: list[dict[str, Any]] = []
    for i, raw in enumerate(telemetry_records):
        ts, values = _parse_record(i, raw, fc.facility_id)
        if ts in seen:
            raise InputValidationError(f"telemetry_records[{i}]: duplicate timestamp {ts.isoformat()}")
        seen.add(ts)
        t = slot_of.get(ts)
        if t is None or (now is not None and ts + step > now):
            continue  # outside this forecast's horizon (or misaligned), or not completed yet
        slot = fc.forecast[t]
        safe_limit = _dec(slot.baseline_kw) + _dec(slot.uncertainty_kw) + _dec(threshold_kw)
        if _dec(values["actual_baseline_kw"]) > safe_limit:
            violations.append({
                "slot": t, "timestamp": ts.isoformat(), "kind": "baseline_above_forecast",
                "actual_kw": values["actual_baseline_kw"], "limit_kw": float(safe_limit),
            })
        if _dec(values["actual_total_kw"]) > _dec(slot.capacity_kw):
            violations.append({
                "slot": t, "timestamp": ts.isoformat(), "kind": "total_above_capacity",
                "actual_kw": values["actual_total_kw"], "limit_kw": slot.capacity_kw,
            })

    violations.sort(key=lambda v: (v["slot"], v["kind"]))
    slots = sorted({v["slot"] for v in violations})
    reason = None
    if violations:
        reason = "; ".join(
            f"slot {v['slot']} ({v['timestamp']}): "
            + ("actual baseline" if v["kind"] == "baseline_above_forecast" else "actual total")
            + f" {v['actual_kw']} kW > "
            + ("forecast baseline + uncertainty + threshold" if v["kind"] == "baseline_above_forecast"
               else "capacity")
            + f" {v['limit_kw']} kW"
            for v in violations
        )
    return {"replan": bool(violations), "reason": reason, "slots": slots, "violations": violations}
