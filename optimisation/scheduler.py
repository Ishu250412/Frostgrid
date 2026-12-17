"""Public optimiser entry point: ``optimise(forecast, appliances, ...) -> dict``.

Takes and returns plain JSON-compatible dicts so it can be called directly from Lambda.

Flow: build + validate the problem → run the strategy → independent validator → metrics →
contract-shaped schedule (``ScheduleResponse``).

Fallback chain for ``strategy="milp"``:

- MILP OPTIMAL/FEASIBLE and valid → published as is.
- MILP INFEASIBLE is a proof that no schedule exists: returned as INFEASIBLE, not retried.
- MILP ERROR (solver failure, time limit without a solution) or a MILP schedule that fails the
  validator → greedy. A valid greedy schedule is published as FEASIBLE / strategy "greedy".
- Greedy cannot place everything either → ERROR (greedy is a heuristic, so after a MILP failure
  its "could not place" is not a proof of infeasibility).

``strategy="uncontrolled"`` (every appliance at its requested slot) is the "before" picture.
If it breaks capacity it is INFEASIBLE with no allocations, but its metrics (peak, cost, delay 0,
capacity_violations) are still reported, because they are real numbers for that run. Failed
MILP/greedy runs have no schedule, so their metrics stay null.

A schedule is only ever returned as OPTIMAL/FEASIBLE after ``validate_schedule`` returns no
violations. Invalid input raises ``InputValidationError`` (structured, not retryable).

``schedule_problem`` is the same pipeline for an already-built ``Problem``; replanning
(``optimisation.replan``) uses it with locked load. Locked rows are fixed: they are validated as
locked, included in the allocations of a published schedule, and never moved.
"""

import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from optimisation.greedy import greedy_schedule
from optimisation.metrics import check_tariff, schedule_metrics
from optimisation.milp import solve_milp
from optimisation.models import (
    Appliance,
    Assignment,
    ForecastResponse,
    ScheduleOutcome,
    ScheduleResponse,
    ScheduleStatus,
    Strategy,
    to_allocations,
)
from optimisation.problem import InputValidationError, Problem, build_problem
from optimisation.uncontrolled import uncontrolled_assignment
from optimisation.validator import Violation, validate_schedule

STRATEGIES: tuple[Strategy, ...] = ("milp", "greedy", "uncontrolled")
MAX_VIOLATIONS_IN_MESSAGE = 3
SOLVE_TIME_DECIMALS = 3
OBJECTIVE_DECIMALS = 6


@dataclass(frozen=True, slots=True)
class _Final:
    status: ScheduleStatus
    strategy: Strategy
    assignment: Assignment | None  # None unless status is OPTIMAL/FEASIBLE
    notes: tuple[str, ...]
    objective: float | None = None
    # Only for an INFEASIBLE uncontrolled run: the "before" placement, used for metrics but
    # never published as allocations.
    reference_assignment: Assignment | None = None


# --------------------------------------------------------------------------- helpers


def _check_inputs(strategy: str, time_limit_s: float, tariff: Sequence[float] | None, num_slots: int) -> None:
    if strategy not in STRATEGIES:
        raise InputValidationError(f"strategy must be one of {list(STRATEGIES)}, got {strategy!r}")
    if isinstance(time_limit_s, bool) or not isinstance(time_limit_s, (int, float)) \
            or not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise InputValidationError(f"time_limit_s must be a positive finite number, got {time_limit_s!r}")
    if tariff is not None:
        try:
            check_tariff(tariff, num_slots)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"tariff: {exc}") from exc


def _locked_rows(problem: Problem) -> list[dict[str, Any]]:
    return [row.model_dump(mode="json") for row in problem.locked]


def published_allocations(problem: Problem, assignment: Assignment) -> list[dict[str, Any]]:
    """Flexible allocations plus locked rows, ordered by slot then appliance_id."""
    rows = to_allocations(problem.appliances, assignment) + _locked_rows(problem)
    return sorted(rows, key=lambda r: (r["assigned_slot"], r["appliance_id"]))


def _violations(
    forecast: Mapping[str, Any] | ForecastResponse, problem: Problem, assignment: Assignment
) -> list[Violation]:
    return validate_schedule(
        forecast, problem.appliances, published_allocations(problem, assignment),
        locked_allocations=_locked_rows(problem),
    )


def _describe(violations: Sequence[Violation]) -> str:
    shown = "; ".join(v.message for v in violations[:MAX_VIOLATIONS_IN_MESSAGE])
    more = len(violations) - MAX_VIOLATIONS_IN_MESSAGE
    return shown + (f"; and {more} more" if more > 0 else "")


def baseline_overload_message(problem: Problem) -> str:
    """Operator-facing explanation of a baseline overload (safe baseline alone > capacity)."""
    slots = list(problem.overloaded_slots)
    worst_kw = max(problem.safe_baseline_kw[t] for t in slots)
    return (
        f"BASELINE OVERLOAD - ADMINISTRATOR ACTION NEEDED: the baseline alone (forecast + "
        f"uncertainty margin, before any flexible load) exceeds the {problem.capacity_kw} kW "
        f"capacity in slots {slots} (up to {worst_kw} kW). The optimiser cannot fix this: no "
        f"flexible load is placed in these slots, and they are counted in capacity_violations. "
        f"Reduce essential load or raise available capacity for these slots"
    )


def locked_overload_message(problem: Problem) -> str:
    """Operator-facing explanation of a locked-load overload (safe baseline + locked > capacity)."""
    slots = list(problem.locked_overload_slots)
    locked_ids = sorted({r.appliance_id for r in problem.locked if r.assigned_slot in slots})
    return (
        f"LOCKED LOAD OVERLOAD - ADMINISTRATOR ACTION NEEDED: in slots {slots} the safe baseline "
        f"plus locked (running or pinned) load {locked_ids} exceeds the {problem.capacity_kw} kW "
        f"capacity. Locked load is kept as is; no flexible load is placed in these slots and they "
        f"are counted in capacity_violations"
    )


# --------------------------------------------------------------------------- strategies


def _run_greedy(
    forecast: Mapping[str, Any] | ForecastResponse, problem: Problem,
    notes: list[str], after_milp_failure: bool,
) -> _Final:
    outcome = greedy_schedule(problem)
    if outcome.status in ("OPTIMAL", "FEASIBLE"):
        bad = _violations(forecast, problem, outcome.assignment)
        if not bad:
            notes.append("greedy schedule passed validation")
            return _Final("FEASIBLE", "greedy", outcome.assignment, tuple(notes))
        notes.append(f"greedy schedule failed validation: {_describe(bad)}")
        return _Final("ERROR", "greedy", None, tuple(notes))
    notes.append(outcome.message or "greedy could not place every appliance")
    # After a MILP failure, greedy's failure is not a proof that no schedule exists.
    status: ScheduleStatus = "ERROR" if after_milp_failure else "INFEASIBLE"
    return _Final(status, "greedy", None, tuple(notes))


def _run_milp(
    forecast: Mapping[str, Any] | ForecastResponse, problem: Problem,
    tariff: Sequence[float] | None, time_limit_s: float,
) -> _Final:
    notes: list[str] = []
    try:
        result = solve_milp(problem, tariff, time_limit_s)
        outcome = result.outcome
    except Exception as exc:  # noqa: BLE001 — model-building bug: still fall back to greedy
        result, outcome = None, ScheduleOutcome(
            "ERROR", "milp", {}, f"MILP failed: {type(exc).__name__}: {exc}"
        )

    if outcome.status == "INFEASIBLE":
        notes.append(outcome.message or "MILP proved the problem infeasible")
        return _Final("INFEASIBLE", "milp", None, tuple(notes))

    if outcome.status in ("OPTIMAL", "FEASIBLE"):
        bad = _violations(forecast, problem, outcome.assignment)
        if not bad:
            notes.append(f"{outcome.message}; schedule passed validation")
            objective = None if result is None or result.objective is None \
                else round(result.objective, OBJECTIVE_DECIMALS)
            return _Final(outcome.status, "milp", outcome.assignment, tuple(notes), objective)
        notes.append(f"MILP schedule failed validation ({_describe(bad)}); falling back to greedy")
    else:
        notes.append(f"{outcome.message}; falling back to greedy")

    return _run_greedy(forecast, problem, notes, after_milp_failure=True)


def _run_uncontrolled(forecast: Mapping[str, Any] | ForecastResponse, problem: Problem) -> _Final:
    assignment = uncontrolled_assignment(problem)
    bad = _violations(forecast, problem, assignment)
    if not bad:
        notes = ("uncontrolled schedule (every appliance at its requested slot) passed validation",)
        return _Final("FEASIBLE", "uncontrolled", assignment, notes)
    notes = (
        f"uncontrolled schedule is not valid: {_describe(bad)}. Metrics describe this "
        "uncontrolled run (the 'before' picture); it is not published as a schedule",
    )
    return _Final("INFEASIBLE", "uncontrolled", None, notes, reference_assignment=assignment)


# --------------------------------------------------------------------------- public API


def optimise(
    forecast: Mapping[str, Any] | ForecastResponse,
    appliances: Iterable[Mapping[str, Any] | Appliance],
    tariff: Sequence[float] | None = None,
    strategy: str = "milp",
    time_limit_s: float = 5.0,
    *,
    schedule_version: int = 1,
) -> dict[str, Any]:
    """Schedule flexible appliances under the forecast's safe capacity.

    ``tariff`` is a price per kWh per slot (e.g. ``optimisation.scenarios.tariff.tariff_for_slots``); when
    None, the tariff term is left out of the objective. Returns a JSON-compatible dict shaped like
    ``ScheduleResponse``. Raises ``InputValidationError`` for invalid input.
    """
    problem = build_problem(forecast, list(appliances))
    return schedule_problem(
        forecast, problem, tariff, strategy, time_limit_s, schedule_version=schedule_version
    )


def schedule_problem(
    forecast: Mapping[str, Any] | ForecastResponse,
    problem: Problem,
    tariff: Sequence[float] | None = None,
    strategy: str = "milp",
    time_limit_s: float = 5.0,
    *,
    schedule_version: int = 1,
    notes: Sequence[str] = (),
    extra_diagnostics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run ``strategy`` on a built ``problem`` (which may hold locked load), validate, publish.

    ``notes`` are prepended to the diagnostics message; ``extra_diagnostics`` are merged into
    diagnostics (replanning fields).
    """
    _check_inputs(strategy, time_limit_s, tariff, problem.num_slots)

    start = time.perf_counter()
    if strategy == "milp":
        final = _run_milp(forecast, problem, tariff, time_limit_s)
    elif strategy == "greedy":
        final = _run_greedy(forecast, problem, [], after_milp_failure=False)
    else:
        final = _run_uncontrolled(forecast, problem)
    solve_time_ms = round((time.perf_counter() - start) * 1000, SOLVE_TIME_DECIMALS)

    if final.assignment is not None and final.status not in ("OPTIMAL", "FEASIBLE"):
        raise AssertionError("internal error: a failed schedule must not carry an assignment")

    all_notes = list(notes) + list(final.notes)
    if problem.locked_overload_slots:
        all_notes.insert(0, locked_overload_message(problem))
    if problem.overloaded_slots:
        all_notes.insert(0, baseline_overload_message(problem))

    measured = final.assignment if final.assignment is not None else final.reference_assignment
    metrics = schedule_metrics(problem, measured, tariff)
    response = ScheduleResponse(
        facility_id=problem.facility_id,
        forecast_id=problem.forecast_id,
        schedule_version=schedule_version,
        status=final.status,
        strategy=final.strategy,
        original_peak_kw=metrics["original_peak_kw"],
        optimised_peak_kw=metrics["optimised_peak_kw"],
        peak_reduction_percent=metrics["peak_reduction_percent"],
        capacity_violations=metrics["capacity_violations"],
        allocations=[] if final.assignment is None
        else published_allocations(problem, final.assignment),
        diagnostics={
            "overloaded_slots": list(problem.overloaded_slots),
            "baseline_overload_slots": list(problem.overloaded_slots),
            "locked_overload_slots": list(problem.locked_overload_slots),
            "solve_time_ms": solve_time_ms,
            "objective": final.objective,
            "energy_cost_inr": metrics["energy_cost_inr"],
            "total_delay_slots": metrics["total_delay_slots"],
            "priority_weighted_delay_slots": metrics["priority_weighted_delay_slots"],
            "message": "; ".join(all_notes),
            **(extra_diagnostics or {}),
        },
    )
    return response.model_dump(mode="json")
