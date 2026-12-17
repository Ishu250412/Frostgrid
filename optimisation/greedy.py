"""Greedy fallback scheduler.

Appliances are placed one at a time: highest priority first, then largest power, then
appliance_id (for determinism). Each goes into the feasible slots inside its window with the
lowest current safe load (safe baseline + flexible load already placed), contiguous when
``interruptible`` is false. A slot is feasible for an appliance when its safe load plus the
appliance's power stays within capacity; blocked slots (baseline overload, or locked-load overload
when replanning) are never feasible. Locked load is part of the starting safe load.

Everything is in integer watts, from ``Problem``. Greedy is a heuristic: INFEASIBLE from greedy
means "greedy could not place it", not a proof that no schedule exists.
"""

from collections.abc import Sequence

from optimisation.models import Appliance, Assignment, ScheduleOutcome
from optimisation.problem import Problem

PRIORITY_RANK: dict[str, int] = {"high": 3, "medium": 2, "low": 1}


def placement_order(problem: Problem) -> list[int]:
    """Appliance indices: priority desc, power desc, appliance_id asc."""
    return sorted(
        range(len(problem.appliances)),
        key=lambda i: (
            -PRIORITY_RANK[problem.appliances[i].priority],
            -problem.power_w[i],
            problem.appliances[i].appliance_id,
        ),
    )


def _fits(load_w: Sequence[int], t: int, power_w: int, problem: Problem) -> bool:
    return problem.available_w[t] >= 0 and load_w[t] + power_w <= problem.capacity_w


def _choose_interruptible(
    app: Appliance, power_w: int, load_w: Sequence[int], problem: Problem
) -> tuple[int, ...] | None:
    feasible = [
        t for t in range(app.earliest_slot, app.latest_slot + 1) if _fits(load_w, t, power_w, problem)
    ]
    if len(feasible) < app.required_slots:
        return None
    chosen = sorted(feasible, key=lambda t: (load_w[t], t))[: app.required_slots]
    return tuple(sorted(chosen))


def _choose_contiguous(
    app: Appliance, power_w: int, load_w: Sequence[int], problem: Problem
) -> tuple[int, ...] | None:
    blocks = []
    for start in range(app.earliest_slot, app.latest_slot - app.required_slots + 2):
        block = tuple(range(start, start + app.required_slots))
        if all(_fits(load_w, t, power_w, problem) for t in block):
            blocks.append(block)
    if not blocks:
        return None
    # Lowest worst-slot load first, then lowest total load, then earliest start.
    return min(blocks, key=lambda b: (max(load_w[t] for t in b), sum(load_w[t] for t in b), b[0]))


def _failure_reason(app: Appliance, problem: Problem) -> str:
    window = range(app.earliest_slot, app.latest_slot + 1)
    overloaded = [t for t in window if t in problem.overloaded_slots]
    shape = "contiguous " if not app.interruptible else ""
    reason = (
        f"greedy could not place {app.appliance_id!r}: needs {app.required_slots} {shape}slot(s) "
        f"of {app.power_kw} kW in window [{app.earliest_slot}, {app.latest_slot}] without "
        f"exceeding capacity {problem.capacity_kw} kW (safe baseline + flexible load)"
    )
    if overloaded:
        reason += f"; baseline-overloaded slots in window: {overloaded}"
    locked_over = [t for t in window if t in problem.locked_overload_slots]
    if locked_over:
        reason += f"; locked-load-overloaded slots in window: {locked_over}"
    return reason


def greedy_schedule(problem: Problem) -> ScheduleOutcome:
    """Place every appliance greedily. FEASIBLE with all slots, or INFEASIBLE with a reason."""
    load_w = list(problem.fixed_w)  # safe baseline + locked load
    assignment: dict[str, tuple[int, ...]] = {}

    for i in placement_order(problem):
        app, power_w = problem.appliances[i], problem.power_w[i]
        choose = _choose_interruptible if app.interruptible else _choose_contiguous
        slots = choose(app, power_w, load_w, problem)
        if slots is None:
            return ScheduleOutcome(
                status="INFEASIBLE", strategy="greedy", assignment={},
                message=_failure_reason(app, problem),
            )
        for t in slots:
            load_w[t] += power_w
        assignment[app.appliance_id] = slots

    ordered: Assignment = {a.appliance_id: assignment[a.appliance_id] for a in problem.appliances}
    return ScheduleOutcome(status="FEASIBLE", strategy="greedy", assignment=ordered)
