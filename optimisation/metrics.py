"""Schedule metrics (contract section 6). Nothing here is estimated or invented.

- Peaks use the POINT baseline + flexible load, before (uncontrolled) vs after, same horizon.
- ``capacity_violations`` counts slots where SAFE baseline + flexible load > capacity
  (integer watts). A baseline overload exceeds capacity whatever the schedule does, so those
  slots count too; they are also listed separately as ``overloaded_slots``.
- When replanning, LOCKED load (``Problem.locked``) is fixed and present in both "before" and
  "after": it is added to the baseline for peaks and capacity violations. Cost and delay cover
  the re-optimised (flexible) appliances only.
- ``peak_reduction_percent`` is None (null) if the original peak is 0.
- Energy cost covers FLEXIBLE energy only (the part the optimiser moves):
  Σ tariff_t · flexible_kw_t · slot_hours, in INR (simulated tariff). None when no tariff is given.
- Delay per appliance = |first operating slot − requested_slot| (the MILP's delay term).
  ``total_delay_slots`` sums it; ``priority_weighted_delay_slots`` weights it high 3, medium 2, low 1.
"""

import math
from collections.abc import Sequence

from optimisation.models import PRIORITY_WEIGHT, Assignment
from optimisation.problem import Problem
from optimisation.uncontrolled import uncontrolled_assignment

KW_DECIMALS = 3
PERCENT_DECIMALS = 2
COST_DECIMALS = 2


def flexible_load_w(problem: Problem, assignment: Assignment) -> tuple[int, ...]:
    """Flexible load per slot in integer W (power rounded up, as in ``Problem``)."""
    power = {a.appliance_id: p for a, p in zip(problem.appliances, problem.power_w)}
    load = [0] * problem.num_slots
    for app_id, slots in assignment.items():
        for t in slots:
            load[t] += power[app_id]
    return tuple(load)


def flexible_load_kw(problem: Problem, assignment: Assignment) -> tuple[float, ...]:
    """Flexible load per slot in kW from the appliances' declared power."""
    power = {a.appliance_id: a.power_kw for a in problem.appliances}
    load = [0.0] * problem.num_slots
    for app_id, slots in assignment.items():
        for t in slots:
            load[t] += power[app_id]
    return tuple(load)


def peak_kw(problem: Problem, assignment: Assignment) -> float:
    """max_t (point baseline_t + locked_t + flexible_t), kW."""
    flex = flexible_load_kw(problem, assignment)
    return round(max(b + f for b, f in zip(problem.point_fixed_kw, flex)), KW_DECIMALS)


def original_peak_kw(problem: Problem) -> float:
    """Peak if every appliance ran uncontrolled at its requested slot."""
    return peak_kw(problem, uncontrolled_assignment(problem))


def peak_reduction_percent(original: float | None, optimised: float | None) -> float | None:
    if original is None or optimised is None or original == 0:
        return None
    return round((original - optimised) / original * 100, PERCENT_DECIMALS)


def capacity_violations(problem: Problem, assignment: Assignment) -> int:
    """Slots where safe baseline + locked + flexible load exceeds capacity (integer W)."""
    flex = flexible_load_w(problem, assignment)
    return sum(s + f > problem.capacity_w for s, f in zip(problem.fixed_w, flex))


def check_tariff(tariff: Sequence[float], num_slots: int) -> None:
    if len(tariff) != num_slots:
        raise ValueError(f"tariff must have {num_slots} values, got {len(tariff)}")
    bad = [t for t, p in enumerate(tariff) if not math.isfinite(p) or p < 0]
    if bad:
        raise ValueError(f"tariff must be finite and non-negative; bad slots: {bad}")


def energy_cost(
    problem: Problem, assignment: Assignment, tariff: Sequence[float] | None
) -> float | None:
    """Cost of the flexible energy under ``tariff`` (price per kWh per slot)."""
    if tariff is None:
        return None
    check_tariff(tariff, problem.num_slots)
    slot_hours = problem.slot_minutes / 60
    flex = flexible_load_kw(problem, assignment)
    return round(sum(p * f * slot_hours for p, f in zip(tariff, flex)), COST_DECIMALS)


def delays(problem: Problem, assignment: Assignment) -> dict[str, int]:
    """appliance_id → |first operating slot − requested_slot|."""
    by_id = {a.appliance_id: a for a in problem.appliances}
    return {
        app_id: abs(min(slots) - by_id[app_id].requested_slot)
        for app_id, slots in assignment.items() if slots
    }


def total_delay_slots(problem: Problem, assignment: Assignment) -> int:
    return sum(delays(problem, assignment).values())


def priority_weighted_delay_slots(problem: Problem, assignment: Assignment) -> int:
    priority = {a.appliance_id: a.priority for a in problem.appliances}
    return sum(PRIORITY_WEIGHT[priority[i]] * d for i, d in delays(problem, assignment).items())


def schedule_metrics(
    problem: Problem, assignment: Assignment | None, tariff: Sequence[float] | None = None
) -> dict[str, float | int | None]:
    """Before/after metrics. Pass ``assignment=None`` for a failed schedule: its metrics are null."""
    original = original_peak_kw(problem)
    uncontrolled = uncontrolled_assignment(problem)
    optimised = None if assignment is None else peak_kw(problem, assignment)
    return {
        "original_peak_kw": original,
        "optimised_peak_kw": optimised,
        "peak_reduction_percent": peak_reduction_percent(original, optimised),
        "capacity_violations": None if assignment is None else capacity_violations(problem, assignment),
        "original_capacity_violations": capacity_violations(problem, uncontrolled),
        "original_energy_cost_inr": energy_cost(problem, uncontrolled, tariff),
        "energy_cost_inr": None if assignment is None else energy_cost(problem, assignment, tariff),
        "total_delay_slots": None if assignment is None else total_delay_slots(problem, assignment),
        "priority_weighted_delay_slots":
            None if assignment is None else priority_weighted_delay_slots(problem, assignment),
    }
