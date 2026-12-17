"""MILP scheduler (SciPy ``milp`` / HiGHS). No OR-Tools: it is blocked on the dev machine.

Everything the solver touches is in integer watts, taken from ``Problem``:
safe baseline and appliance power rounded up, capacity rounded down, point baseline rounded up.

Variables (all binary except the peak ``M``):

- interruptible appliance i: ``x[i,t]`` = runs in slot t, for each *usable* slot in its window;
  ``z[i,s]`` = slot s is the FIRST slot it runs (needed for the start-time delay term).
- non-interruptible appliance i: ``y[i,s]`` = starts at s, for each start whose whole block of
  ``required_slots`` slots is usable. Running in t = Σ of y whose block covers t.
- ``M`` (continuous, W): peak of point baseline + flexible load.

A slot is *usable* for appliance i when it is not blocked (baseline overload, or locked-load
overload when replanning) and the safe headroom there is at least the appliance's own power.
Locked load (replanning) is fixed input: it is part of ``Problem.available_w`` and of the peak rows. Other slots get no variable at all, so nothing can
be placed in an overloaded slot. Removing slots where the appliance alone cannot fit does not
remove any feasible schedule; it only shrinks the model and gives a clear INFEASIBLE reason.

Constraints:

- duration: Σ_t x[i,t] = required_slots;  Σ_s y[i,s] = 1
- first slot (interruptible): Σ_s z[i,s] = 1;  z[i,s] ≤ x[i,s];  x[i,t] + Σ_{s>t} z[i,s] ≤ 1
- capacity (SAFE baseline + locked), every non-blocked slot: Σ power_w · running ≤ available_w[t]
- peak (POINT baseline + locked), every slot: Σ power_w · running − M ≤ −(point_w[t] + locked_w[t])

Objective: minimise α·M + β·Σ tariff_t·flexible_energy_t + γ·Σ priority_weight_i·|start_i − requested_i|.
α = 1 per W. β and γ are normalised so that the two secondary terms together are worth less than
0.5 W in every feasible schedule. The optimal M is a whole number of watts (all data are integer W),
so any 1 W of peak outweighs every secondary saving: peak strictly dominates.
"""

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from optimisation.models import PRIORITY_WEIGHT, Appliance, ScheduleOutcome, ScheduleStatus
from optimisation.problem import Problem, kw_to_w_ceil

ALPHA_PER_W = 1.0
SECONDARY_BUDGET_W = 0.25  # each of the tariff and delay terms is worth at most this much
# HiGHS' default relative gap (1e-4) on an objective of ~60 000 W would let the peak be several
# watts off optimum; the problems are small, so close the gap fully (the time limit still applies).
MIP_REL_GAP = 0.0
ROUND_THRESHOLD = 0.5

VarKind = Literal["x", "z", "y", "M"]


@dataclass(frozen=True, slots=True)
class Column:
    """One solver variable. ``covers`` = slots in which the appliance runs if the variable is 1."""

    kind: VarKind
    app: int  # appliance index, -1 for M
    slot: int  # x/z: slot; y: start slot; M: -1
    covers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class MilpResult:
    """MILP outcome plus solver diagnostics. ``outcome.status`` is still only a claim:
    the scheduler validates the assignment before publishing it."""

    outcome: ScheduleOutcome
    objective: float | None = None
    solver_status: int | None = None
    solve_time_ms: float = 0.0
    num_variables: int = 0


# --------------------------------------------------------------------------- model building


def usable_slots(app: Appliance, power_w: int, problem: Problem) -> tuple[int, ...]:
    """Window slots that are not blocked and have safe headroom ≥ the appliance's power."""
    blocked = set(problem.blocked_slots)
    return tuple(
        t for t in range(app.earliest_slot, app.latest_slot + 1)
        if t not in blocked and problem.available_w[t] >= power_w
    )


def feasible_starts(app: Appliance, usable: Sequence[int]) -> tuple[int, ...]:
    """Starts whose contiguous block of ``required_slots`` lies entirely in ``usable``."""
    ok = set(usable)
    last_start = app.latest_slot - app.required_slots + 1
    return tuple(
        s for s in range(app.earliest_slot, last_start + 1)
        if all(t in ok for t in range(s, s + app.required_slots))
    )


def _unplaceable_reason(app: Appliance, power_w: int, usable: Sequence[int], problem: Problem) -> str:
    window = range(app.earliest_slot, app.latest_slot + 1)
    overloaded = [t for t in window if t in problem.overloaded_slots]
    shape = "contiguous " if not app.interruptible else ""
    reason = (
        f"no schedule exists for {app.appliance_id!r}: it needs {app.required_slots} {shape}slot(s) "
        f"of {app.power_kw} kW in window [{app.earliest_slot}, {app.latest_slot}], but only "
        f"slots {list(usable)} have {power_w / 1000} kW of safe headroom under capacity "
        f"{problem.capacity_kw} kW"
    )
    if overloaded:
        reason += f"; baseline-overloaded slots in window: {overloaded}"
    locked_over = [t for t in window if t in problem.locked_overload_slots]
    if locked_over:
        reason += f"; locked-load-overloaded slots in window: {locked_over}"
    return reason


def build_columns(problem: Problem) -> tuple[list[Column], str | None]:
    """All variables, or ``([], reason)`` if some appliance has no usable placement at all."""
    cols: list[Column] = []
    for i, (app, power_w) in enumerate(zip(problem.appliances, problem.power_w)):
        usable = usable_slots(app, power_w, problem)
        if app.interruptible:
            if len(usable) < app.required_slots:
                return [], _unplaceable_reason(app, power_w, usable, problem)
            cols += [Column("x", i, t, (t,)) for t in usable]
            cols += [Column("z", i, t, ()) for t in usable]
        else:
            starts = feasible_starts(app, usable)
            if not starts:
                return [], _unplaceable_reason(app, power_w, usable, problem)
            cols += [
                Column("y", i, s, tuple(range(s, s + app.required_slots))) for s in starts
            ]
    cols.append(Column("M", -1, -1, ()))
    return cols, None


def point_baseline_w(problem: Problem) -> tuple[int, ...]:
    """Point baseline (rounded up) + locked load per slot, W: what flexible load adds to for the peak."""
    point = tuple(kw_to_w_ceil(b) for b in problem.baseline_kw)
    if not problem.locked_w:
        return point
    return tuple(p + lk for p, lk in zip(point, problem.locked_w))


def objective_vector(
    problem: Problem, cols: Sequence[Column], tariff: Sequence[float] | None
) -> np.ndarray:
    """α·M + β·tariff cost + γ·priority-weighted start displacement (see module docstring)."""
    apps, power_w = problem.appliances, problem.power_w
    c = np.zeros(len(cols))

    # Upper bounds of the secondary terms over ANY schedule, used to normalise β and γ.
    max_price = max(tariff) if tariff else 0.0
    cost_bound = sum(p * a.required_slots * max_price for a, p in zip(apps, power_w))
    delay_bound = sum(
        PRIORITY_WEIGHT[a.priority]
        * max(a.requested_slot - a.earliest_slot, a.latest_slot - a.requested_slot)
        for a in apps
    )
    beta = SECONDARY_BUDGET_W / cost_bound if cost_bound > 0 else 0.0
    gamma = SECONDARY_BUDGET_W / delay_bound if delay_bound > 0 else 0.0

    for j, col in enumerate(cols):
        if col.kind == "M":
            c[j] = ALPHA_PER_W
            continue
        app = apps[col.app]
        if tariff is not None and col.covers:
            c[j] += beta * power_w[col.app] * sum(tariff[t] for t in col.covers)
        if col.kind in ("z", "y"):  # start-time variables carry the delay term
            c[j] += gamma * PRIORITY_WEIGHT[app.priority] * abs(col.slot - app.requested_slot)
    return c


def constraint_matrix(
    problem: Problem, cols: Sequence[Column]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows A with bounds lb ≤ A·v ≤ ub."""
    n, T = len(cols), problem.num_slots
    m_idx = n - 1
    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    def add(row: np.ndarray, lb: float, ub: float) -> None:
        rows.append(row)
        lbs.append(lb)
        ubs.append(ub)

    # Per-slot flexible load in W (shared by capacity and peak rows).
    load = np.zeros((T, n))
    for j, col in enumerate(cols):
        for t in col.covers:
            load[t, j] += problem.power_w[col.app]

    blocked = set(problem.blocked_slots)  # no variable covers these slots
    point_w = point_baseline_w(problem)
    for t in range(T):
        if t not in blocked:
            add(load[t].copy(), -np.inf, problem.available_w[t])  # SAFE baseline + locked capacity
        peak = load[t].copy()
        peak[m_idx] = -1.0
        add(peak, -np.inf, -point_w[t])  # POINT baseline peak

    by_app: dict[tuple[int, VarKind], list[int]] = {}
    for j, col in enumerate(cols):
        by_app.setdefault((col.app, col.kind), []).append(j)

    for i, app in enumerate(problem.appliances):
        if app.interruptible:
            xs, zs = by_app[(i, "x")], by_app[(i, "z")]
            row = np.zeros(n)
            row[xs] = 1.0
            add(row, app.required_slots, app.required_slots)
            row = np.zeros(n)
            row[zs] = 1.0
            add(row, 1, 1)
            x_at = {cols[j].slot: j for j in xs}
            for jz in zs:  # the first slot must be a running slot
                row = np.zeros(n)
                row[jz], row[x_at[cols[jz].slot]] = 1.0, -1.0
                add(row, -np.inf, 0)
            for jx in xs:  # nothing runs before the first slot
                row = np.zeros(n)
                row[jx] = 1.0
                for jz in zs:
                    if cols[jz].slot > cols[jx].slot:
                        row[jz] = 1.0
                add(row, -np.inf, 1)
        else:
            row = np.zeros(n)
            row[by_app[(i, "y")]] = 1.0
            add(row, 1, 1)

    return np.vstack(rows), np.array(lbs), np.array(ubs)


# --------------------------------------------------------------------------- solve


def _status_from_scipy(res: object) -> tuple[ScheduleStatus, str]:
    """scipy milp status → contract status. 0 optimal, 1 limit reached, 2 infeasible."""
    status = getattr(res, "status", None)
    has_x = getattr(res, "x", None) is not None
    msg = str(getattr(res, "message", ""))
    if status == 0 and has_x:
        return "OPTIMAL", "MILP solved to optimality"
    if status == 1 and has_x:
        return "FEASIBLE", f"MILP stopped at its limit with a feasible solution ({msg})"
    if status == 2:
        return "INFEASIBLE", (
            "MILP proved that no schedule keeps safe baseline + flexible load within capacity "
            "for all appliances together"
        )
    if status == 1:
        return "ERROR", f"MILP reached its time limit without a feasible solution ({msg})"
    return "ERROR", f"MILP solver failed (status {status}): {msg}"


def extract_assignment(
    problem: Problem, cols: Sequence[Column], values: np.ndarray
) -> dict[str, tuple[int, ...]]:
    """Round binaries (value > 0.5) and collect each appliance's running slots."""
    slots: dict[int, set[int]] = {i: set() for i in range(len(problem.appliances))}
    for col, v in zip(cols, values):
        if col.kind in ("x", "y") and v > ROUND_THRESHOLD:
            slots[col.app].update(col.covers)
    return {
        app.appliance_id: tuple(sorted(slots[i])) for i, app in enumerate(problem.appliances)
    }


def _check_time_limit(time_limit_s: float) -> None:
    if not (isinstance(time_limit_s, (int, float)) and math.isfinite(time_limit_s) and time_limit_s > 0):
        raise ValueError(f"time_limit_s must be a positive finite number, got {time_limit_s!r}")


def solve_milp(
    problem: Problem, tariff: Sequence[float] | None = None, time_limit_s: float = 5.0
) -> MilpResult:
    """Solve the scheduling MILP. Never raises for solver failures: they become status ERROR."""
    _check_time_limit(time_limit_s)
    if tariff is not None and len(tariff) != problem.num_slots:
        raise ValueError(f"tariff must have {problem.num_slots} values, got {len(tariff)}")

    cols, reason = build_columns(problem)
    if reason is not None:
        return MilpResult(ScheduleOutcome("INFEASIBLE", "milp", {}, reason))

    c = objective_vector(problem, cols, tariff)
    A, lb, ub = constraint_matrix(problem, cols)
    n = len(cols)
    integrality = np.ones(n)
    integrality[-1] = 0  # M is continuous
    upper = np.ones(n)
    upper[-1] = np.inf

    start = time.perf_counter()
    try:
        res = milp(
            c,
            integrality=integrality,
            bounds=Bounds(np.zeros(n), upper),
            constraints=LinearConstraint(A, lb, ub),
            options={"time_limit": float(time_limit_s), "disp": False, "mip_rel_gap": MIP_REL_GAP},
        )
    except Exception as exc:  # noqa: BLE001 — any solver crash becomes ERROR, then greedy
        elapsed = (time.perf_counter() - start) * 1000
        return MilpResult(
            ScheduleOutcome("ERROR", "milp", {}, f"MILP solver raised {type(exc).__name__}: {exc}"),
            solve_time_ms=elapsed, num_variables=n,
        )
    elapsed = (time.perf_counter() - start) * 1000

    status, message = _status_from_scipy(res)
    if status not in ("OPTIMAL", "FEASIBLE"):
        return MilpResult(
            ScheduleOutcome(status, "milp", {}, message),
            solver_status=getattr(res, "status", None), solve_time_ms=elapsed, num_variables=n,
        )

    fun = getattr(res, "fun", None)
    objective = float(fun) if fun is not None and math.isfinite(fun) else None
    return MilpResult(
        ScheduleOutcome(status, "milp", extract_assignment(problem, cols, np.asarray(res.x)), message),
        objective=objective, solver_status=res.status, solve_time_ms=elapsed, num_variables=n,
    )
