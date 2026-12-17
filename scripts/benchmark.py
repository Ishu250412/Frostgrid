"""Benchmark uncontrolled vs greedy vs MILP on every simulated scenario, via ``optimise()``.

Run from the repo root::

    python -m scripts.benchmark

Writes:

- ``docs/benchmark.md``: comparison table and notes (all numbers computed here, none typed in)
- ``frontend/src/mock/benchmark.json``: the same results for the dashboard
- ``frontend/src/mock/<scenario>.json``: forecast, appliances, tariff and the three schedules

All data is simulated (``"source": "simulation"``). Solve times are wall-clock times of this run
on this machine, so they change between runs; every other number is deterministic.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optimisation.models import to_allocations
from optimisation.problem import build_problem
from optimisation.scheduler import optimise
from optimisation.uncontrolled import uncontrolled_assignment
from optimisation.scenarios.hostel import SOURCE, appliances_for_forecast, flexible_appliance_specs
from optimisation.scenarios.scenarios import SCENARIO_NAMES, build_scenario, overload_forecast
from optimisation.scenarios.tariff import CURRENCY, tariff_for_slots

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_PATH = REPO_ROOT / "docs" / "benchmark.md"
MOCK_DIR = REPO_ROOT / "frontend" / "src" / "mock"
STRATEGIES: tuple[str, ...] = ("uncontrolled", "greedy", "milp")
OVERLOAD_DESCRIPTION = (
    "Contract case 'baseline overload': flat 65 kW baseline + 5 kW margin vs 60 kW capacity in "
    "every slot, with the default appliance list. No flexible load can be placed anywhere."
)


@dataclass(frozen=True, slots=True)
class Case:
    name: str
    description: str
    forecast: dict[str, Any]
    appliances: list[dict[str, Any]]
    tariff: list[float]
    clipped_windows: list[dict[str, Any]]


def cases() -> list[Case]:
    out = [
        Case(sc.name, sc.description, sc.forecast, sc.appliances, sc.tariff, sc.clipped_windows)
        for sc in (build_scenario(name) for name in SCENARIO_NAMES)
    ]
    overload = overload_forecast()
    apps, clipped = appliances_for_forecast(flexible_appliance_specs(), overload)
    out.append(Case("overload", OVERLOAD_DESCRIPTION, overload, apps, tariff_for_slots(), clipped))
    return out


# --------------------------------------------------------------------------- running


def summary(result: dict[str, Any]) -> dict[str, Any]:
    """The numbers the table shows, straight from the schedule response."""
    diag = result["diagnostics"]
    return {
        "status": result["status"],
        "strategy": result["strategy"],
        "peak_kw": result["optimised_peak_kw"],
        "original_peak_kw": result["original_peak_kw"],
        "peak_reduction_percent": result["peak_reduction_percent"],
        "energy_cost_inr": diag["energy_cost_inr"],
        "total_delay_slots": diag["total_delay_slots"],
        "priority_weighted_delay_slots": diag["priority_weighted_delay_slots"],
        "capacity_violations": result["capacity_violations"],
        "baseline_overload_slots": diag["baseline_overload_slots"],
        "solve_time_ms": diag["solve_time_ms"],
    }


def run_case(case: Case) -> dict[str, dict[str, Any]]:
    return {s: optimise(case.forecast, case.appliances, case.tariff, strategy=s) for s in STRATEGIES}


def reference_allocations(case: Case) -> list[dict[str, Any]]:
    """Uncontrolled placement (every appliance at its requested slot), for the "before" chart.
    Not a published schedule: when it breaks capacity, its schedule response has no allocations."""
    problem = build_problem(case.forecast, case.appliances)
    return to_allocations(problem.appliances, uncontrolled_assignment(problem))


# --------------------------------------------------------------------------- markdown


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:g}{suffix}"
    return f"{value}{suffix}"


def _overload(slots: Sequence[int], num_slots: int) -> str:
    if not slots:
        return "none"
    return f"all {num_slots}" if len(slots) == num_slots else ", ".join(map(str, slots))


def table(rows: list[tuple[Case, dict[str, dict[str, Any]]]]) -> str:
    head = ("Scenario | Strategy | Status | Peak kW | Reduction % | Cost INR | "
            "Delay slots (weighted) | Capacity violations | Baseline overload slots | Solve ms")
    lines = [f"| {head} |", "|" + "---|" * len(head.split(" | "))]
    for case, results in rows:
        for i, strategy in enumerate(STRATEGIES):
            s = summary(results[strategy])
            reduction = "— (before)" if strategy == "uncontrolled" else _fmt(s["peak_reduction_percent"])
            delay = "null" if s["total_delay_slots"] is None \
                else f"{s['total_delay_slots']} ({s['priority_weighted_delay_slots']})"
            cells = (
                f"**{case.name}**" if i == 0 else "", strategy, s["status"], _fmt(s["peak_kw"]),
                reduction, _fmt(s["energy_cost_inr"]), delay, _fmt(s["capacity_violations"]),
                _overload(s["baseline_overload_slots"], len(case.forecast["forecast"])),
                f"{s['solve_time_ms']:.1f}",
            )
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def milp_vs_greedy(rows: list[tuple[Case, dict[str, dict[str, Any]]]]) -> dict[str, Any] | None:
    """Cost and delay of MILP relative to greedy, over scenarios where both produced a schedule."""
    cost_change, delay_change, names = [], [], []
    for case, results in rows:
        g, m = summary(results["greedy"]), summary(results["milp"])
        if g["energy_cost_inr"] is None or m["energy_cost_inr"] is None or not g["total_delay_slots"]:
            continue
        names.append(case.name)
        cost_change.append((m["energy_cost_inr"] - g["energy_cost_inr"]) / g["energy_cost_inr"] * 100)
        delay_change.append((m["total_delay_slots"] - g["total_delay_slots"]) / g["total_delay_slots"] * 100)
    if not names:
        return None
    return {"scenarios": names, "cost_min": min(cost_change), "cost_max": max(cost_change),
            "delay_min": min(delay_change), "delay_max": max(delay_change)}


def clipping_note(rows: list[tuple[Case, dict[str, dict[str, Any]]]]) -> str:
    """Which appliance windows (configured in local hours) the 24-hour horizon cut, per case."""
    parts = [
        f"{case.name}: " + ", ".join(
            f"{c['appliance_id']} {c['window_local']} → slots {c['slots'][0]}-{c['slots'][1]}"
            + (" (dropped)" if c["dropped"] else "")
            for c in case.clipped_windows)
        for case, _ in rows if case.clipped_windows
    ]
    return "; ".join(parts) if parts else "none"


def markdown(rows: list[tuple[Case, dict[str, dict[str, Any]]]]) -> str:
    cmp = milp_vs_greedy(rows)
    if cmp is None:
        tradeoff = "MILP and greedy did not both produce a schedule in any scenario."
    else:
        tradeoff = (
            f"**Cost vs delay.** Where both produced a schedule ({len(cmp['scenarios'])} scenarios), "
            f"MILP's flexible-energy cost is {cmp['cost_min']:+.1f}% to {cmp['cost_max']:+.1f}% of "
            f"greedy's, while its total delay is {-cmp['delay_max']:.0f}% to {-cmp['delay_min']:.0f}% "
            "lower. MILP minimises peak first; after that it weighs tariff cost and priority-weighted "
            "delay equally, so it trades a little cost for much lower delay."
        )
    return "\n".join([
        "# FrostGrid optimiser benchmark",
        "",
        "Generated by `python -m scripts.benchmark`. Do not edit by hand.",
        "",
        "> **All data is simulated.** Forecasts, appliances and the time-of-day tariff come from "
        "`optimisation/scenarios/` (`\"source\": \"simulation\"`, `forecast_source: \"mock\"`); none of it is "
        "measured hostel data. Solve times are wall-clock times from one run on the development "
        "machine and vary between runs.",
        "",
        table(rows),
        "",
        "## How to read it",
        "",
        "- **Peak kW**: point baseline + flexible load, max over the 24 slots. For `uncontrolled` "
        "it is the \"before\" peak that the reduction % of the other strategies is measured against.",
        "- **Uncontrolled INFEASIBLE** means running every appliance at its requested slot breaks "
        "capacity. It is never published as a schedule, but its metrics are still reported: they "
        "are the \"before\" numbers.",
        "- **Capacity violations**: slots where safe baseline (forecast + uncertainty) + flexible "
        "load > capacity. Slots in *Baseline overload slots* are counted even when no flexible load "
        "is placed there: the baseline alone exceeds capacity, which needs administrator action.",
        "- **Cost INR**: flexible energy only, under the simulated tariff.",
        "- **Delay slots (weighted)**: Σ |first operating slot − requested slot|; in brackets "
        "weighted by priority (high 3, medium 2, low 1).",
        "- A failed MILP or greedy run has no schedule, so its metrics are `null`.",
        "",
        "## Notes",
        "",
        f"- {tradeoff}",
        "- `greedy_trap` is built so greedy's placement of the high-priority boiler preheat blocks "
        "the dryer bank into the same slot; compare its greedy and MILP peaks above.",
        "- Appliance windows are configured in local (IST) clock hours and mapped to slots from "
        f"each forecast's first timestamp. Windows clipped by the 24-hour horizon: {clipping_note(rows)}.",
        "",
        "## Scenarios",
        "",
        *[f"- **{case.name}**: {case.description}" for case, _ in rows],
        "",
    ])


# --------------------------------------------------------------------------- JSON


def benchmark_json(rows: list[tuple[Case, dict[str, dict[str, Any]]]]) -> dict[str, Any]:
    return {
        "source": SOURCE,
        "currency": CURRENCY,
        "strategies": list(STRATEGIES),
        "scenarios": [
            {"scenario": case.name, "description": case.description,
             "results": {s: summary(results[s]) for s in STRATEGIES}}
            for case, results in rows
        ],
    }


def scenario_json(case: Case, results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "source": SOURCE,
        "scenario": case.name,
        "description": case.description,
        "forecast": case.forecast,
        "appliances": case.appliances,
        "clipped_appliance_windows": case.clipped_windows,
        "tariff": {"source": SOURCE, "currency": CURRENCY, "price_per_kwh": case.tariff},
        "schedules": results,
        "uncontrolled_reference_allocations": reference_allocations(case),
    }


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def main() -> list[Path]:
    rows = [(case, run_case(case)) for case in cases()]
    written = [
        _write(DOCS_PATH, markdown(rows)),
        _write(MOCK_DIR / "benchmark.json", _dump(benchmark_json(rows))),
    ]
    written += [_write(MOCK_DIR / f"{case.name}.json", _dump(scenario_json(case, results)))
                for case, results in rows]
    return written


if __name__ == "__main__":
    for p in main():
        print(p.relative_to(REPO_ROOT))
