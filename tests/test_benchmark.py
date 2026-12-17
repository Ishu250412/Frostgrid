"""Tests for scripts/benchmark.py (runs every scenario; writes only to a temp directory)."""

import json
from pathlib import Path
from typing import Any

import pytest

import scripts.benchmark as bench
from optimisation.models import ScheduleResponse
from optimisation.scenarios.scenarios import SCENARIO_NAMES


@pytest.fixture(scope="module")
def rows() -> list[tuple[bench.Case, dict[str, dict[str, Any]]]]:
    return [(case, bench.run_case(case)) for case in bench.cases()]


def test_covers_every_scenario_and_the_overload_case(rows: list) -> None:
    assert [case.name for case, _ in rows] == [*SCENARIO_NAMES, "overload"]


def test_every_result_is_a_contract_schedule(rows: list) -> None:
    for _, results in rows:
        assert set(results) == set(bench.STRATEGIES)
        for result in results.values():
            ScheduleResponse.model_validate(result)


def test_uncontrolled_before_numbers_are_never_null(rows: list) -> None:
    for _, results in rows:
        s = bench.summary(results["uncontrolled"])
        assert s["peak_kw"] is not None and s["energy_cost_inr"] is not None
        assert s["total_delay_slots"] == 0 and s["capacity_violations"] is not None


def test_markdown_states_simulated_data_and_lists_every_row(rows: list) -> None:
    md = bench.markdown(rows)
    assert "All data is simulated" in md
    for case, _ in rows:
        assert f"**{case.name}**" in md
    assert md.count("| milp |") == len(rows)


def test_main_writes_docs_and_mocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench, "DOCS_PATH", tmp_path / "docs" / "benchmark.md")
    monkeypatch.setattr(bench, "MOCK_DIR", tmp_path / "mock")
    monkeypatch.setattr(bench, "REPO_ROOT", tmp_path)
    written = bench.main()
    names = {p.name for p in written}
    assert {"benchmark.md", "benchmark.json", "greedy_trap.json", "overload.json"} <= names
    mock = json.loads((tmp_path / "mock" / "greedy_trap.json").read_text(encoding="utf-8"))
    assert mock["source"] == "simulation"
    assert set(mock["schedules"]) == {"uncontrolled", "greedy", "milp"}
    assert len(mock["tariff"]["price_per_kwh"]) == len(mock["forecast"]["forecast"]) == 24
    assert mock["uncontrolled_reference_allocations"]
    summary = json.loads((tmp_path / "mock" / "benchmark.json").read_text(encoding="utf-8"))
    assert summary["source"] == "simulation"
    assert [r["scenario"] for r in summary["replanning"]] == ["cold_wave_midday"]
    assert set(summary["replanning"][0]["results"]) == set(bench.REPLAN_ROWS)

    midday = json.loads((tmp_path / "mock" / "cold_wave_midday.json").read_text(encoding="utf-8"))
    assert midday["source"] == "simulation"
    original, replanned = midday["original"]["schedule"], midday["replan"]["schedule"]
    ScheduleResponse.model_validate(original)
    ScheduleResponse.model_validate(replanned)
    assert replanned["schedule_version"] == original["schedule_version"] + 1
    assert replanned["forecast_id"] == midday["replan"]["forecast"]["forecast_id"]
    assert replanned["diagnostics"]["replanned_from"]["forecast_id"] == original["forecast_id"]
    assert set(midday["replan"]["alternatives"]) == {"keep_previous", "uncontrolled", "greedy"}
    assert "## Replanning" in (tmp_path / "docs" / "benchmark.md").read_text(encoding="utf-8")
