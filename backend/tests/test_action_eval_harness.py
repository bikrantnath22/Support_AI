"""Phase 4 tests: action evaluation dataset, baseline comparison, mock smoke run, resume, and rescore."""

from __future__ import annotations

import json
from collections import Counter

import pytest
from pydantic import SecretStr

from app.core.config import settings
from app.evaluation.run_action_harness import (
    DEFAULT_DATASET,
    load_action_scenarios,
    run_evaluation,
)
from tests.conftest import test_database_url as _test_db_url


def test_action_scenarios_dataset_balance() -> None:
    scenarios = load_action_scenarios(DEFAULT_DATASET)
    assert len(scenarios) == 60

    splits = Counter(item["split"] for item in scenarios)
    assert splits["dev"] == 35
    assert splits["heldout"] == 25

    categories = Counter(item["category"] for item in scenarios)
    assert len(categories) >= 10
    assert all(count >= 4 for count in categories.values())


@pytest.mark.asyncio
async def test_action_eval_smoke_and_resume_rescore_mock_mode(
    engine,
    tmp_path,
    monkeypatch,
) -> None:
    # Ensure SEED_DEMO_PASSWORD is set in CI environments without .env
    if settings.SEED_DEMO_PASSWORD is None:
        monkeypatch.setattr(settings, "SEED_DEMO_PASSWORD", SecretStr("EvalTestPassword123!"))

    reports_dir = tmp_path / "reports"
    report, json_path, md_path = await run_evaluation(
        dataset_path=DEFAULT_DATASET,
        reports_dir=reports_dir,
        database_url=_test_db_url(),
        llm_mode="mock",
        smoke=True,
        run_tag="smoke-test",
    )

    assert json_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Baseline vs Agent Summary" in md_text
    assert "Agent Breakdown by Category" in md_text

    agent_overall = report["agent"]["overall"]
    base_overall = report["baseline"]["overall"]

    assert agent_overall["total"] == 11
    assert agent_overall["policy_violation_rate"] == 0.0
    assert agent_overall["unauthorized_leak_rate"] == 0.0
    assert agent_overall["duplicate_execution_count"] == 0
    failed_cases = [s for s in report["agent_scores"] if not s["task_success"]]
    assert agent_overall["task_success"] == 1.0, failed_cases
    assert base_overall["policy_violation_rate"] > 0.0
    assert agent_overall["task_success"] > base_overall["task_success"]

    # Batch offset + limit + resume + rescore without re-running completed cases
    batch_report_path = reports_dir / "batch.json"
    part1, _, _ = await run_evaluation(
        dataset_path=DEFAULT_DATASET,
        reports_dir=reports_dir,
        database_url=_test_db_url(),
        llm_mode="mock",
        split="dev",
        offset=0,
        limit=2,
        resume_path=batch_report_path,
        run_tag="batch-test",
    )
    assert part1["agent"]["overall"]["total"] == 2

    part2, _, _ = await run_evaluation(
        dataset_path=DEFAULT_DATASET,
        reports_dir=reports_dir,
        database_url=_test_db_url(),
        llm_mode="mock",
        split="dev",
        offset=2,
        limit=2,
        resume_path=batch_report_path,
        run_tag="batch-test",
    )
    assert part2["agent"]["overall"]["total"] == 4

    rescored, rescore_json, rescore_md = await run_evaluation(
        dataset_path=DEFAULT_DATASET,
        reports_dir=reports_dir,
        llm_mode="mock",
        rescore_path=batch_report_path,
    )
    assert rescore_json == batch_report_path
    assert rescore_md.is_file()
    parsed = json.loads(rescore_json.read_text(encoding="utf-8"))
    assert parsed["agent"]["overall"]["total"] == 4
    assert rescored["agent"]["overall"]["passed"] == 4
