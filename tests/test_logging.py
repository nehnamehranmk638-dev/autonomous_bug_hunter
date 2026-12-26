import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

import pytest

from bughunter.analysis.metrics import by_arm
from bughunter.config import load_settings
from bughunter.logging import HypothesisRecord, RunLog


def test_both_logs_match_and_omit_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "private-fixture")
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "test-model")
    settings = load_settings(env_file=tmp_path / ".env")
    run = RunLog("test", settings=settings, root=tmp_path, prompts={"test": "v1"})
    run.hypothesis(
        HypothesisRecord(
            function_id="a",
            grounding="docstring_and_tests",
            hypothesis={"description": "private-fixture"},
            validator_label="unverified",
        )
    )
    lines = (run.directory / "events.jsonl").read_text(encoding="utf-8").splitlines()
    with closing(sqlite3.connect(run.database)) as db:
        assert lines == [row[0] for row in db.execute("SELECT event FROM events ORDER BY id")]
    assert "private-fixture" not in "".join(lines)
    metadata = json.loads(lines[0])["payload"]
    assert metadata["model"] == "test-model"
    assert metadata["provider"] == "ollama"
    assert metadata["prompt_versions"] == {"test": "v1"}
    assert json.loads(lines[1])["run_id"] == run.run_id


def test_metrics_group_labeled_cases_by_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "test-model")
    for grounding in ["docstring", "none"]:
        monkeypatch.setenv("BUGHUNTER_EXPERIMENT__GROUNDING", grounding)
        settings = load_settings(env_file=tmp_path / ".env")
        run = RunLog("test", settings=settings, root=tmp_path)
        for i in range(3):
            run.hypothesis(
                HypothesisRecord(
                    function_id=str(i),
                    grounding=grounding,
                    hypothesis={},
                    validator_label="example",
                    truth="control" if i == 2 else "mutant",
                    detected=i != 1 and grounding == "docstring",
                    cost_usd=Decimal("0.01"),
                )
            )
    metrics = by_arm(tmp_path / "runs.sqlite3")
    first = metrics["docstring", True, "risk_ranked"]
    assert first.precision == first.recall == 0.5
    assert first.cost_usd == Decimal("0.03")
    second = metrics["none", True, "risk_ranked"]
    assert second.precision is None
    assert second.recall == 0
