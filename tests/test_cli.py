import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bughunter.cli import app


def test_check_config_prints_effective_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "run.toml"
    config.write_text('[llm]\nmodel = "test-model"\n', encoding="utf-8")
    result = CliRunner().invoke(app, ["check-config", "--config", str(config)])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["llm"]["model"] == "test-model"


def test_llm_smoke_emits_report_when_budget_prevents_first_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "test-model")
    monkeypatch.setenv("BUGHUNTER_BUDGET__MAX_TOKENS", "1")
    result = CliRunner().invoke(app, ["llm-smoke", "How many?"])

    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert report["status"] == "budget_exceeded"
    assert report["budget"]["calls"] == 0
    assert report["budget"]["cost_usd"] == "0"
