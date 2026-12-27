"""Pilot with scripted model replies. Real execution is confined to the Docker CI job."""

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from bughunter.analysis.metrics import by_arm
from bughunter.analysis.python import analyze
from bughunter.analysis.results import evaluation_by_arm
from bughunter.cli import app
from bughunter.evaluation import Grid, load_grid, pairs
from bughunter.mutations import Manifest, candidates
from bughunter.regression import Regression
from bughunter.sandbox.validator import Verdict

CONFIG = Path(__file__).parents[1] / "experiment.yaml"
PARK = CONFIG.parent / "examples/park"


def test_grid_and_fingerprint() -> None:
    grid = Grid(
        repo=PARK,
        grounding=["docstring", "none"],
        selection=["random", "risk_ranked"],
        verification=[True, False],
        skeptic=[True, False],
        repeats=2,
    )
    assert len(grid.arms()) == 32
    assert {arm.seed for arm in grid.arms()} == {7, 8}
    assert len(load_grid(CONFIG).arms()) == 2
    project = analyze(PARK)
    assert len(list(candidates(project))) == 20
    manifest = Manifest(repo="park", commit=None, seed=1, source_sha256="other")
    with pytest.raises(ValueError, match="fingerprint"):
        pairs(project, manifest)
    manifest.source_sha256 = project.digest()
    manifest.cases.append(next(candidates(project)))
    with pytest.raises(ValueError, match="caught"):
        pairs(project, manifest)


def fake_suite(folder: Path) -> dict[str, str]:
    # Enumerate changed return lines without ever importing the demo.
    source = (folder / "park.py").read_text(encoding="utf-8")
    changed = "return (" in source
    return {
        "test_boundaries.py::test_boundary": "failed" if changed else "passed",
        "test_regular.py::test_ordinary_inputs": "passed",
    }


def script(prompt: str) -> dict[str, Any]:
    if prompt.startswith("Find"):
        assert "test_below_height_limit" not in prompt
        assert "test_ordinary_inputs" in prompt
        name = "below_height_limit"
        if "def below_height_limit(" in prompt and "height <= limit" in prompt:
            args, expected = "5, 5", "False"
        elif "def within_capacity(" in prompt:
            # Deliberately flag two cases where the supplied input actually works.
            name = "within_capacity"
            args, expected = "3, 7", "True"
        else:
            return {"hypothesis": None}
        return {
            "hypothesis": {
                "function": "park." + name,
                "suspected_bug": "boundary",
                "category": "comparison",
                "trigger_input": args,
                "expected_behavior": expected,
                "expected_behavior_source": "docstring",
                "reasoning": "check stated cutoff",
                "confidence": 0.9,
            }
        }
    if prompt.startswith("Write pytest"):
        target = prompt.split("from park import ")[1].splitlines()[0]
        expected = prompt.split("assert ")[1].splitlines()[0]
        return {"source": f"from park import {target}\n\ndef test_case():\n    assert {expected}\n"}
    assert prompt.startswith("Fix the logic")
    return {"remove": "return (height <= limit)", "add": "return height < limit"}


def simulated(request: httpx.Request) -> httpx.Response:
    data = json.loads(request.content)
    response = script(data["messages"][0]["content"])
    return httpx.Response(
        200,
        json={
            "message": {"content": json.dumps(response)},
            "prompt_eval_count": 50,
            "eval_count": 25,
        },
    )


def verify(files: dict[str, str], source: str, expected: str, **kwargs: Any) -> Verdict:
    failed = "height <= limit" in files["park.py"] and "below_height_limit" in expected
    return Verdict(label="likely_bug" if failed else "refuted", reason="fixture", runs=[])


def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real: bool) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "scripted-pilot")
    monkeypatch.setenv("BUGHUNTER_BUDGET__MAX_CALLS", "140")
    monkeypatch.setenv("BUGHUNTER_BUDGET__MAX_TOKENS", "100000")
    monkeypatch.setenv("BUGHUNTER_BUDGET__MAX_SECONDS", "600")
    original = httpx.AsyncClient
    monkeypatch.setattr(
        "bughunter.cli.httpx.AsyncClient",
        lambda: original(transport=httpx.MockTransport(simulated)),
    )
    if not real:
        monkeypatch.setattr("bughunter.evaluation.docker_suite", fake_suite)
        monkeypatch.setattr("bughunter.analysis.risk.measure", lambda *args: {})
        monkeypatch.setattr("bughunter.evaluation.verify", verify)
        monkeypatch.setattr("bughunter.loop.verify", verify)
        monkeypatch.setattr("bughunter.regression.baseline", lambda *args: {"test": "passed"})
        monkeypatch.setattr(
            "bughunter.regression.check",
            lambda *args: Regression(
                passed=True, candidate_passed=True, outcomes={"test": "passed"}
            ),
        )


def pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, real: bool) -> None:
    setup(tmp_path, monkeypatch, real)
    runner = CliRunner()
    result = runner.invoke(app, ["eval", "--config", str(CONFIG)])
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["completed_cases"] == 80
    directory = tmp_path / ".bughunter/runs" / report["run_id"]
    rows = evaluation_by_arm(tmp_path / ".bughunter/runs.sqlite3", report["run_id"])
    assert len(rows) == 2
    off, on = rows
    pooled = by_arm(tmp_path / ".bughunter/runs.sqlite3")
    assert pooled["docstring_and_tests", False, "risk_ranked"].precision == off.precision
    assert pooled["docstring_and_tests", True, "risk_ranked"].recall == on.recall
    assert off.functions == on.functions == 20
    assert off.controls == on.controls == 20
    assert off.precision == pytest.approx(1 / 3) and on.precision == 1
    assert off.recall == on.recall == 0.05
    assert off.failures["equivalent_behavior"] == 1 and off.control_alerts == 1
    assert on.fix_success == 1 and off.fix_success is None
    assert "precision_low" in (directory / "results.csv").read_text()
    assert "<svg" in (directory / "precision.svg").read_text()
    assert not list(directory.rglob("pr.md"))
    view = runner.invoke(app, ["report", report["run_id"]])
    assert view.exit_code == 0 and "Precision" in view.output
    print((directory / "report.md").read_text(encoding="utf-8"))


def test_scripted_pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pilot(tmp_path, monkeypatch, False)


@pytest.mark.skipif(os.getenv("BUGHUNTER_TEST_DOCKER") != "1", reason="requires both images")
def test_docker_pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pilot(tmp_path, monkeypatch, True)


def test_grid_budget_and_invalid_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    setup(tmp_path, monkeypatch, False)
    monkeypatch.setenv("BUGHUNTER_BUDGET__MAX_CALLS", "1")
    runner = CliRunner()
    report = runner.invoke(app, ["eval", "--config", str(CONFIG)])
    assert report.exit_code == 1, report.exception
    data = json.loads(report.stdout)
    assert data["status"] == "budget_exceeded" and data["budget"]["calls"] == 1
    assert (tmp_path / ".bughunter/runs" / data["run_id"] / "report.md").exists()
    config = tmp_path / "bad.yaml"
    config.write_text("repo: [")
    assert runner.invoke(app, ["eval", "--config", str(config)]).exit_code == 2
