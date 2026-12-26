import ast
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bughunter.analysis.python import analyze
from bughunter.cli import app
from bughunter.mutation_runner import SuiteError
from bughunter.mutations import Manifest, candidates, case_files, run_mutations

DEMO = Path(__file__).resolve().parents[1] / "examples/tickets"


def test_all_operators_and_utf8_columns(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        "def decide(âge):\n    return âge is not None and âge < 5\n", encoding="utf-8"
    )
    project = analyze(tmp_path)
    changes: dict[str, list[str]] = {}
    for case in candidates(project):
        assert case.mutation
        source = case_files(project, case)["sample.py"]
        ast.parse(source)
        changes.setdefault(case.mutation.operator, []).append(source)
    assert set(changes) == {
        "flip_boundary",
        "swap_and_or",
        "increment",
        "decrement",
        "drop_condition",
        "remove_none_check",
    }
    assert "âge <= 5" in changes["flip_boundary"][0]
    assert "âge < (6)" in changes["increment"][0]
    assert len(changes["drop_condition"]) == 2


def test_manifest_filters_and_hides_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    project = analyze(DEMO)
    original = project.files["tickets.py"]

    def fake_suite(folder: Path) -> dict[str, str]:
        assert folder != DEMO
        source = (folder / "tickets.py").read_text()
        return {
            "test_children.py::test_fifth_birthday": "failed" if "age <= 5" in source else "passed",
            "test_fares.py::test_adult": "passed",
        }

    monkeypatch.setattr("bughunter.cli.docker_suite", fake_suite)
    result = CliRunner().invoke(app, ["mutate", str(DEMO), "--seed", "42"])
    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["caught"] == 1
    assert report["controls"] == 1
    manifest = Manifest.model_validate_json(Path(report["manifest"]).read_text())
    assert manifest.attempted > 1
    assert manifest.source_sha256 == project.digest()
    changed, control = manifest.cases
    assert control.function_id == changed.function_id
    assert control.mutation is None
    assert changed.killing_tests == ["test_children.py::test_fifth_birthday"]
    visible = case_files(project, changed)
    assert "test_children.py" not in visible
    assert "test_fares.py" in visible
    assert "age <= 5" in visible["tickets.py"]
    assert case_files(project, control) == project.files
    assert analyze(DEMO).files["tickets.py"] == original
    repeated = run_mutations(project, "tickets", manifest.commit, 42, fake_suite)
    assert manifest == repeated


def test_failing_baseline_stops_before_changes() -> None:
    with pytest.raises(SuiteError, match="original suite"):
        run_mutations(analyze(DEMO), "tickets", None, 0, lambda folder: {"test": "failed"})


def test_collection_changes_cannot_kill_mutants() -> None:
    results = iter([{"a": "passed", "b": "passed"}, {"a": "failed"}])
    result = run_mutations(
        analyze(DEMO), "tickets", None, 3, lambda folder: next(results), limit=1, controls=0
    )
    assert result.attempted == 1
    assert not result.cases


def test_docker_unavailable_is_a_recorded_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(folder: Path) -> dict[str, str]:
        raise SuiteError("Docker unavailable")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("bughunter.cli.docker_suite", unavailable)
    result = CliRunner().invoke(app, ["mutate", str(DEMO)])
    assert result.exit_code == 1
    assert "Docker unavailable" in result.stderr
    log = next(tmp_path.glob(".bughunter/runs/*/events.jsonl"))
    assert json.loads(log.read_text().splitlines()[-1])["kind"] == "error"
