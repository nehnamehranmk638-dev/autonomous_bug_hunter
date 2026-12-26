import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from bughunter.cli import app
from bughunter.mutation_runner import SuiteError, docker_suite, outcomes
from bughunter.mutations import Manifest


def test_only_complete_test_call_failures_count() -> None:
    test = {"nodeid": "test_sample.py::test_one", "outcome": "failed"}
    raw = json.dumps({"exitcode": 1, "tests": [test]}).encode()
    with pytest.raises(SuiteError, match="setup or teardown"):
        outcomes(raw, 1)
    complete = {**test, "call": {"outcome": "failed"}}
    raw = json.dumps({"exitcode": 1, "tests": [complete]}).encode()
    assert outcomes(raw, 1) == {"test_sample.py::test_one": "failed"}
    with pytest.raises(SuiteError):
        outcomes(raw, 2)
    with pytest.raises(SuiteError):
        outcomes(b"malformed", 0)


def test_container_is_removed_on_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    client = MagicMock()
    container = client.containers.create.return_value
    container.wait.side_effect = TimeoutError
    monkeypatch.setattr("bughunter.mutation_runner.DockerClient.from_env", lambda timeout: client)
    with pytest.raises(SuiteError):
        docker_suite(tmp_path)
    options = client.containers.create.call_args.kwargs
    assert options["network_mode"] == "none"
    assert options["read_only"]
    assert options["volumes"][str(tmp_path.resolve())]["mode"] == "ro"
    container.remove.assert_called_once_with(force=True)
    client.close.assert_called_once()


@pytest.mark.skipif(os.getenv("BUGHUNTER_TEST_DOCKER") != "1", reason="requires mutation image")
def test_real_ticket_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    demo = Path(__file__).resolve().parents[1] / "examples/tickets"
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["mutate", str(demo), "--seed", "7"])
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout)
    manifest = Manifest.model_validate_json(Path(summary["manifest"]).read_text())
    assert manifest.attempted == 9
    assert summary["caught"] == 5
    assert summary["controls"] == 1
    assert any(
        case.mutation
        and case.mutation.operator == "flip_boundary"
        and case.killing_tests == ["test_children.py::test_fifth_birthday"]
        for case in manifest.cases
    )
