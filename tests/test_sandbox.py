import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from typer.testing import CliRunner

from bughunter.cli import app
from bughunter.sandbox.runner import TEST_FILE, SandboxError, run_test, snapshot


@pytest.mark.parametrize(
    "name", ["../escape.py", "/outside.py", "C:\\escape.py", ".env", TEST_FILE]
)
def test_snapshot_rejects_invalid_paths(name: str) -> None:
    with pytest.raises(ValueError), snapshot({name: "pass"}, "pass"):
        pytest.fail("unexpected snapshot")


def test_snapshot_is_disposable() -> None:
    with snapshot({"src/a.py": "value = 2"}, "raise RuntimeError") as root:
        assert (root / TEST_FILE).read_text() == "raise RuntimeError"
        assert (root / "src/a.py").read_text() == "value = 2"
    assert not root.exists()


def test_runner_limits_resources_and_always_removes_container(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client = MagicMock()
    container = client.containers.create.return_value
    monkeypatch.setattr("bughunter.sandbox.runner.DockerClient.from_env", lambda timeout: client)
    container.wait.side_effect = TimeoutError
    result = run_test(tmp_path, 2)
    assert result.timed_out and result.report is None
    container.wait.assert_called_once_with(timeout=5)
    options = client.containers.create.call_args.kwargs
    assert options["command"] == ["2", TEST_FILE]
    assert options["network_disabled"] and options["network_mode"] == "none"
    assert options["user"] == "65534:65534"
    assert options["mem_limit"] == "512m" and options["nano_cpus"] == 1_000_000_000
    assert options["pids_limit"] == 64 and options["cap_drop"] == ["ALL"]
    assert options["read_only"] and "noexec" in options["tmpfs"]["/tmp"]
    assert options["volumes"] == {str(tmp_path.resolve()): {"bind": "/repo", "mode": "ro"}}
    container.remove.assert_called_once_with(force=True)
    client.close.assert_called_once()


def test_unusable_output_and_mismatched_exit_codes_are_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("bughunter.sandbox.runner.run_container", lambda *args: (0, b"not JSON"))
    with pytest.raises(SandboxError, match="usable"):
        run_test(tmp_path)
    raw = json.dumps(
        {
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "duration_seconds": 1,
            "timed_out": False,
            "report": {},
        }
    ).encode()
    monkeypatch.setattr("bughunter.sandbox.runner.run_container", lambda *args: (0, raw))
    with pytest.raises(SandboxError, match="disagree"):
        run_test(tmp_path)


def test_cli_reports_infrastructure_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    candidate = tmp_path / "check.txt"
    candidate.write_text("def test_example(): assert 1 == 1")

    def unavailable(*args: object, **kwargs: object) -> None:
        raise SandboxError("Docker unavailable")

    monkeypatch.setattr("bughunter.cli.verify", unavailable)
    result = CliRunner().invoke(app, ["verify", ".", "check.txt", "--expect", "1 == 1"])
    assert result.exit_code == 1
    assert "Docker unavailable" in result.stderr
    events = next(tmp_path.glob(".bughunter/runs/*/events.jsonl"))
    assert json.loads(events.read_text().splitlines()[-1])["kind"] == "error"
