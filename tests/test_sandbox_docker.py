"""Exercise the real image. All candidate strings execute exclusively in Docker."""

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bughunter.cli import app
from bughunter.sandbox.runner import run_test, snapshot
from bughunter.sandbox.validator import verify

pytestmark = pytest.mark.skipif(
    os.getenv("BUGHUNTER_TEST_DOCKER") != "1", reason="requires the Linux sandbox image"
)
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TICKETS = {"tickets.py": (EXAMPLES / "tickets/tickets.py").read_text(encoding="utf-8")}


def test_real_discount_bug_from_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        app,
        [
            "verify",
            str(EXAMPLES / "tickets"),
            str(EXAMPLES / "check_discount.py"),
            "--expect",
            "group_discount(10) is True",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["label"] == "likely_bug", data
    assert len(data["runs"]) == 3
    assert all(run["exit_code"] == 1 for run in data["runs"])
    log = tmp_path / ".bughunter/runs" / data["run_id"] / "events.jsonl"
    assert (
        json.loads(log.read_text().splitlines()[-1])["payload"]["validator_label"] == "likely_bug"
    )


def test_passing_assertion_and_separate_streams() -> None:
    source = """import sys
from tickets import group_discount

def test_discount():
    print("hello stdout")
    print("hello stderr", file=sys.stderr)
    assert group_discount(12) is True
"""
    verdict = verify(TICKETS, source, "group_discount(12) is True")
    assert verdict.label == "refuted", verdict
    for run in verdict.runs:
        assert "hello stdout" in run.stdout
        assert "hello stderr" in run.stderr
        assert run.report and run.exit_code == 0 and run.duration_seconds > 0


@pytest.mark.parametrize(
    "source",
    [
        "def test_bad(): assert missing_name(1)",
        "def test_bad(): assert len(3)",
        "from tickets import missing_function\n\ndef test_bad(): assert missing_function()",
        "def test_bad(: pass",
    ],
)
def test_broken_test_is_not_a_bug(source: str) -> None:
    verdict = verify(TICKETS, source, "missing_name(1)")
    assert verdict.label == "broken_test", verdict


def test_network_and_source_writes_are_blocked() -> None:
    source = """import errno
import os
from pathlib import Path
import socket
import pytest

def test_isolation():
    assert os.geteuid() != 0
    assert os.statvfs('/repo').f_flag & os.ST_RDONLY
    assert os.statvfs('/').f_flag & os.ST_RDONLY
    with pytest.raises(OSError):
        Path('/repo/tickets.py').write_text('changed')
    with pytest.raises(OSError):
        Path('/repo/new_file').touch()
    scratch = Path('/tmp/probe')
    scratch.write_text('temporary')
    assert scratch.read_text() == 'temporary'
    with socket.socket() as sock:
        sock.settimeout(1)
        assert sock.connect_ex(('192.0.2.1', 80)) in (errno.ENETUNREACH, errno.EHOSTUNREACH)
"""
    with snapshot(TICKETS, source) as folder:
        run = run_test(folder)
        assert run.exit_code == 0 and run.report, run
        assert (folder / "tickets.py").read_text() == TICKETS["tickets.py"]
        assert not (folder / "new_file").exists()


def test_infinite_loop_is_stopped() -> None:
    verdict = verify(TICKETS, "def test_spin():\n    while True: pass", "True", timeout=2)
    assert verdict.label == "timeout"
    assert len(verdict.runs) == 1
    assert verdict.runs[0].timed_out
    assert verdict.runs[0].duration_seconds < 8
