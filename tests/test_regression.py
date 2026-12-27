from pathlib import Path
from typing import Any

import pytest

from bughunter import regression
from bughunter.llm import BudgetExceeded
from bughunter.sandbox.runner import TEST_FILE, Execution, SandboxError

FILES = {"example.py": "pass"}
BEFORE = {"first": "passed", "second": "failed"}


def execution(outcomes: dict[str, str]) -> Execution:
    code = int("failed" in outcomes.values())
    return Execution(
        stdout="private",
        stderr="",
        exit_code=code,
        duration_seconds=0.02,
        timed_out=False,
        report={
            "exitcode": code,
            "tests": [
                {"nodeid": name, "call": {"outcome": status}, "outcome": status, "failures": {}}
                for name, status in outcomes.items()
            ],
        },
    )


@pytest.mark.parametrize(
    "after",
    [
        BEFORE,
        {"first": "failed", "second": "passed"},
        {"first": "passed"},
        {},
        {"first": "passed", "second": "skipped"},
    ],
)
def test_compares_each_test_and_keeps_candidate_separate(
    monkeypatch: pytest.MonkeyPatch, after: dict[str, str]
) -> None:
    calls = []

    def run(folder: Path, timeout: int, *, suite: bool) -> Execution:
        assert (folder / TEST_FILE).exists() is not suite
        calls.append(suite)
        if not suite:
            return execution({TEST_FILE + "::test_one": "passed"})
        return execution(BEFORE if len(calls) == 1 else after)

    monkeypatch.setattr(regression, "run_test", run)
    before = regression.baseline(FILES, lambda: 90)
    result = regression.check(FILES, "pass", before, lambda: 90)
    assert result.passed == (after == BEFORE)
    assert result.candidate_passed
    assert "private" not in result.feedback
    assert calls == [True, False, True]


def test_missing_or_skipped_test_and_timeouts_never_count(monkeypatch: pytest.MonkeyPatch) -> None:
    def skipped(*args: Any, **kwargs: Any) -> Execution:
        return execution({TEST_FILE + "::test_case": "skipped"})

    monkeypatch.setattr(regression, "run_test", skipped)
    with pytest.raises(SandboxError, match="baseline"):
        regression.baseline(FILES, lambda: 80)
    assert not regression.check(FILES, "pass", BEFORE, lambda: 80).passed
    with pytest.raises(BudgetExceeded):
        regression.baseline(FILES, lambda: 0.9)
    result = execution(BEFORE)
    result.timed_out = True
    monkeypatch.setattr(regression, "run_test", lambda *args, **kwargs: result)
    with pytest.raises(BudgetExceeded):
        regression.check(FILES, "pass", BEFORE, lambda: 2)
