"""Verify each repair against the failing test and the original pytest outcomes."""

from collections.abc import Callable

from pydantic import BaseModel, ValidationError

from bughunter.llm import BudgetExceeded
from bughunter.sandbox.runner import TEST_FILE, SandboxError, run_test, snapshot
from bughunter.sandbox.validator import Report


class Regression(BaseModel):
    passed: bool = False
    candidate_passed: bool = False
    outcomes: dict[str, str] | None = None
    feedback: str = ""


def _run(files: dict[str, str], test: str | None, remaining: Callable[[], float]) -> Report | None:
    limit = 60 if test is None else 10
    with snapshot(files, test) as folder:
        timeout = min(limit, int(remaining()))
        if timeout < 1:
            raise BudgetExceeded("seconds")
        result = run_test(folder, timeout, suite=test is None)
    remaining()
    if result.timed_out and timeout < limit:
        raise BudgetExceeded("seconds")
    if result.timed_out or result.exit_code not in (0, 1):
        return None
    try:
        report = Report.model_validate(result.report)
    except ValidationError:
        return None
    if not report.tests or report.exitcode != result.exit_code:
        return None
    if any(item.outcome == "failed" for item in report.collectors):
        return None
    return report


def suite(files: dict[str, str], remaining: Callable[[], float]) -> dict[str, str] | None:
    """An empty, incomplete or erroneous suite cannot establish equivalence."""
    report = _run(files, None, remaining)
    if report is None:
        return None
    outcomes = {case.nodeid: case.outcome for case in report.tests}
    if len(outcomes) != len(report.tests) or not set(outcomes.values()) <= {
        "passed",
        "failed",
        "skipped",
        "xfailed",
        "xpassed",
    }:
        return None
    if ("failed" in outcomes.values()) != bool(report.exitcode):
        return None
    if not any(result in {"passed", "failed"} for result in outcomes.values()):
        return None
    return outcomes


def baseline(files: dict[str, str], remaining: Callable[[], float]) -> dict[str, str]:
    outcomes = suite(files, remaining)
    if outcomes is None:
        raise SandboxError("Cannot establish a baseline. Check pytest collection and dependencies.")
    return outcomes


def check(
    files: dict[str, str], test: str, before: dict[str, str], remaining: Callable[[], float]
) -> Regression:
    report = _run(files, test, remaining)
    if report is None or len(report.tests) != 1:
        return Regression(feedback="The new test timed out or did not run correctly.")
    case = report.tests[0]
    if (
        report.exitcode != 0
        or case.outcome != "passed"
        or not case.nodeid.startswith(TEST_FILE + "::")
        or not case.call
        or case.call.get("outcome") != "passed"
        or case.failures
    ):
        failure = case.failures.get("call")
        # Avoid forwarding arbitrary captured output or exception messages to the model.
        detail = f"{failure.exception} on line {failure.line}" if failure else case.outcome
        return Regression(feedback=f"New test did not pass: {detail}.")
    after = suite(files, remaining)
    feedback = ""
    if after is None:
        feedback = "The original test suite could no longer run successfully."
    elif after != before:
        changes = [
            f"{name}: {before.get(name, 'absent')} -> {after.get(name, 'absent')}"
            for name in sorted(before.keys() | after.keys())
            if before.get(name) != after.get(name)
        ]
        feedback = "Pytest outcomes changed: " + ", ".join(changes[:5])[:512]
    return Regression(passed=not feedback, candidate_passed=True, outcomes=after, feedback=feedback)
