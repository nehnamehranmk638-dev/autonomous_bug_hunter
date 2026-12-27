"""Classify a single proposed behavior check from three isolated pytest runs."""

import ast
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from bughunter.llm import BudgetExceeded
from bughunter.sandbox.runner import TEST_FILE, Execution, run_test, snapshot

Label = Literal[
    "likely_bug", "refuted", "broken_test", "flaky", "timeout", "review", "unverified", "rejected"
]
BROKEN = {
    "NameError",
    "ImportError",
    "ModuleNotFoundError",
    "TypeError",
    "SyntaxError",
    "IndentationError",
    "UnboundLocalError",
}
MAX_REWRITES = 3


class Verdict(BaseModel):
    label: Label
    reason: str
    runs: list[Execution]
    actual: str | None = None

    def should_rewrite(self, retries_used: int) -> bool:
        return self.label == "broken_test" and 0 <= retries_used < MAX_REWRITES


class Failure(BaseModel):
    exception: str
    file: str
    line: int
    message: str


class TestCase(BaseModel):
    nodeid: str
    outcome: str
    failures: dict[str, Failure]
    call: dict[str, object] | None = None


class Collection(BaseModel):
    nodeid: str
    outcome: str
    longrepr: str = ""


class Report(BaseModel):
    model_config = ConfigDict(strict=True)
    exitcode: int
    tests: list[TestCase] = Field(default_factory=list)
    collectors: list[Collection] = Field(default_factory=list)


def _expected_line(source: str, expected: str) -> int | None:
    """Compare syntax, ignoring whitespace. A different assertion cannot confirm a claim."""
    try:
        tree = ast.parse(source)
        expression = ast.parse(expected.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    if len(tests) != 1:
        return None
    assertion = tests[0].body[-1]
    if not isinstance(assertion, ast.Assert) or ast.dump(assertion.test) != ast.dump(expression):
        return None
    # A skipped branch or early return must not count as a successful check.
    if any(
        isinstance(n, (ast.Assert, ast.Return)) and n is not assertion for n in ast.walk(tests[0])
    ):
        return None
    return assertion.lineno


def _classify(run: Execution, expected_line: int | None) -> tuple[Label, str, str]:
    try:
        report = Report.model_validate(run.report)
    except ValidationError:
        return "review", "No valid pytest report.", str(run.exit_code)
    if run.exit_code != report.exitcode:
        return "review", "Exit status disagrees with pytest.", str(run.exit_code)
    if report.exitcode == 2 and not report.tests:
        for item in report.collectors:
            if item.nodeid == TEST_FILE and item.outcome == "failed":
                errors = re.findall(r"(?m)^(?:E\s+)?(\w+Error):", item.longrepr)
                if errors and errors[-1] in BROKEN:
                    return "broken_test", "The test could not be collected.", item.longrepr
        return "review", "Collection failed outside the proposed test.", ""
    if len(report.tests) != 1:
        return "review", "Expected exactly one collected test.", str(len(report.tests))
    test = report.tests[0]
    if not test.nodeid.startswith(TEST_FILE + "::") or not test.call:
        return "review", "The candidate test body did not run.", test.nodeid
    if test.call.get("outcome") != test.outcome or set(test.failures) - {"call"}:
        return "review", "Test setup or teardown interfered.", test.nodeid
    failure = test.failures.get("call")
    if test.outcome == "passed" and report.exitcode == 0 and not failure:
        if expected_line is None:
            return "review", "The test does not check the specified assertion.", test.nodeid
        return "refuted", "The proposed assertion passed.", test.nodeid
    if test.outcome != "failed" or report.exitcode != 1 or not failure:
        return "review", "No reliable assertion result.", test.nodeid
    fingerprint = test.nodeid + failure.model_dump_json()
    if failure.file != f"/repo/{TEST_FILE}":
        return "review", "The exception came from outside the test.", fingerprint
    if failure.exception in BROKEN:
        return "broken_test", "The test itself raised " + failure.exception + ".", fingerprint
    if failure.exception == "AssertionError" and failure.line == expected_line:
        return "likely_bug", "The specified assertion failed consistently.", fingerprint
    return "review", "The failure did not match the proposed assertion.", fingerprint


def validate(runs: list[Execution], source: str, expected: str) -> Verdict:
    if any(run.timed_out for run in runs):
        return Verdict(label="timeout", reason="Time limit reached. Review this case.", runs=runs)
    if len(runs) != 3:
        return Verdict(label="review", reason="Three complete runs are required.", runs=runs)
    line = _expected_line(source, expected)
    observations = [_classify(run, line) for run in runs]
    if len(set(observations)) != 1:
        return Verdict(label="flaky", reason="Results differed across three runs.", runs=runs)
    label, reason, _ = observations[0]
    actual = None
    if label == "likely_bug":
        # Retain only a simple scalar, never the full exception or captured output.
        failure = Report.model_validate(runs[0].report).tests[0].failures["call"]
        value = re.match(
            r"assert (True|False|None|-?\d{1,24}(?:\.\d{1,24})?) (?:is|==) ", failure.message
        )
        actual = value.group(1) if value else None
    return Verdict(label=label, reason=reason, runs=runs, actual=actual)


def verify(
    files: dict[str, str],
    source: str,
    expected: str,
    *,
    timeout: int = 10,
    verification: bool = True,
    remaining: Callable[[], float] | None = None,
) -> Verdict:
    """Run only the submitted test in a fresh container on each attempt."""
    if not verification:
        return Verdict(label="unverified", reason="Verification disabled.", runs=[])
    runs = []
    with snapshot(files, source) as folder:
        for _ in range(3):
            allowance = min(timeout, int(remaining())) if remaining else timeout
            if allowance < 1:
                raise BudgetExceeded("seconds")
            result = run_test(folder, allowance)
            if remaining:
                remaining()
                if result.timed_out and allowance < timeout:
                    raise BudgetExceeded("seconds")
            runs.append(result)
            if result.timed_out:
                break
    return validate(runs, source, expected)
