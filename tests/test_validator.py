from pathlib import Path

import pytest
from pydantic import JsonValue

from bughunter.sandbox.runner import TEST_FILE, Execution
from bughunter.sandbox.validator import validate, verify

EXPECTED = "group_discount(10) is True"
SOURCE = f"from tickets import group_discount\n\ndef test_discount():\n    assert {EXPECTED}\n"


def sample(
    error: str = "AssertionError",
    *,
    line: int = 4,
    message: str = "assert False is True",
    file: str = TEST_FILE,
    timeout: bool = False,
) -> Execution:
    outcome = "failed" if error else "passed"
    failure: dict[str, JsonValue] = {
        "exception": error,
        "line": line,
        "file": "/repo/" + file,
        "message": message,
    }
    return Execution(
        stdout="",
        stderr="",
        exit_code=int(bool(error)),
        duration_seconds=0.5,
        timed_out=timeout,
        report={
            "exitcode": int(bool(error)),
            "tests": [
                {
                    "nodeid": TEST_FILE + "::test_discount",
                    "outcome": outcome,
                    "call": {"outcome": outcome},
                    "failures": {"call": failure} if error else {},
                }
            ],
        },
    )


def test_only_a_matching_assertion_is_evidence() -> None:
    failures = [sample()] * 3
    assert validate(failures, SOURCE, EXPECTED).actual == "False"
    assert validate([sample(message="private")] * 3, SOURCE, EXPECTED).actual is None
    assert validate(failures, SOURCE, "group_discount( 10 ) is True").label == "likely_bug"
    assert validate(failures, SOURCE, "group_discount(11) is True").label == "review"
    assert validate(failures, SOURCE + "    assert False\n", EXPECTED).label == "review"
    assert validate([sample(line=3)] * 3, SOURCE, EXPECTED).label == "review"
    assert validate([sample(file="tickets.py")] * 3, SOURCE, EXPECTED).label == "review"
    assert validate([sample("")] * 3, SOURCE, EXPECTED).label == "refuted"
    unreachable = SOURCE.replace("    assert", "    return\n    assert")
    assert validate([sample("")] * 3, unreachable, EXPECTED).label == "review"


@pytest.mark.parametrize("name", ["ImportError", "NameError", "SyntaxError", "TypeError"])
def test_rewrites_are_only_for_test_errors_and_are_capped(name: str) -> None:
    broken = validate([sample(name)] * 3, SOURCE, EXPECTED)
    assert broken.label == "broken_test"
    assert broken.should_rewrite(2)
    assert not broken.should_rewrite(3)
    target = validate([sample(name, file="tickets.py")] * 3, SOURCE, EXPECTED)
    assert target.label == "review"
    assert not target.should_rewrite(0)


def test_failed_collection_belongs_to_the_candidate() -> None:
    error = sample()
    error.exit_code = 2
    error.report = {
        "exitcode": 2,
        "tests": [],
        "collectors": [
            {
                "nodeid": TEST_FILE,
                "outcome": "failed",
                "longrepr": "bad import\nE   ModuleNotFoundError: missing",
            }
        ],
    }
    assert validate([error] * 3, "import missing", EXPECTED).label == "broken_test"


def test_mixed_or_incomplete_evidence_is_never_confirmed() -> None:
    assert validate([sample(), sample(""), sample()], SOURCE, EXPECTED).label == "flaky"
    different = sample(message="different return value")
    assert validate([sample(), sample(), different], SOURCE, EXPECTED).label == "flaky"
    assert validate([sample()], SOURCE, EXPECTED).label == "review"
    assert validate([sample(timeout=True)], SOURCE, EXPECTED).label == "timeout"
    invalid = sample()
    invalid.report = None
    assert validate([invalid] * 3, SOURCE, EXPECTED).label == "review"
    invalid.report = {"exitcode": 1, "tests": []}
    assert validate([invalid] * 3, SOURCE, EXPECTED).label == "review"


def test_verification_can_be_disabled_and_timeout_stops_repeats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def timed_out(folder: Path, timeout: int) -> Execution:
        calls.append(folder)
        return sample(timeout=True)

    monkeypatch.setattr("bughunter.sandbox.validator.run_test", timed_out)
    assert verify({}, SOURCE, EXPECTED, verification=False).label == "unverified"
    assert not calls
    assert verify({}, SOURCE, EXPECTED).label == "timeout"
    assert len(calls) == 1
    assert not calls[0].exists()
