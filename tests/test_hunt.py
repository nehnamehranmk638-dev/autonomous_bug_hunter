import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from bughunter.analysis.python import analyze
from bughunter.cli import app
from bughunter.config import Settings
from bughunter.hunt import Summary, hunt
from bughunter.llm import client_for
from bughunter.loop import Trial, run_plain
from bughunter.regression import Regression
from bughunter.sandbox.runner import SandboxError
from bughunter.sandbox.validator import Verdict

DEMO = Path(__file__).resolve().parents[1] / "examples/tickets"
FUNCTION = "tickets.group_discount"
CLAIM = {
    "hypothesis": {
        "function": FUNCTION,
        "suspected_bug": "ten excluded",
        "category": "boundary",
        "trigger_input": "10",
        "expected_behavior": "True",
        "expected_behavior_source": "docstring",
        "reasoning": "ten or more includes ten",
        "confidence": 0.95,
    }
}
TEST = {
    "source": "from tickets import group_discount\n"
    "def test_case():\n    assert group_discount(10) is True\n"
}


def settings_for(root: Path, **options: Any) -> Settings:
    return Settings(
        _env_file=None, llm={"model": "fixture"}, cache_path=root / "cache.db", **options
    )


def transport(replies: list[dict[str, Any]]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        response = replies.pop(0)
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps(response)},
                "prompt_eval_count": 12,
                "eval_count": 5,
            },
        )

    return httpx.MockTransport(respond)


def run(
    root: Path, replies: list[dict[str, Any]], *, resume: str | None = None, **options: Any
) -> Summary:
    async def execute() -> Summary:
        settings = settings_for(root, **options)
        async with httpx.AsyncClient(transport=transport(replies)) as http:
            return await hunt(
                analyze(DEMO),
                settings,
                client_for(settings, http),
                function=FUNCTION,
                root=root,
                resume=resume,
            )

    return asyncio.run(execute())


def test_plain_and_graph_retry_bad_code_before_sandbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def check(files: dict[str, str], source: str, expected: str, **kwargs: Any) -> Verdict:
        assert "tickets.py" in files
        assert source == TEST["source"]
        assert expected == "group_discount(10) is True"
        return Verdict(label="refuted", reason="passed", runs=[])

    monkeypatch.setattr("bughunter.loop.verify", check)
    replies: list[dict[str, Any]] = [CLAIM, {"source": "wrong.py"}, TEST]

    async def plain() -> str:
        settings = settings_for(tmp_path / "reference")
        project = analyze(DEMO)
        async with httpx.AsyncClient(transport=transport(replies.copy())) as http:
            result = await run_plain(
                Trial(
                    project, project.functions[-1], settings.experiment, client_for(settings, http)
                )
            )
            assert result.verdict and result.attempt == 2
            return result.verdict.label

    label = asyncio.run(plain())
    summary = run(tmp_path, replies)
    assert summary.status == "complete"
    assert list(summary.results.values()) == [label]
    assert summary.budget.calls == 3
    assert summary.confirmed == 0
    directory = tmp_path / "runs" / summary.run_id
    assert (directory / "report.md").exists()
    assert Summary.model_validate_json((directory / "report.json").read_bytes()) == summary


def test_retry_limit_is_three_rewrites(tmp_path: Path) -> None:
    summary = run(tmp_path, [CLAIM] + [{"source": "invalid"}] * 4)
    assert summary.budget.calls == 5
    assert list(summary.results.values()) == ["broken_test"]


def test_retry_after_sandbox_and_stop_on_flaky(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outcomes = iter(
        [
            Verdict(label="broken_test", reason="Bad import", runs=[]),
            Verdict(label="flaky", reason="Results changed", runs=[]),
        ]
    )
    monkeypatch.setattr("bughunter.loop.verify", lambda *args, **kwargs: next(outcomes))
    report = run(tmp_path, [CLAIM, TEST, TEST])
    assert report.results == {"tickets.py::group_discount": "flaky"}
    assert report.budget.calls == 3 and report.confirmed == 0


def test_multiple_targets_share_a_single_budget(tmp_path: Path) -> None:
    async def execute() -> Summary:
        settings = settings_for(tmp_path, budget={"max_calls": 2})
        replies = [{"hypothesis": None}, {"hypothesis": None}]
        async with httpx.AsyncClient(transport=transport(list(replies))) as http:
            return await hunt(analyze(DEMO), settings, client_for(settings, http), root=tmp_path)

    report = asyncio.run(execute())
    assert report.status == "budget_exceeded"
    assert report.functions_scanned == report.budget.calls == 2


def test_skeptic_rejects_before_test_and_records_decision(tmp_path: Path) -> None:
    report = run(
        tmp_path, [CLAIM, {"reject": True, "reason": "unsupported"}], experiment={"skeptic": True}
    )
    assert report.results == {"tickets.py::group_discount": "rejected"}
    assert report.budget.calls == 2 and report.confirmed == 0
    lines = (
        (tmp_path / "runs" / report.run_id / "events.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    case = next(
        json.loads(line)["payload"] for line in lines if json.loads(line)["kind"] == "hypothesis"
    )
    assert case["generated_test"] is None
    assert case["sandbox_result"]["skeptic"]["reason"] == "unsupported"


def test_skeptic_cannot_confirm_a_claim_on_its_own(tmp_path: Path) -> None:
    report = run(
        tmp_path,
        [CLAIM, {"reject": False, "reason": "plausible"}],
        experiment={"skeptic": True, "verification": False},
    )
    assert report.results == {"tickets.py::group_discount": "unverified"}
    assert report.confirmed == 0 and report.budget.calls == 2


def test_verification_disabled_and_no_claim_skip_test_writing(tmp_path: Path) -> None:
    unchecked = run(tmp_path, [CLAIM], experiment={"verification": False})
    assert list(unchecked.results.values()) == ["unverified"]
    assert unchecked.confirmed == 0 and unchecked.budget.calls == 1
    empty = run(tmp_path / "second", [{"hypothesis": None}])
    assert empty.hypotheses == 0 and empty.status == "complete"


def test_budget_and_disallowed_grounding_stop_cleanly(tmp_path: Path) -> None:
    limited = run(tmp_path, [CLAIM], budget={"max_calls": 1})
    assert limited.status == "budget_exceeded" and limited.budget.calls == 1
    wrong = run(tmp_path / "second", [CLAIM], experiment={"grounding": "none"})
    assert wrong.status == "interrupted" and wrong.confirmed == 0


def test_resume_reuses_pending_test_and_does_not_duplicate_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(*args: Any, **kwargs: Any) -> Verdict:
        raise SandboxError("Docker unavailable")

    monkeypatch.setattr("bughunter.loop.verify", unavailable)
    first = run(tmp_path, [CLAIM, TEST])
    assert first.status == "interrupted"
    (tmp_path / "cache.db").unlink()
    monkeypatch.setattr(
        "bughunter.loop.verify",
        lambda *args, **kwargs: Verdict(label="timeout", reason="slow", runs=[]),
    )
    resumed = run(tmp_path, [], resume=first.run_id)
    assert resumed.status == "complete" and resumed.budget.calls == 2
    assert resumed.results == {"tickets.py::group_discount": "timeout"}
    again = run(tmp_path, [], resume=first.run_id)
    assert again.results == resumed.results
    events = (tmp_path / "runs" / first.run_id / "events.jsonl").read_text(encoding="utf-8")
    assert events.count('"kind": "hypothesis"') == 1
    with pytest.raises(ValueError, match="Resume requires"):
        run(tmp_path, [], resume=first.run_id, experiment={"verification": False})


def test_run_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "fixture")
    original = httpx.AsyncClient
    monkeypatch.setattr(
        "bughunter.cli.httpx.AsyncClient", lambda: original(transport=transport([CLAIM]))
    )
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(DEMO),
            "--function",
            FUNCTION,
            "--no-verify",
            "--grounding",
            "docstring",
            "--budget-usd",
            "0",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.exception
    assert json.loads(result.stdout)["results"]["tickets.py::group_discount"] == "unverified"


def recorded_responses() -> list[dict[str, Any]]:
    """Replay the local Mistral demo without depending on an online model in CI."""
    fixture = Path(__file__).parent / "fixtures/discount.json"
    replies: list[dict[str, Any]] = json.loads(fixture.read_text(encoding="utf-8"))
    return replies


def test_recorded_boolean_comparison_requires_a_real_boolean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def check(files: dict[str, str], source: str, expected: str, **kwargs: Any) -> Verdict:
        assert "assert group_discount(10) is True" in source
        assert expected == "group_discount(10) is True"
        return Verdict(label="refuted", reason="passed", runs=[])

    monkeypatch.setattr("bughunter.loop.verify", check)
    report = run(tmp_path, recorded_responses())
    assert report.results == {"tickets.py::group_discount": "refuted"}


FIX = {"remove": "return count > 10", "add": "return count >= 10"}
TARGET = "tickets.py::group_discount"


@pytest.fixture
def reproduced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "bughunter.loop.verify",
        lambda *args, **kwargs: Verdict(label="likely_bug", reason="failed", runs=[]),
    )
    monkeypatch.setattr("bughunter.regression.baseline", lambda *args: {"test_old": "passed"})


def test_retry_then_dry_run_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reproduced: None
) -> None:
    def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Dry runs must stay local")

    monkeypatch.setattr("bughunter.pulls.Github", unexpected)

    def check(files: dict[str, str], source: str, before: dict[str, str], *args: Any) -> Regression:
        assert source == TEST["source"]
        if "count >= 10" not in files["tickets.py"]:
            return Regression(feedback="New test failed")
        return Regression(passed=True, candidate_passed=True, outcomes=before)

    monkeypatch.setattr("bughunter.regression.check", check)
    replies: list[dict[str, Any]] = [
        CLAIM,
        TEST,
        {"remove": "wrong", "add": "return 1"},
        {**FIX, "add": "return False"},
        FIX,
    ]
    report = run(tmp_path, replies)
    assert report.budget.calls == 5 and report.fixed == 1
    assert report.publications == {TARGET: "dry_run"}
    review = tmp_path / "runs" / report.run_id / report.previews[TARGET]
    assert "return count >= 10" in review.read_text(encoding="utf-8")
    assert (review.parent / "fix.diff").is_file()
    assert len(list(review.parent.glob("test_*.py"))) == 1
    assert "return count > 10" in (DEMO / "tickets.py").read_text(encoding="utf-8")
    resumed = run(tmp_path, [], resume=report.run_id)
    assert resumed.fixed == 1 and resumed.previews == report.previews


def test_stops_after_three_rejected_repairs(tmp_path: Path, reproduced: None) -> None:
    replies: list[dict[str, Any]] = [CLAIM, TEST]
    report = run(tmp_path, replies + [{"remove": "wrong", "add": "return 42"}] * 3)
    assert report.status == "complete" and report.budget.calls == 5
    assert report.confirmed == 1 and report.fixed == 0 and not report.previews
    assert report.repairs == {TARGET: "bug confirmed, fix failed"}


def test_resume_after_repair_before_regression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reproduced: None
) -> None:
    def unavailable(*args: Any) -> None:
        raise SandboxError("Docker unavailable")

    monkeypatch.setattr("bughunter.regression.check", unavailable)
    first = run(tmp_path, [CLAIM, TEST, FIX])
    assert first.status == "interrupted"
    (tmp_path / "cache.db").unlink()
    monkeypatch.setattr(
        "bughunter.regression.check",
        lambda *args: Regression(
            passed=True, candidate_passed=True, outcomes={"test_old": "passed"}
        ),
    )
    report = run(tmp_path, [], resume=first.run_id)
    assert report.fixed == 1 and report.budget.calls == 3


def test_publish_requires_explicit_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "fixture")
    result = CliRunner().invoke(app, ["run", str(DEMO), "--publish", "--fork", "me/demo"])
    assert result.exit_code == 2 and "BUGHUNTER_GITHUB_TOKEN" in result.output


@pytest.mark.skipif(os.getenv("BUGHUNTER_TEST_DOCKER") != "1", reason="requires sandbox image")
def test_graph_with_live_docker(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures/repair.json"
    summary = run(tmp_path, recorded_responses() + json.loads(fixture.read_text(encoding="utf-8")))
    assert summary.confirmed == 1 and summary.status == "complete", summary
    log = tmp_path / "runs" / summary.run_id / "events.jsonl"
    events = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    record = next(e["payload"] for e in events if e["kind"] == "hypothesis")
    assert record["validator_label"] == "likely_bug"
    assert len(record["sandbox_result"]["runs"]) == 3
    assert summary.fixed == 1 and summary.publications[TARGET] == "dry_run"
    result = record["regression_result"]
    assert len(result["baseline"]) == 4
    assert result["attempts"][-1]["candidate_passed"]
    assert result["baseline"] == result["attempts"][-1]["outcomes"]
    assert "return count >= 10" in record["fix_diff"]
    assert (log.parent / summary.previews[TARGET]).is_file()
