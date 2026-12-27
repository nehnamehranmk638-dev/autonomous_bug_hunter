"""Run selected targets serially with one shared budget and durable results."""

import sqlite3
from collections.abc import Callable
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, JsonValue

from bughunter.agents import PROMPTS
from bughunter.analysis import risk
from bughunter.analysis.python import Function, Project
from bughunter.config import Settings
from bughunter.graph import run_graph
from bughunter.llm import BudgetExceeded, LLMClient, LLMProviderError, StructuredOutputError
from bughunter.llm.budget import BudgetSnapshot
from bughunter.logging import HypothesisRecord, RunLog
from bughunter.loop import Trial
from bughunter.pulls import PublishError
from bughunter.sandbox.runner import SandboxError
from bughunter.state import HuntState


class Summary(BaseModel):
    run_id: str
    status: Literal["complete", "budget_exceeded", "interrupted"]
    reason: str | None = None
    functions_scanned: int
    hypotheses: int
    confirmed: int
    fixed: int = 0
    cost_per_confirmed_bug: Decimal | None
    budget: BudgetSnapshot
    results: dict[str, str]
    repairs: dict[str, str]
    previews: dict[str, str]
    publications: dict[str, str]


def record_trial(trial: Trial, state: HuntState, log: RunLog) -> None:
    if state.hypothesis is None:
        log.record("no_hypothesis", {"function_id": trial.target.function_id})
        return
    assert state.verdict
    now = trial.client.budget.snapshot()
    evidence = {
        "reason": state.verdict.reason,
        "actual": state.verdict.actual,
        "skeptic": state.challenge.model_dump(mode="json") if state.challenge else None,
        "attempts": state.attempt,
        "runs": [
            run.model_dump(mode="json", exclude={"stdout", "stderr", "report"})
            for run in state.verdict.runs
        ],
    }
    log.hypothesis(
        HypothesisRecord(
            function_id=trial.target.function_id,
            grounding=trial.experiment.grounding,
            hypothesis=state.hypothesis.model_dump(mode="json"),
            generated_test=state.source,
            sandbox_result=evidence,
            validator_label=state.verdict.label,
            fix_diff=state.diff,
            regression_result={
                "status": "verified" if state.checks[-1].passed else "bug confirmed, fix failed",
                "baseline": state.baseline,
                "attempts": [check.model_dump(mode="json") for check in state.checks],
                "preview": state.preview,
                "publication": state.publication,
            }
            if state.checks
            else None,
            tokens=now.tokens - state.before.tokens,
            cost_usd=now.cost_usd - state.before.cost_usd,
            latency_seconds=max(0.0, now.elapsed_seconds - state.before.elapsed_seconds),
        )
    )


def _report(log: RunLog, summary: Summary) -> None:
    lines = [
        f"# Bug Hunter run {summary.run_id}",
        "",
        f"Status — {summary.status}",
        "",
        f"Scanned {summary.functions_scanned} functions. Examined {summary.hypotheses} "
        f"hypotheses. Reproduced {summary.confirmed} likely bugs. Fixed {summary.fixed}.",
        "",
        f"Used {summary.budget.tokens} tokens across {summary.budget.calls} calls "
        f"in {summary.budget.elapsed_seconds:.2f} seconds. Cost USD {summary.budget.cost_usd}.",
        "",
    ]
    if summary.reason:
        lines.extend([summary.reason, ""])
    if summary.cost_per_confirmed_bug is not None:
        lines.extend([f"Cost per reproduced bug in USD — {summary.cost_per_confirmed_bug}", ""])
    lines.extend(f"- {name} — {label}" for name, label in summary.results.items())
    for name, result in summary.repairs.items():
        lines.append(f"- {name} — repair {result}")
        if name in summary.previews:
            lines.append(f"  - [Review proposed changes]({summary.previews[name]})")
            lines.append(f"  - Publication — {summary.publications[name]}")
    for filename, text in (
        ("report.md", "\n".join(lines) + "\n"),
        ("report.json", summary.model_dump_json(indent=2)),
    ):
        temp = log.directory / (filename + ".tmp")
        temp.write_text(text, encoding="utf-8")
        temp.replace(log.directory / filename)


async def hunt(
    project: Project,
    settings: Settings,
    client: LLMClient,
    *,
    top_k: int = 3,
    function: str | None = None,
    resume: str | None = None,
    root: Path = Path(".bughunter"),
    repo: Path | None = None,
    publish: bool = False,
    approve: Callable[[str], bool] | None = None,
) -> Summary:
    if publish and not (
        settings.github_token and settings.pull.fork and settings.experiment.verification
    ):
        raise ValueError("--publish requires verification, --fork and BUGHUNTER_GITHUB_TOKEN.")
    choices = [
        f
        for f in project.functions
        if risk.eligible(f) and (function is None or f.qualified_name == function)
    ]
    if not choices:
        raise ValueError("No matching top-level synchronous function.")
    flags: dict[str, JsonValue] = {
        "source_sha256": project.digest(),
        "publish": publish,
        "top_k": top_k,
        "function": function,
        "selection": settings.experiment.target_selection,
    }
    log = RunLog("run", root=root, settings=settings, flags=flags, prompts=PROMPTS, resume=resume)
    # An exclusive transaction is released automatically if the process crashes.
    with closing(sqlite3.connect(log.directory / "lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise ValueError("This run is already active or its lock is unavailable.") from None
        return await _continue_run(
            log, project, choices, settings, client, publish, approve, repo, top_k
        )


async def _continue_run(
    log: RunLog,
    project: Project,
    choices: list[Function],
    settings: Settings,
    client: LLMClient,
    publish: bool,
    approve: Callable[[str], bool] | None,
    repo: Path | None,
    top_k: int,
) -> Summary:
    client.budget.track(log.directory / "budget.json")
    results = {str(e["function_id"]): str(e["validator_label"]) for e in log.events("hypothesis")}
    results.update({str(e["function_id"]): "no_hypothesis" for e in log.events("no_hypothesis")})
    status: Literal["complete", "budget_exceeded", "interrupted"] = "complete"
    reason = None
    try:
        saved = log.events("selection")
        if saved:
            by_id = {f.function_id: f for f in choices}
            ids = saved[0]["targets"]
            assert isinstance(ids, list)
            selected = [by_id[str(key)] for key in ids]
        else:
            risks = {}
            if settings.experiment.target_selection == "risk_ranked" and len(choices) > 1:
                risks = risk.rank(
                    project, repo, min(30, max(1, int(client.budget.time_remaining())))
                )
            selected = risk.select(choices, settings.experiment, risks, top_k)
            log.record(
                "selection",
                {
                    "targets": [f.function_id for f in selected],
                    "scores": {key: item.model_dump(mode="json") for key, item in risks.items()},
                },
            )
        async with AsyncSqliteSaver.from_conn_string(str(log.directory / "steps.sqlite3")) as saver:
            for target in selected:
                if target.function_id in results:
                    continue
                client.budget.time_remaining()
                trial = Trial(project, target, settings.experiment, client)
                state = await run_graph(trial, saver, log, settings, publish, approve)
                client.budget.save()
                record_trial(trial, state, log)
                results[target.function_id] = (
                    state.verdict.label if state.verdict else "no_hypothesis"
                )
    except BudgetExceeded as error:
        status, reason = "budget_exceeded", str(error)
    except (LLMProviderError, StructuredOutputError, SandboxError, PublishError) as error:
        status, reason = "interrupted", str(error)
    client.budget.save()
    budget = client.budget.snapshot()
    confirmed = list(results.values()).count("likely_bug")
    repairs, previews, publications = {}, {}, {}
    for event in log.events("hypothesis"):
        key = str(event["function_id"])
        repair = event.get("regression_result")
        if isinstance(repair, dict):
            repairs[key] = str(repair["status"])
            if repair["preview"]:
                previews[key] = str(repair["preview"])
                publications[key] = str(repair["publication"])
    summary = Summary(
        run_id=log.run_id,
        status=status,
        reason=reason,
        functions_scanned=len(results),
        hypotheses=sum(label != "no_hypothesis" for label in results.values()),
        confirmed=confirmed,
        fixed=list(repairs.values()).count("verified"),
        repairs=repairs,
        previews=previews,
        publications=publications,
        cost_per_confirmed_bug=budget.cost_usd / confirmed if confirmed else None,
        budget=budget,
        results=results,
    )
    log.record("result", summary.model_dump(mode="json"))
    _report(log, summary)
    return summary
