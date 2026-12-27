"""Run selected targets serially with one shared budget and durable results."""

import random
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, JsonValue

from bughunter.agents import PROMPTS
from bughunter.analysis.python import Function, Project
from bughunter.config import Settings
from bughunter.graph import run_graph
from bughunter.llm import BudgetExceeded, LLMClient, LLMProviderError, StructuredOutputError
from bughunter.llm.budget import BudgetSnapshot
from bughunter.logging import HypothesisRecord, RunLog
from bughunter.loop import Trial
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


def targets(
    project: Project, settings: Settings, top_k: int, function: str | None
) -> list[Function]:
    choices = [
        f
        for f in project.functions
        if "." not in f.function_id.split("::", 1)[1]
        and not f.signature.startswith("async ")
        and all(part.isidentifier() for part in f.qualified_name.split("."))
        and (function is None or f.qualified_name == function)
    ]
    if not choices:
        raise ValueError("No matching top-level synchronous function.")
    if settings.experiment.target_selection == "random":
        random.Random(settings.experiment.seed).shuffle(choices)
    return choices[:top_k]


def _record(trial: Trial, state: HuntState, log: RunLog) -> None:
    if state.hypothesis is None:
        log.record("no_hypothesis", {"function_id": trial.target.function_id})
        return
    assert state.verdict
    now = trial.client.budget.snapshot()
    evidence = {
        "reason": state.verdict.reason,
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
) -> Summary:
    selected = targets(project, settings, top_k, function)
    flags: dict[str, JsonValue] = {
        "source_sha256": project.digest(),
        "top_k": top_k,
        "function": function,
        "targets": [f.function_id for f in selected],
        "selection": "random"
        if settings.experiment.target_selection == "random"
        else "source_order",
    }
    log = RunLog("run", root=root, settings=settings, flags=flags, prompts=PROMPTS, resume=resume)
    # An exclusive transaction is released automatically if the process crashes.
    with closing(sqlite3.connect(log.directory / "lock.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError:
            raise ValueError("This run is already active or its lock is unavailable.") from None
        return await _continue_run(log, project, selected, settings, client)


async def _continue_run(
    log: RunLog, project: Project, selected: list[Function], settings: Settings, client: LLMClient
) -> Summary:
    client.budget.track(log.directory / "budget.json")
    results = {str(e["function_id"]): str(e["validator_label"]) for e in log.events("hypothesis")}
    results.update({str(e["function_id"]): "no_hypothesis" for e in log.events("no_hypothesis")})
    status: Literal["complete", "budget_exceeded", "interrupted"] = "complete"
    reason = None
    try:
        async with AsyncSqliteSaver.from_conn_string(str(log.directory / "steps.sqlite3")) as saver:
            for target in selected:
                if target.function_id in results:
                    continue
                client.budget.time_remaining()
                trial = Trial(project, target, settings.experiment, client)
                state = await run_graph(trial, saver)
                client.budget.save()
                _record(trial, state, log)
                results[target.function_id] = (
                    state.verdict.label if state.verdict else "no_hypothesis"
                )
    except BudgetExceeded as error:
        status, reason = "budget_exceeded", str(error)
    except (LLMProviderError, StructuredOutputError, SandboxError) as error:
        status, reason = "interrupted", str(error)
    client.budget.save()
    budget = client.budget.snapshot()
    confirmed = list(results.values()).count("likely_bug")
    summary = Summary(
        run_id=log.run_id,
        status=status,
        reason=reason,
        functions_scanned=len(results),
        hypotheses=sum(label != "no_hypothesis" for label in results.values()),
        confirmed=confirmed,
        cost_per_confirmed_bug=budget.cost_usd / confirmed if confirmed else None,
        budget=budget,
        results=results,
    )
    log.record("result", summary.model_dump(mode="json"))
    _report(log, summary)
    return summary
