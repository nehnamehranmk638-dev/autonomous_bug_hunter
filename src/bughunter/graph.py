"""Checkpoint a separate discovery loop for each selected function."""

from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from bughunter import pulls, regression, repair
from bughunter.config import Settings
from bughunter.logging import RunLog
from bughunter.loop import Trial, needs_test
from bughunter.state import HuntState


async def run_graph(
    trial: Trial,
    saver: AsyncSqliteSaver,
    log: RunLog,
    settings: Settings,
    publish: bool,
    approve: Callable[[str], bool] | None,
    thread_id: str | None = None,
) -> HuntState:
    """Resume the pending step or return the saved outcome of a finished target."""
    budget = trial.client.budget

    async def propose(state: HuntState) -> dict[str, Any]:
        return (await trial.propose(state)).model_dump(mode="json")

    async def skeptic(state: HuntState) -> dict[str, Any]:
        return (await trial.critique(state)).model_dump(mode="json")

    async def write(state: HuntState) -> dict[str, Any]:
        return (await trial.write(state)).model_dump(mode="json")

    def validate(state: HuntState) -> dict[str, Any]:
        checked = trial.check(state)
        # Persist evidence summaries only. Test output may include private source and secrets.
        if checked.verdict:
            for run in checked.verdict.runs:
                run.stdout = ""
                run.stderr = ""
                run.report = None
        return checked.model_dump(mode="json")

    def route(state: HuntState) -> str:
        if trial.experiment.skeptic and state.hypothesis and state.challenge is None:
            return "skeptic"
        if state.verdict and state.verdict.label == "likely_bug":
            return "baseline"
        return "write_test" if needs_test(state) else END

    def baseline(state: HuntState) -> dict[str, Any]:
        budget.time_remaining()
        original = trial.reference or trial.project
        state.baseline = regression.baseline(original.files, budget.time_remaining)
        return state.model_dump(mode="json")

    async def fix(state: HuntState) -> dict[str, Any]:
        budget.time_remaining()
        assert state.source
        feedback = state.checks[-1].feedback if state.checks else ""
        if trial.reference and state.checks and state.checks[-1].candidate_passed:
            feedback = "A held-out regression check failed."
        if state.diff:
            feedback += "\nPrevious rejected diff:\n" + state.diff
        state.diff = await repair.suggest(
            trial.client, trial.target, state.source, len(state.checks) + 1, feedback
        )
        if log.redact(state.diff) != state.diff:
            state.diff = ""
        return state.model_dump(mode="json")

    def check_fix(state: HuntState) -> dict[str, Any]:
        budget.time_remaining()
        assert state.diff is not None and state.source and state.baseline
        files = (trial.reference or trial.project).files.copy()
        try:
            path = trial.target.path
            files[path] = repair.apply_patch(trial.project.files[path], trial.target, state.diff)
        except ValueError as error:
            outcome = regression.Regression(feedback=str(error))
        else:
            outcome = regression.check(files, state.source, state.baseline, budget.time_remaining)
        state.checks.append(outcome)
        return state.model_dump(mode="json")

    def after_check(state: HuntState) -> str:
        if state.checks[-1].passed:
            return END if trial.reference else "open_pr"
        return "fix" if len(state.checks) < 3 else END

    def open_pr(state: HuntState) -> dict[str, Any]:
        budget.time_remaining()
        pulls.review(
            state,
            trial.project,
            trial.target,
            log,
            settings,
            publish,
            approve,
            budget.time_remaining,
        )
        return state.model_dump(mode="json")

    builder = StateGraph(HuntState)
    builder.add_node("hypothesize", propose)
    builder.add_node("skeptic", skeptic)
    builder.add_conditional_edges("skeptic", route)
    builder.add_node("write_test", write)
    builder.add_node("validate", validate)
    builder.add_edge(START, "hypothesize")
    builder.add_conditional_edges("hypothesize", route)
    builder.add_edge("write_test", "validate")
    builder.add_conditional_edges("validate", route)
    builder.add_node("baseline", baseline)
    builder.add_node("fix", fix)
    builder.add_node("regression", check_fix)
    builder.add_node("open_pr", open_pr)
    builder.add_edge("baseline", "fix")
    builder.add_edge("fix", "regression")
    builder.add_conditional_edges("regression", after_check)
    builder.add_edge("open_pr", END)
    graph = builder.compile(checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": thread_id or trial.target.function_id}}
    saved = await graph.aget_state(config)
    if saved.values and not saved.next:
        return HuntState.model_validate(saved.values)
    initial = None if saved.next else HuntState(before=budget.snapshot())
    result = await graph.ainvoke(initial, config, durability="sync")
    return HuntState.model_validate(result)
