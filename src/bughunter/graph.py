"""Checkpoint a separate discovery loop for each selected function."""

from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from bughunter.loop import Trial, needs_test
from bughunter.state import HuntState


async def run_graph(trial: Trial, saver: AsyncSqliteSaver) -> HuntState:
    """Resume the pending step or return the saved outcome of a finished target."""
    budget = trial.client.budget

    async def propose(state: HuntState) -> dict[str, Any]:
        return (await trial.propose(state)).model_dump(mode="json")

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
        return "write_test" if needs_test(state) else END

    builder = StateGraph(HuntState)
    builder.add_node("hypothesize", propose)
    builder.add_node("write_test", write)
    builder.add_node("validate", validate)
    builder.add_edge(START, "hypothesize")
    builder.add_conditional_edges("hypothesize", route)
    builder.add_edge("write_test", "validate")
    builder.add_conditional_edges("validate", route)
    graph = builder.compile(checkpointer=saver)
    config: RunnableConfig = {"configurable": {"thread_id": trial.target.function_id}}
    saved = await graph.aget_state(config)
    if saved.values and not saved.next:
        return HuntState.model_validate(saved.values)
    initial = None if saved.next else HuntState(before=budget.snapshot())
    result = await graph.ainvoke(initial, config, durability="sync")
    return HuntState.model_validate(result)
