"""Run a reproducible grid on blind, sandbox-tested mutants and clean controls."""

from itertools import product
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PositiveInt, model_validator

from bughunter import agents
from bughunter.analysis import risk
from bughunter.analysis.python import Project, analyze, analyze_files
from bughunter.analysis.results import Observation, Row, export, summarize
from bughunter.config import ExperimentSettings, Grounding, Settings
from bughunter.graph import run_graph
from bughunter.hunt import record_trial
from bughunter.llm import BudgetExceeded, LLMClient, LLMProviderError, StructuredOutputError
from bughunter.llm.budget import BudgetSnapshot
from bughunter.logging import RunLog, revision
from bughunter.loop import Trial
from bughunter.mutation_runner import SuiteError, docker_suite
from bughunter.mutations import Case, Manifest, candidates, case_files, run_mutations
from bughunter.sandbox.runner import SandboxError
from bughunter.sandbox.validator import verify
from bughunter.state import HuntState


class Grid(BaseModel):
    model_config = ConfigDict(extra="forbid")
    repo: Path
    manifest: Path | None = None
    grounding: list[Grounding] = Field(min_length=1)
    verification: list[bool] = Field(min_length=1)
    selection: list[Literal["risk_ranked", "random"]] = Field(min_length=1)
    skeptic: list[bool] = Field(default=[False], min_length=1)
    repeats: PositiveInt = 1
    seed: int = 7
    top_k: PositiveInt = 20
    bootstrap_samples: Annotated[int, Field(ge=100, le=10000)] = 1000

    @model_validator(mode="after")
    def unique(self) -> Self:
        for values in (self.grounding, self.verification, self.selection, self.skeptic):
            if len(set(values)) != len(values):
                raise ValueError("Duplicate experiment options.")
        return self

    def arms(self) -> list[ExperimentSettings]:
        return [
            ExperimentSettings(
                grounding=g, verification=v, target_selection=s, skeptic=k, seed=self.seed + r
            )
            for r in range(self.repeats)
            for g, v, s, k in product(
                self.grounding, self.verification, self.selection, self.skeptic
            )
        ]


def load_grid(path: Path) -> Grid:
    grid = Grid.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    grid.repo = path.parent / grid.repo
    if grid.manifest:
        grid.manifest = path.parent / grid.manifest
    return grid


class Evaluation(BaseModel):
    run_id: str
    status: Literal["complete", "interrupted", "budget_exceeded"] = "complete"
    reason: str | None = None
    completed_cases: int
    rows: list[Row]
    budget: BudgetSnapshot


def pairs(project: Project, manifest: Manifest) -> dict[str, list[Case]]:
    """Use one caught mutation per distinct function, plus its original as a control."""
    if project.digest() != manifest.source_sha256:
        raise ValueError("Manifest does not match the project's source fingerprint.")
    valid = {
        (c.function_id, c.mutation.model_dump_json()) for c in candidates(project) if c.mutation
    }
    grouped: dict[str, list[Case]] = {}
    for case in manifest.cases:
        if case.mutation is None:
            continue
        if (
            not case.killing_tests
            or (case.function_id, case.mutation.model_dump_json()) not in valid
        ):
            raise ValueError("Expected a caught mutation from this project.")
        if any(test.split("::", 1)[0] not in project.files for test in case.killing_tests):
            raise ValueError("Unknown held-out test file.")
        grouped.setdefault(
            case.function_id,
            [
                case,
                Case(function_id=case.function_id, mutation=None, killing_tests=case.killing_tests),
            ],
        )
    return grouped


def assess(
    trial: Trial, state: HuntState, case: Case, arm: ExperimentSettings, repeat: int
) -> Observation:
    """Independently grade the exact claim. Never show the original answer to the agent."""
    assert trial.reference
    label = state.verdict.label if state.verdict else "no_hypothesis"
    positive = label in ("likely_bug", "unverified")
    correct = False
    fixed = False
    reason: str | None = None
    if not positive:
        if case.mutation or label not in {"no_hypothesis", "refuted", "rejected"}:
            reason = label
    elif case.mutation is None:
        reason = "wrong_intent"
    else:
        assert state.hypothesis
        claim = state.hypothesis
        expected = agents.expected_check(claim)
        module, _, name = claim.function.rpartition(".")
        source = f"from {module} import {name}\n\ndef test_claim():\n    assert {expected}\n"
        # A blind scorer may run after an unverified arm. It cannot change that arm's output.
        remaining = trial.client.budget.time_remaining
        original = verify(trial.reference.files, source, expected, remaining=remaining)
        if original.label != "refuted":
            reason = "wrong_intent" if original.label == "likely_bug" else original.label
        elif arm.verification:
            correct = True
            fixed = bool(state.checks and state.checks[-1].passed)
            if not fixed:
                reason = "fix_failed"
        else:
            changed = verify(trial.project.files, source, expected, remaining=remaining)
            correct = changed.label == "likely_bug"
            if not correct:
                reason = "equivalent_behavior" if changed.label == "refuted" else changed.label
    return Observation(
        arm=arm,
        repeat=repeat,
        function_id=case.function_id,
        truth="mutant" if case.mutation else "control",
        label=label,
        positive=positive,
        correct=correct,
        fixed=fixed,
        reason=reason,
        cost_usd=trial.client.budget.snapshot().cost_usd - state.before.cost_usd,
    )


async def _trials(
    log: RunLog,
    grid: Grid,
    project: Project,
    manifest: Manifest,
    settings: Settings,
    client: LLMClient,
    observations: list[Observation],
) -> None:
    paired = pairs(project, manifest)
    choices = [f for f in project.functions if f.function_id in paired and risk.eligible(f)]
    if not choices:
        raise SuiteError("No eligible functions with a caught mutation.")
    risks = (
        risk.rank(project, grid.repo, min(30, max(1, int(client.budget.time_remaining()))))
        if ("risk_ranked" in grid.selection)
        else {}
    )
    log.record("scores", {key: r.model_dump(mode="json") for key, r in risks.items()})
    async with AsyncSqliteSaver.from_conn_string(str(log.directory / "steps.sqlite3")) as saver:
        for index, arm in enumerate(grid.arms()):
            selected = risk.select(choices, arm, risks, grid.top_k)
            repeat = arm.seed - grid.seed
            flags: dict[str, JsonValue] = {
                "arm": arm.model_dump(mode="json"),
                "repeat": repeat,
                "functions": [f.function_id for f in selected],
            }
            log.record("arm", flags)
            client.cache_namespace = "eval/" + arm.model_dump_json()
            for target in selected:
                for case in paired[target.function_id]:
                    client.budget.time_remaining()
                    visible = analyze_files(case_files(project, case))
                    fn = next(f for f in visible.functions if f.function_id == case.function_id)
                    trial = Trial(visible, fn, arm, client, reference=project)
                    ident = f"{index}/{len(observations)}"
                    state = await run_graph(
                        trial, saver, log, settings, False, None, thread_id=ident
                    )
                    record_trial(trial, state, log)
                    result = assess(trial, state, case, arm, repeat)
                    observations.append(result)
                    log.record("case", result.model_dump(mode="json"))
                    client.budget.save()


async def evaluate(
    grid: Grid, settings: Settings, client: LLMClient, root: Path = Path(".bughunter")
) -> Evaluation:
    project = analyze(grid.repo)
    log = RunLog(
        "eval",
        root=root,
        settings=settings,
        prompts=agents.PROMPTS,
        flags={"grid": grid.model_dump(mode="json"), "source_sha256": project.digest()},
    )
    observations: list[Observation] = []
    client.budget.track(log.directory / "budget.json")
    status: Literal["complete", "interrupted", "budget_exceeded"] = "complete"
    reason = None
    namespace = client.cache_namespace
    try:
        if grid.manifest:
            manifest = Manifest.model_validate_json(grid.manifest.read_bytes())
        else:

            def suite(folder: Path) -> dict[str, str]:
                client.budget.time_remaining()
                result = docker_suite(folder)
                client.budget.time_remaining()
                return result

            manifest = run_mutations(
                project, grid.repo.name, revision(grid.repo), grid.seed, suite, controls=0
            )
        (log.directory / "manifest.json").write_text(
            manifest.model_dump_json(indent=2), encoding="utf-8"
        )
        await _trials(log, grid, project, manifest, settings, client, observations)
    except BudgetExceeded as error:
        status, reason = "budget_exceeded", str(error)
    except (SandboxError, SuiteError, StructuredOutputError, LLMProviderError) as error:
        status, reason = "interrupted", str(error)
    finally:
        client.cache_namespace = namespace
        client.budget.save()
    rows = summarize(observations, grid.seed, grid.bootstrap_samples)
    result = Evaluation(
        run_id=log.run_id,
        status=status,
        reason=reason,
        completed_cases=len(observations),
        rows=rows,
        budget=client.budget.snapshot(),
    )
    log.record("result", result.model_dump(mode="json"))
    (log.directory / "report.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    export(log.directory, rows, status, reason, settings.llm.model)
    return result
