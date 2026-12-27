"""One Python discovery loop. The graph reuses these steps and routing decisions."""

from dataclasses import dataclass

from bughunter import agents
from bughunter.analysis.python import Function, Project
from bughunter.config import ExperimentSettings
from bughunter.llm import LLMClient
from bughunter.sandbox.validator import Verdict, verify
from bughunter.state import HuntState


@dataclass
class Trial:
    project: Project
    target: Function
    experiment: ExperimentSettings
    client: LLMClient
    # Evaluation can compare repairs to the original suite without revealing it to the model.
    reference: Project | None = None

    async def propose(self, state: HuntState) -> HuntState:
        self.client.budget.time_remaining()
        state.hypothesis = await agents.hypothesize(
            self.client, self.project, self.target, self.experiment.grounding
        )
        if state.hypothesis and not self.experiment.verification:
            state.verdict = Verdict(label="unverified", reason="Verification disabled.", runs=[])
        return state

    async def critique(self, state: HuntState) -> HuntState:
        self.client.budget.time_remaining()
        assert state.hypothesis
        state.challenge = await agents.challenge(
            self.client, self.project, self.target, self.experiment.grounding, state.hypothesis
        )
        if state.challenge.reject:
            state.verdict = Verdict(label="rejected", reason="Rejected by skeptic.", runs=[])
        return state

    async def write(self, state: HuntState) -> HuntState:
        self.client.budget.time_remaining()
        assert state.hypothesis
        expected = agents.expected_check(state.hypothesis)
        state.attempt += 1
        feedback = state.verdict.reason if state.verdict else ""
        state.source = await agents.write_test(
            self.client, state.hypothesis, expected, state.attempt, feedback
        )
        return state

    def check(self, state: HuntState) -> HuntState:
        self.client.budget.time_remaining()
        assert state.hypothesis and state.source
        expected = agents.expected_check(state.hypothesis)
        if not agents.test_matches(state.source, state.hypothesis, expected):
            state.verdict = Verdict(
                label="broken_test",
                reason="Use only the exact import and assertion requested.",
                runs=[],
            )
        else:
            state.verdict = verify(
                self.project.files,
                state.source,
                expected,
                remaining=self.client.budget.time_remaining,
            )
        return state


def needs_test(state: HuntState) -> bool:
    if state.hypothesis is None:
        return False
    return state.verdict is None or state.verdict.should_rewrite(state.attempt - 1)


async def run_plain(trial: Trial) -> HuntState:
    """Reference implementation for checking graph behavior without checkpoint storage."""
    state = await trial.propose(HuntState(before=trial.client.budget.snapshot()))
    if trial.experiment.skeptic and state.hypothesis:
        state = await trial.critique(state)
    while needs_test(state):
        state = trial.check(await trial.write(state))
    return state
