"""Serializable state for one target in the discovery loop."""

from pydantic import BaseModel, Field

from bughunter.agents import Challenge, Hypothesis
from bughunter.llm.budget import BudgetSnapshot
from bughunter.regression import Regression
from bughunter.sandbox.validator import Verdict


class HuntState(BaseModel):
    before: BudgetSnapshot
    hypothesis: Hypothesis | None = None
    challenge: Challenge | None = None
    source: str | None = None
    attempt: int = 0
    verdict: Verdict | None = None
    baseline: dict[str, str] | None = None
    diff: str | None = None
    checks: list[Regression] = Field(default_factory=list)
    preview: str | None = None
    publication: str | None = None
