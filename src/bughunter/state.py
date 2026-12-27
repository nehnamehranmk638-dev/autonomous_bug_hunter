"""Serializable state for one target in the discovery loop."""

from pydantic import BaseModel

from bughunter.agents import Hypothesis
from bughunter.llm.budget import BudgetSnapshot
from bughunter.sandbox.validator import Verdict


class HuntState(BaseModel):
    before: BudgetSnapshot
    hypothesis: Hypothesis | None = None
    source: str | None = None
    attempt: int = 0
    verdict: Verdict | None = None
