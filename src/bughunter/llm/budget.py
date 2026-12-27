"""Reserve usage before each request and reconcile it with provider totals."""

from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from bughunter.config import BudgetLimits, Pricing

LimitName = Literal["calls", "tokens", "usd", "seconds"]


class BudgetExceeded(RuntimeError):
    def __init__(self, limit: LimitName) -> None:
        self.limit = limit
        super().__init__(f"Run budget exhausted ({limit}).")


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True)

    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class BudgetSnapshot(BaseModel):
    calls: NonNegativeInt
    tokens: NonNegativeInt
    cost_usd: Decimal
    elapsed_seconds: float


class BudgetGuard:
    """Track one run on an event loop, including requests with unknown usage."""

    def __init__(
        self,
        limits: BudgetLimits,
        pricing: Pricing | None = None,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        self._limits = limits
        self._pricing = pricing
        self._clock = clock
        self._started_at = clock()
        self._calls = 0
        self._tokens = 0
        self._cost = Decimal(0)
        self._journal: Path | None = None

    def track(self, path: Path) -> None:
        """Restore charges, including unfinished requests, before resuming a run."""
        self._journal = path
        if path.exists():
            prior = BudgetSnapshot.model_validate_json(path.read_bytes())
            self._calls = prior.calls
            self._tokens = prior.tokens
            self._cost = prior.cost_usd
            self._started_at -= prior.elapsed_seconds
        self.save()

    def save(self) -> None:
        if self._journal is not None:
            temp = self._journal.with_suffix(".tmp")
            temp.write_text(self.snapshot().model_dump_json(), encoding="utf-8")
            temp.replace(self._journal)

    def snapshot(self) -> BudgetSnapshot:
        return BudgetSnapshot(
            calls=self._calls,
            tokens=self._tokens,
            cost_usd=self._cost,
            elapsed_seconds=self._clock() - self._started_at,
        )

    def time_remaining(self) -> float:
        remaining = self._limits.max_seconds - (self._clock() - self._started_at)
        if remaining <= 0:
            raise BudgetExceeded("seconds")
        return remaining

    def reserve(self, allowance: TokenUsage) -> float:
        timeout = self.time_remaining()
        if self._calls >= self._limits.max_calls:
            raise BudgetExceeded("calls")
        tokens = self._tokens + allowance.total
        cost = self._cost + self._price(allowance)
        self._check_usage(tokens, cost)
        self._calls += 1
        self._tokens = tokens
        self._cost = cost
        self.save()
        return timeout

    def reconcile(self, allowance: TokenUsage, actual: TokenUsage) -> None:
        self._tokens += actual.total - allowance.total
        self._cost += self._price(actual) - self._price(allowance)
        self.save()
        self._check_usage(self._tokens, self._cost)
        self.time_remaining()

    def _check_usage(self, tokens: int, cost: Decimal) -> None:
        if tokens > self._limits.max_tokens:
            raise BudgetExceeded("tokens")
        if cost > self._limits.max_usd:
            raise BudgetExceeded("usd")

    def _price(self, usage: TokenUsage) -> Decimal:
        if self._pricing is None:
            return Decimal(0)
        return (
            usage.input_tokens * self._pricing.input_usd_per_million
            + usage.output_tokens * self._pricing.output_usd_per_million
        ) / 1_000_000
