from decimal import Decimal

import pytest

from bughunter.config import BudgetLimits, Pricing
from bughunter.llm import BudgetExceeded, BudgetGuard
from bughunter.llm.budget import TokenUsage


def test_reservation_reconciles_tokens_and_cost() -> None:
    budget = BudgetGuard(
        BudgetLimits(max_usd=Decimal("1")),
        Pricing(input_usd_per_million=Decimal("2"), output_usd_per_million=Decimal("10")),
    )
    allowance = TokenUsage(input_tokens=200, output_tokens=60)
    budget.reserve(allowance)
    budget.reconcile(allowance, TokenUsage(input_tokens=100, output_tokens=20))

    report = budget.snapshot()
    assert report.calls == 1
    assert report.tokens == 120
    assert report.cost_usd == Decimal("0.0004")


def test_caps_stop_calls_before_reserving() -> None:
    allowance = TokenUsage(input_tokens=10, output_tokens=5)
    calls = BudgetGuard(BudgetLimits(max_calls=1))
    calls.reserve(allowance)
    with pytest.raises(BudgetExceeded, match="calls"):
        calls.reserve(allowance)
    assert calls.snapshot().calls == 1

    tokens = BudgetGuard(BudgetLimits(max_tokens=14))
    with pytest.raises(BudgetExceeded, match="tokens"):
        tokens.reserve(allowance)
    assert tokens.snapshot().tokens == 0

    cost = BudgetGuard(
        BudgetLimits(), Pricing(input_usd_per_million=Decimal(1), output_usd_per_million=Decimal(1))
    )
    with pytest.raises(BudgetExceeded, match="usd"):
        cost.reserve(allowance)
    assert cost.snapshot().cost_usd == 0


def test_provider_overage_is_reported_and_retained() -> None:
    budget = BudgetGuard(BudgetLimits(max_tokens=15))
    allowance = TokenUsage(input_tokens=10, output_tokens=5)
    budget.reserve(allowance)
    with pytest.raises(BudgetExceeded, match="tokens"):
        budget.reconcile(allowance, TokenUsage(input_tokens=12, output_tokens=5))
    assert budget.snapshot().tokens == 17
    with pytest.raises(BudgetExceeded, match="tokens"):
        budget.reserve(allowance)


def test_deadline_is_measured_from_run_start() -> None:
    readings = iter([4.0, 4.5, 5.0])
    budget = BudgetGuard(BudgetLimits(max_seconds=1), clock=lambda: next(readings))
    assert budget.time_remaining() == 0.5
    with pytest.raises(BudgetExceeded, match="seconds"):
        budget.time_remaining()
