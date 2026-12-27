from decimal import Decimal
from pathlib import Path

from bughunter.analysis.results import Observation, export, summarize
from bughunter.config import ExperimentSettings


def test_intervals_cluster_repeated_cases_and_handle_missing_denominators(tmp_path: Path) -> None:
    arm = ExperimentSettings()
    correct = Observation(
        arm=arm,
        function_id="one",
        repeat=0,
        truth="mutant",
        label="likely_bug",
        positive=True,
        correct=True,
        fixed=True,
        reason=None,
        cost_usd=Decimal("0.15"),
    )
    error = Observation(
        arm=arm,
        function_id="two",
        repeat=0,
        truth="control",
        label="likely_bug",
        positive=True,
        correct=False,
        fixed=False,
        reason="wrong_intent",
        cost_usd=Decimal("0.05"),
    )
    row = summarize([correct, error] * 3, 7, 200)[0]
    assert row.precision == 0.5 and row.recall == 1 and row.fix_success == 1
    assert row.cost_per_true_positive == 0.2 and row.functions == 2
    assert row.intervals["precision"] == (0, 1)
    assert row.intervals == summarize([correct, error], 7, 200)[0].intervals
    empty = error.model_copy(update={"positive": False, "reason": None})
    missing = summarize([empty], 7, 200)[0]
    assert missing.precision is missing.recall is missing.cost_per_true_positive is None
    export(tmp_path, [missing], "complete", None)
    assert "No alerts" in (tmp_path / "precision.svg").read_text(encoding="utf-8")
