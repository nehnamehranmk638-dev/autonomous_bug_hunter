"""Summarize labeled case outcomes, including missed mutants, by experiment arm."""

import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel

from bughunter.logging import HypothesisRecord


class Metrics(BaseModel):
    true_positives: int = 0
    false_positives: int = 0
    misses: int = 0
    cost_usd: Decimal = Decimal(0)

    @property
    def precision(self) -> float | None:
        positives = self.true_positives + self.false_positives
        return self.true_positives / positives if positives else None

    @property
    def recall(self) -> float | None:
        mutants = self.true_positives + self.misses
        return self.true_positives / mutants if mutants else None


def by_arm(database: Path) -> dict[tuple[str, bool, str], Metrics]:
    arms = {}
    totals: dict[tuple[str, bool, str], Metrics] = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for run_id, line in db.execute("SELECT run_id,event FROM events ORDER BY id"):
            event = json.loads(line)
            payload = event["payload"]
            if event["kind"] == "run":
                flags = payload["experiment"]
                arms[run_id] = (
                    flags["grounding"],
                    flags["verification"],
                    flags["target_selection"],
                )
            elif event["kind"] == "hypothesis":
                case = HypothesisRecord.model_validate(payload)
                arm = totals.setdefault(arms[run_id], Metrics())
                arm.cost_usd += case.cost_usd
                if case.detected is None or case.truth is None:
                    continue
                if case.truth == "mutant":
                    if case.detected:
                        arm.true_positives += 1
                    else:
                        arm.misses += 1
                elif case.detected:
                    arm.false_positives += 1
    return totals
