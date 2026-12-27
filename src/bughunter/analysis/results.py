"""Aggregate blind evaluations. Resample functions, not observations of the same code."""

import csv
import json
import random
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
from html import escape
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from bughunter.config import ExperimentSettings


class Observation(BaseModel):
    arm: ExperimentSettings
    repeat: int
    function_id: str
    truth: Literal["control", "mutant"]
    label: str
    positive: bool
    correct: bool
    fixed: bool
    reason: str | None
    cost_usd: Decimal

    @property
    def name(self) -> str:
        arm = self.arm
        check = "verified" if arm.verification else "unverified"
        extra = " + skeptic" if arm.skeptic else ""
        return f"{arm.grounding} / {check} / {arm.target_selection}{extra}"


class Row(BaseModel):
    arm: str
    functions: int
    cases: int
    true_positives: int
    false_positives: int
    misses: int
    controls: int
    control_alerts: int
    cost_usd: Decimal
    precision: float | None
    recall: float | None
    fix_success: float | None
    cost_per_true_positive: float | None
    intervals: dict[str, tuple[float, float] | None]
    failures: dict[str, int]


def _rates(cases: list[Observation]) -> dict[str, float | None]:
    true = sum(c.correct for c in cases)
    alerts = sum(c.positive for c in cases)
    mutants = sum(c.truth == "mutant" for c in cases)
    attempts = sum(c.correct and c.arm.verification for c in cases)
    return {
        "precision": true / alerts if alerts else None,
        "recall": true / mutants if mutants else None,
        "fix_success": sum(c.fixed and c.correct for c in cases) / attempts if attempts else None,
        "cost_per_true_positive": float(sum(c.cost_usd for c in cases) / true) if true else None,
    }


def summarize(cases: list[Observation], seed: int, samples: int) -> list[Row]:
    groups: dict[str, list[Observation]] = defaultdict(list)
    for case in cases:
        groups[case.name].append(case)
    rows = []
    for name, observations in sorted(groups.items()):
        clusters: dict[str, list[Observation]] = defaultdict(list)
        for obs in observations:
            clusters[obs.function_id].append(obs)
        rng = random.Random(seed)
        keys = sorted(clusters)
        rates = _rates(observations)
        draws: dict[str, list[float]] = {metric: [] for metric in rates}
        for _ in range(samples):
            draw = [item for key in rng.choices(keys, k=len(keys)) for item in clusters[key]]
            for metric, result in _rates(draw).items():
                if result is not None:
                    draws[metric].append(result)
        intervals: dict[str, tuple[float, float] | None] = {}
        for metric, values in draws.items():
            values.sort()
            n = len(values)
            intervals[metric] = (
                (values[int(n * 0.025)], values[int(n * 0.975)]) if n and len(keys) > 1 else None
            )
        rows.append(
            Row(
                arm=name,
                functions=len(keys),
                cases=len(observations),
                true_positives=sum(c.correct for c in observations),
                false_positives=sum(c.positive and not c.correct for c in observations),
                misses=sum(c.truth == "mutant" and not c.correct for c in observations),
                controls=sum(c.truth == "control" for c in observations),
                control_alerts=sum(c.truth == "control" and c.positive for c in observations),
                cost_usd=sum((c.cost_usd for c in observations), Decimal(0)),
                precision=rates["precision"],
                recall=rates["recall"],
                fix_success=rates["fix_success"],
                cost_per_true_positive=rates["cost_per_true_positive"],
                intervals=intervals,
                failures=dict(Counter(c.reason for c in observations if c.reason)),
            )
        )
    return rows


def evaluation_by_arm(database: Path, run_id: str) -> list[Row]:
    """Read the exact stored estimates for one grid, including its confidence intervals."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        records = db.execute("SELECT event FROM events WHERE run_id=? ORDER BY id DESC", (run_id,))
        for (line,) in records:
            event = json.loads(line)
            if event["kind"] == "result" and "rows" in event["payload"]:
                return [Row.model_validate(row) for row in event["payload"]["rows"]]
    raise ValueError("No evaluation found for this run.")


def export(folder: Path, rows: list[Row], status: str, reason: str | None, model: str = "") -> None:
    with (folder / "results.csv").open("w", encoding="utf-8", newline="") as stream:
        columns = [key for key in Row.model_fields if key != "intervals"]
        metrics = ["precision", "recall", "fix_success", "cost_per_true_positive"]
        writer = csv.DictWriter(
            stream, fieldnames=columns + [m + s for m in metrics for s in ("_low", "_high")]
        )
        writer.writeheader()
        for row in rows:
            data = row.model_dump(exclude={"intervals"})
            data["failures"] = json.dumps(row.failures, sort_keys=True)
            for metric, pair in row.intervals.items():
                if pair:
                    data[metric + "_low"], data[metric + "_high"] = pair
            writer.writerow(data)
    lines = [
        "# Bug Hunter evaluation",
        "",
        f"Model — {model}" if model else "",
        f"Status — {status}",
        reason or "",
        "Estimates show 95% bootstrap intervals by function. A dash means unavailable.",
        "",
        "| Arm | Functions | Cases | Precision | Recall | Fix success | USD per true positive |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    height = 95 + len(rows) * 54
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 {height}" '
        'font-family="sans-serif" fill="#16354b" font-size="15">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="22" y="32" font-size="21" font-weight="bold">Precision by arm</text>',
        f'<text x="22" y="56">{escape(model[:48])}</text>',
    ]
    for i in range(5):
        x = 505 + i * 115
        svg.append(
            f'<path d="M{x} 68V{height - 16}" stroke="#d7e2ed"/>'
            f'<text x="{x}" text-anchor="middle" y="60">{i * 25}%</text>'
        )
    for i, row in enumerate(rows):
        cells = []
        for metric in metrics:
            value = getattr(row, metric)
            interval = row.intervals[metric]
            fmt = ".4g" if metric == "cost_per_true_positive" else ".1%"
            text = format(value, fmt) if value is not None else "—"
            if interval:
                text += f" [{interval[0]:{fmt}}, {interval[1]:{fmt}}]"
            cells.append(text)
        lines.append(f"| {row.arm} | {row.functions} | {row.cases} | " + " | ".join(cells) + " |")
        y = 95 + i * 54
        svg.append(f'<text x="22" y="{y + 5}">{escape(row.arm)}</text>')
        if row.precision is not None:
            width = row.precision * 460
            svg.append(
                f'<rect x="505" y="{y - 11}" width="{width}" height="22" '
                'rx="3" fill="#117969"/>'
                f'<text x="{515 + width}" y="{y + 5}">{row.precision:.1%}</text>'
            )
        else:
            svg.append(f'<text x="515" y="{y + 5}">No alerts</text>')
    lines.extend(["", "![Precision by arm](precision.svg)", "", "## Failure counts", ""])
    for row in rows:
        counts = ", ".join(f"{key} {n}" for key, n in sorted(row.failures.items()))
        lines.append(f"- {row.arm} — {counts or 'none'}")
    (folder / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "precision.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")
