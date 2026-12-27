"""Prioritize functions without importing a checkout or running its tests on the host."""

import ast
import random
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError
from radon.complexity import cc_visit

from bughunter.analysis.python import Function, Project
from bughunter.config import ExperimentSettings
from bughunter.sandbox.runner import IMAGE, Execution, SandboxError, run_container, snapshot


class Lines(BaseModel):
    executed_lines: list[int]
    missing_lines: list[int]


class Risk(BaseModel):
    complexity: int
    coverage: float | None
    commits: int
    fixes: int
    patterns: int
    score: float


def measure(project: Project, timeout: int = 30) -> dict[str, Lines]:
    """Missing Docker, coverage or Git history must not imply zero test coverage."""
    try:
        with snapshot(project.files) as folder:
            code, raw = run_container(folder, IMAGE, timeout + 3, [str(timeout), "coverage"])
        execution = Execution.model_validate_json(raw)
        report = execution.report
        if (
            code not in (0, 1)
            or execution.timed_out
            or not report
            or report.get("exitcode") != code
        ):
            return {}
        return TypeAdapter(dict[str, Lines]).validate_python(report.get("coverage"), strict=True)
    except (SandboxError, TimeoutError, ValidationError):
        return {}


def history(root: Path) -> dict[str, tuple[int, int]]:
    """Count touches and fix-related subjects per file over the last 100 commits."""
    try:
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(root.resolve()),
                "log",
                "-100",
                "--relative",
                "--no-renames",
                "--format=%x00%s",
                "--name-only",
                "--",
                ".",
            ],
            timeout=5,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    counts: dict[str, tuple[int, int]] = {}
    for entry in raw.split("\0")[1:]:
        subject, _, paths = entry.partition("\n")
        fix = bool(re.search(r"\b(fix(?:ed|es|ing)?|bug|hotfix|regression)\b", subject, re.I))
        for path in paths.splitlines():
            if path.endswith(".py"):
                commits, fixes = counts.get(path, (0, 0))
                counts[path] = commits + 1, fixes + int(fix)
    return counts


def score(target: Function, lines: Lines | None, changes: tuple[int, int]) -> Risk:
    tree = ast.parse(target.source)
    complexity = int(cc_visit(target.source)[0].complexity)
    patterns = sum(
        (
            isinstance(node, ast.Compare)
            and any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops)
        )
        or (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.BinOp))
        for node in ast.walk(tree)
    )
    coverage = None
    if lines:
        span = set(range(target.line, target.line + len(target.source.splitlines())))
        hit = len(span.intersection(lines.executed_lines))
        missed = len(span.intersection(lines.missing_lines))
        if hit + missed:
            coverage = hit / (hit + missed)
    commits, fixes = changes
    total = complexity + patterns + min(commits, 20) / 10 + min(fixes, 5)
    if coverage is not None:
        total += 4 * (1 - coverage)
    return Risk(
        complexity=complexity,
        patterns=patterns,
        commits=commits,
        fixes=fixes,
        coverage=coverage,
        score=round(total, 6),
    )


def rank(project: Project, repo: Path | None, timeout: int = 30) -> dict[str, Risk]:
    lines = measure(project, timeout) if repo else {}
    changes = history(repo) if repo else {}
    return {
        f.function_id: score(f, lines.get(f.path), changes.get(f.path, (0, 0)))
        for f in project.functions
        if eligible(f)
    }


def eligible(target: Function) -> bool:
    return (
        "." not in target.function_id.split("::", 1)[1]
        and not target.signature.startswith("async ")
        and all(part.isidentifier() for part in target.qualified_name.split("."))
    )


def select(
    choices: list[Function],
    experiment: ExperimentSettings,
    risks: dict[str, Risk],
    top_k: int,
) -> list[Function]:
    ordered = sorted(choices, key=lambda f: f.function_id)
    if experiment.target_selection == "random":
        random.Random(experiment.seed).shuffle(ordered)
    elif risks:
        ordered.sort(key=lambda f: -risks[f.function_id].score)
    return ordered[:top_k]
