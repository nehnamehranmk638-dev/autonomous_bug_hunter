import json
import os
from pathlib import Path

import pytest

from bughunter.analysis import risk
from bughunter.analysis.python import analyze, analyze_files
from bughunter.config import ExperimentSettings

DEMO = Path(__file__).parents[1] / "examples/tickets"


def test_scoring_and_selection_are_reproducible() -> None:
    project = analyze_files(
        {
            "sample.py": (
                "def tiny(x):\n    return x\n\n"
                "def complicated(xs,i):\n    if i < len(xs):\n"
                "        return xs[i+1]\n    return None\n"
            )
        }
    )
    simple, complex_fn = project.functions
    scores = risk.rank(project, None)
    assert scores[complex_fn.function_id].complexity == 2
    assert scores[complex_fn.function_id].patterns == 2
    assert scores[simple.function_id].coverage is None
    low = risk.score(simple, risk.Lines(executed_lines=[1], missing_lines=[2]), (0, 0))
    high = risk.score(simple, risk.Lines(executed_lines=[1, 2], missing_lines=[]), (0, 0))
    assert low.coverage == 0.5 and low.score > high.score
    assert risk.score(simple, None, (4, 2)).score > scores[simple.function_id].score
    assert risk.select(project.functions, ExperimentSettings(), scores, 1) == [complex_fn]
    arm = ExperimentSettings(target_selection="random", seed=7)
    assert risk.select(project.functions, arm, scores, 2) == risk.select(
        project.functions[::-1], arm, {}, 2
    )


def test_git_counts_paths_and_subjects_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "bughunter.analysis.risk.subprocess.check_output",
        lambda *args, **kwargs: (
            "\0Fix off-by-one\n\nmodule.py\n\0Add examples\n\nfix.py\nmodule.py\n"
        ),
    )
    assert risk.history(tmp_path) == {"module.py": (2, 1), "fix.py": (1, 0)}


def test_coverage_reports_and_missing_data(monkeypatch: pytest.MonkeyPatch) -> None:
    project = analyze(DEMO)
    data = {
        "exit_code": 0,
        "duration_seconds": 1,
        "timed_out": False,
        "stdout": "",
        "stderr": "",
        "report": {
            "exitcode": 0,
            "coverage": {"tickets.py": {"executed_lines": [6], "missing_lines": [16]}},
        },
    }
    monkeypatch.setattr(risk, "run_container", lambda *args: (0, json.dumps(data).encode()))
    assert risk.measure(project)["tickets.py"].missing_lines == [16]
    monkeypatch.setattr(risk, "run_container", lambda *args: (1, b"invalid"))
    assert not risk.measure(project)


@pytest.mark.skipif(os.getenv("BUGHUNTER_TEST_DOCKER") != "1", reason="requires sandbox image")
def test_measures_real_coverage() -> None:
    project = analyze(DEMO)
    lines = risk.measure(project)
    assert 16 in lines["tickets.py"].executed_lines
    assert risk.score(project.functions[-1], lines["tickets.py"], (0, 0)).coverage == 1
