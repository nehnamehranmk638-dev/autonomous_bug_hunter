import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from bughunter.analysis.python import analyze
from bughunter.cli import app

DEMO = Path(__file__).resolve().parents[1] / "examples/tickets"


def test_demo_has_links_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["analyze", str(DEMO)])
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    child, fare, discount = data["functions"]
    assert child["signature"] == "rides_free(age: int) -> bool"
    assert child["type_hints"] == {"age": "int", "return": "bool"}
    assert child["docstring"] == "Children younger than five ride free."
    assert "return age < 5" in child["source"]
    assert child["callers"] == [fare["function_id"]]
    assert fare["callees"] == [child["function_id"]]
    assert len(child["tests"]) == 2
    assert discount["tests"] == ["test_fares.py::test_large_group"]
    assert (tmp_path / ".bughunter/runs" / data["run_id"] / "events.jsonl").exists()


def test_scopes_and_aliases_without_importing_source(tmp_path: Path) -> None:
    package = tmp_path / "src/pkg"
    package.mkdir(parents=True)
    (package / "helpers.py").write_text("def double(x): return x * 2\n")
    (package / "prices.py").write_text(
        "from .helpers import double as twice\n"
        "raise RuntimeError('must never import')\n"
        "class Prices:\n"
        "    def total(self, x): return self.compute(x)\n"
        "    def compute(self, x):\n"
        "        def nested(): return twice(x)\n"
        "        return nested()\n"
    )
    (tmp_path / "test_example.py").write_text(
        "import pkg.helpers as helper\ndef test_double(): assert helper.double(2) == 4\n"
    )
    functions = {f.qualified_name: f for f in analyze(tmp_path).functions}
    helper = functions["pkg.helpers.double"]
    compute = functions["pkg.prices.Prices.compute"]
    nested = functions["pkg.prices.Prices.compute.nested"]
    assert helper.tests == ["test_example.py::test_double"]
    assert helper.callers == [nested.function_id]
    assert compute.imports == ["from .helpers import double as twice"]
    assert compute.callers == ["src/pkg/prices.py::Prices.total"]
    assert compute.callees == [nested.function_id]


def test_bad_source_reports_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "example.py").write_text("def invalid(")
    result = CliRunner().invoke(app, ["analyze", "."])
    assert result.exit_code == 1
    assert "syntax" in result.stderr
