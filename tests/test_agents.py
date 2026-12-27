from pathlib import Path

import pytest
from pydantic import ValidationError

from bughunter import agents
from bughunter.analysis.python import analyze
from bughunter.llm import StructuredOutputError


def test_context_keeps_the_four_experiment_arms_distinct(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        'def add(x: int) -> int:\n    """DOC_SECRET"""\n'
        "    y: float = x + 1  # COMMENT_SECRET\n    return y\n"
    )
    (tmp_path / "test_sample.py").write_text(
        "from sample import add\ndef test_example(): assert add(12345) == 12346\n"
        "def test_unrelated(): assert False\n"
    )
    project = analyze(tmp_path)
    target = project.functions[0]
    plain = agents.context(project, target, "none")
    typed = agents.context(project, target, "type_hints")
    doc = agents.context(project, target, "docstring")
    tests = agents.context(project, target, "docstring_and_tests")
    for text in (plain, typed, doc, tests):
        assert "COMMENT_SECRET" not in text and "test_unrelated" not in text
        assert "x + 1" in text
    for text in (plain, doc, tests):
        assert "int" not in text and "float" not in text
    assert "int" in typed and "float" in typed
    assert "DOC_SECRET" not in plain + typed
    assert "DOC_SECRET" in doc and "DOC_SECRET" in tests
    assert "12345" in tests and "12345" not in plain + typed + doc


def test_claim_and_generated_test_are_bound_to_the_same_call() -> None:
    claim = agents.Hypothesis(
        function="sample.add",
        suspected_bug="wrong result",
        category="boundary",
        trigger_input="3",
        expected_behavior="4",
        expected_behavior_source="convention",
        confidence=0.6,
        reasoning="increment by one",
    )
    expected = agents.expected_check(claim)
    valid = "from sample import add\ndef test_example():\n    assert add(3) == 4"
    assert agents.test_matches(valid, claim, expected)
    for source in [
        valid.replace("3", "2"),
        valid.replace("sample", "other"),
        valid + "\n    print(1)",
        "import os\n" + valid,
        "test.py",
    ]:
        assert not agents.test_matches(source, claim, expected)
    with pytest.raises(StructuredOutputError):
        agents.expected_check(claim.model_copy(update={"trigger_input": "random()"}))
    with pytest.raises(ValidationError):
        agents.Hypothesis.model_validate(claim.model_dump(exclude={"expected_behavior_source"}))
