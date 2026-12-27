import json
from pathlib import Path

import pytest

from bughunter.analysis.python import analyze
from bughunter.repair import Patch, apply_patch

PROJECT = analyze(Path(__file__).resolve().parents[1] / "examples/tickets")
TARGET = PROJECT.functions[-1]
SOURCE = PROJECT.files[TARGET.path]
PATCH = Patch(remove="return count > 10", add="return count >= 10")


def test_saved_local_model_response_reduces_to_the_same_one_line_diff() -> None:
    fixture = Path(__file__).parent / "fixtures/repair.json"
    reply = json.loads(fixture.read_text(encoding="utf-8"))[0]
    assert Patch.model_validate(reply).unified(TARGET) == PATCH.unified(TARGET)


def test_unified_replacement_is_minimal_and_does_not_edit_the_checkout() -> None:
    diff = PATCH.unified(TARGET)
    assert "@@ -16,1 +16,1 @@" in diff
    assert apply_patch(SOURCE, TARGET, diff) == SOURCE.replace("count > 10", "count >= 10")
    assert PROJECT.files[TARGET.path] == SOURCE
    assert Patch(remove="missing", add="return True").unified(TARGET) == ""


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("a/tickets.py", "a/other.py"),
        ("+16,1", "+1,1"),
        ("-16,1 +16,1", "-6,1 +6,1"),
        ("-    return", "-    wrong"),
        (">=", ">"),
        (">=", "=!"),
        ("+    return count >= 10", "+global_variable = True"),
        ("+16,1 @@", " +16,2 @@"),
        ("+    return count >= 10", "+    return True\n--- another.py"),
    ],
)
def test_rejects_unsafe_or_mismatched_edits(old: str, new: str) -> None:
    with pytest.raises(ValueError):
        apply_patch(SOURCE, TARGET, PATCH.unified(TARGET).replace(old, new))


def test_hunk_cannot_append_top_level_code_or_change_signature() -> None:
    for patch in [
        Patch(remove="return count > 10", add="    return count >= 10\nfoo = 1"),
        Patch(remove=TARGET.source.splitlines()[0], add="def different(count):"),
    ]:
        with pytest.raises(ValueError):
            apply_patch(SOURCE, TARGET, patch.unified(TARGET))
