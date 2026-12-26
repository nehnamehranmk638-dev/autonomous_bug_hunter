"""Preserve the exception class and its innermost source location in pytest JSON."""

from pathlib import Path

import pytest

failures = {}


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_makereport(item, call):
    if call.excinfo is not None:
        frame = call.excinfo.traceback[-1]
        failures.setdefault(item.nodeid, {})[call.when] = {
            "exception": call.excinfo.typename,
            "file": str(Path(frame.path).resolve()),
            "line": frame.lineno + 1,
            "message": str(call.excinfo.value)[:4096],
        }


def pytest_json_modifyreport(json_report):
    for test in json_report.get("tests", []):
        test["failures"] = failures.get(test["nodeid"], {})
