import os

import pytest


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in os.environ:
        if name.upper().startswith("BUGHUNTER_") or name.upper() in {
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
        }:
            monkeypatch.delenv(name)
