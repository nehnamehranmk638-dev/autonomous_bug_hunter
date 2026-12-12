from pathlib import Path

import pytest
from pydantic import ValidationError

from bughunter.config import describe_settings_error, load_settings


def test_nested_settings_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "run.toml"
    config.write_text(
        '[llm]\nmodel = "file-model"\nmax_output_tokens = 80\n'
        "[budget]\nmax_calls = 2\n"
        '[experiment]\ngrounding = "none"\nverification = false\n',
        encoding="utf-8",
    )
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "BUGHUNTER_LLM__MODEL=dotenv-model\nBUGHUNTER_BUDGET__MAX_CALLS=3\n", encoding="utf-8"
    )
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "env-model")
    monkeypatch.setenv("BUGHUNTER_EXPERIMENT__TARGET_SELECTION", "random")

    settings = load_settings(config, env_file=dotenv)

    assert settings.llm.model == "env-model"
    assert settings.llm.max_output_tokens == 80
    assert settings.budget.max_calls == 3
    assert settings.experiment.grounding == "none"
    assert settings.experiment.verification is False
    assert settings.experiment.target_selection == "random"


def test_credentials_are_excluded_from_settings_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGHUNTER_LLM__PROVIDER", "gemini")
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "configured-model")
    monkeypatch.setenv("BUGHUNTER_LLM__PRICING__INPUT_USD_PER_MILLION", "0")
    monkeypatch.setenv("BUGHUNTER_LLM__PRICING__OUTPUT_USD_PER_MILLION", "0")
    monkeypatch.setenv("GEMINI_API_KEY", "secret-fixture")

    settings = load_settings(env_file=tmp_path / ".env")

    assert settings.gemini_api_key is not None
    assert "secret-fixture" not in repr(settings)
    assert "gemini_api_key" not in settings.model_dump()


def test_credentials_are_rejected_in_toml(tmp_path: Path) -> None:
    config = tmp_path / "run.toml"
    config.write_text('OPENAI_API_KEY = "secret-fixture"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="environment variables or .env"):
        load_settings(config, env_file=tmp_path / ".env")


def test_hosted_settings_require_pricing_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGHUNTER_LLM__PROVIDER", "openai")
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "configured-model")
    with pytest.raises(ValidationError, match="explicit input and output pricing"):
        load_settings(env_file=tmp_path / ".env")

    monkeypatch.setenv("BUGHUNTER_LLM__PRICING__INPUT_USD_PER_MILLION", "0")
    monkeypatch.setenv("BUGHUNTER_LLM__PRICING__OUTPUT_USD_PER_MILLION", "0")
    with pytest.raises(ValidationError, match="set OPENAI_API_KEY"):
        load_settings(env_file=tmp_path / ".env")


def test_invalid_settings_error_omits_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BUGHUNTER_LLM__MODEL", "configured-model")
    monkeypatch.setenv("BUGHUNTER_LLM__BASE_URL", "http://user:secret-fixture@localhost")
    with pytest.raises(ValidationError) as error:
        load_settings(env_file=tmp_path / ".env")
    message = describe_settings_error(error.value)
    assert "llm.base_url" in message
    assert "secret-fixture" not in message
