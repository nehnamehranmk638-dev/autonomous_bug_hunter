"""Load settings from TOML, .env, and the process environment."""

import tomllib
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    PositiveInt,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

ProviderName = Literal["ollama", "gemini", "openai"]
Grounding = Literal["none", "type_hints", "docstring", "docstring_and_tests"]
USD = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]


class Pricing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd_per_million: USD
    output_usd_per_million: USD


class LLMSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: ProviderName = "ollama"
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    base_url: HttpUrl | None = None
    max_output_tokens: PositiveInt = 512
    temperature: Annotated[float, Field(ge=0, le=2)] = 0
    pricing: Pricing | None = None
    openai_token_limit_field: Literal["max_completion_tokens", "max_tokens"] = (
        "max_completion_tokens"
    )

    @field_validator("base_url")
    @classmethod
    def plain_base_url(cls, url: HttpUrl | None) -> HttpUrl | None:
        if url is not None and any((url.username, url.password, url.query, url.fragment)):
            raise ValueError("base URL must not contain credentials, a query, or a fragment")
        return url

    @model_validator(mode="after")
    def hosted_pricing(self) -> Self:
        if self.provider != "ollama" and self.pricing is None:
            raise ValueError("hosted providers require explicit input and output pricing")
        return self


class BudgetLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_calls: PositiveInt = 10
    max_tokens: PositiveInt = 20_000
    max_usd: USD = Decimal("0")
    max_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 120


class ExperimentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    grounding: Grounding = "docstring_and_tests"
    verification: bool = True
    skeptic: bool = False
    target_selection: Literal["risk_ranked", "random"] = "risk_ranked"
    seed: int = 0


class PullSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    fork: str | None = Field(default=None, pattern=r"^[\w-]+/[\w-][\w.-]*$")
    require_approval: bool = True


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BUGHUNTER_",
        env_nested_delimiter="__",
        env_ignore_empty=True,
        env_file=".env",
        env_file_encoding="utf-8",
        extra="forbid",
        hide_input_in_errors=True,
    )

    llm: LLMSettings
    budget: BudgetLimits = Field(default_factory=BudgetLimits)
    experiment: ExperimentSettings = Field(default_factory=ExperimentSettings)
    pull: PullSettings = Field(default_factory=PullSettings)
    github_token: SecretStr | None = Field(
        default=None, validation_alias="BUGHUNTER_GITHUB_TOKEN", exclude=True, repr=False
    )
    cache_path: Path = Path(".bughunter/llm-cache.sqlite3")
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY", exclude=True, repr=False
    )
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias="OPENAI_API_KEY", exclude=True, repr=False
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    @model_validator(mode="after")
    def provider_credentials(self) -> Self:
        if self.llm.provider == "gemini" and not self.gemini_api_key:
            raise ValueError("set GEMINI_API_KEY to use Gemini")
        if (
            self.llm.provider == "openai"
            and not self.openai_api_key
            and (self.llm.base_url is None or self.llm.base_url.host == "api.openai.com")
        ):
            raise ValueError("set OPENAI_API_KEY to use the OpenAI API")
        return self


def load_settings(path: Path | None = None, *, env_file: Path = Path(".env")) -> Settings:
    """Apply environment > .env > TOML > defaults; keep credentials outside TOML."""
    options = {}
    if path is not None:
        with path.open("rb") as stream:
            options = tomllib.load(stream)
        if {
            "gemini_api_key",
            "openai_api_key",
            "github_token",
            "bughunter_github_token",
        }.intersection(key.lower() for key in options):
            raise ValueError("provide API keys through environment variables or .env")
    return Settings(_env_file=env_file, **options)


def describe_settings_error(error: ValidationError) -> str:
    """Show validation messages without rendering submitted config values."""
    return "\n".join(
        f"{'.'.join(map(str, problem['loc'])) or 'settings'}: {problem['msg']}"
        for problem in error.errors(include_input=False, include_context=False)
    )
