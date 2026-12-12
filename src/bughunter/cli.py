"""Phase 0 configuration and provider checks."""

import asyncio
import sqlite3
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
from pydantic import BaseModel, ConfigDict, ValidationError

from bughunter.config import Settings, describe_settings_error, load_settings
from bughunter.llm import BudgetExceeded, LLMProviderError, StructuredOutputError, client_for
from bughunter.llm.budget import BudgetSnapshot

app = typer.Typer(no_args_is_help=True)
ConfigPath = Annotated[Path | None, typer.Option("--config", help="Path to a TOML settings file.")]


class SampleOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str


class SmokeReport(BaseModel):
    status: Literal["ok", "budget_exceeded", "error"]
    budget: BudgetSnapshot
    output: SampleOutput | None = None
    cache_hit: bool | None = None
    reason: str | None = None


def _settings(path: Path | None) -> Settings:
    try:
        return load_settings(path)
    except ValidationError as error:
        typer.echo(describe_settings_error(error), err=True)
    except OSError:
        typer.echo("Could not read the settings file.", err=True)
    except ValueError:
        typer.echo("Invalid TOML settings. Keep credentials in the environment or .env.", err=True)
    raise typer.Exit(2)


@app.command()
def check_config(config: ConfigPath = None) -> None:
    """Validate settings and print them with credentials omitted."""
    typer.echo(_settings(config).model_dump_json(indent=2))


async def _smoke(settings: Settings, prompt: str) -> SmokeReport:
    async with httpx.AsyncClient() as http:
        client = client_for(settings, http)
        try:
            completion = await client.generate(
                f"Answer briefly using the summary field.\n\n{prompt}", SampleOutput
            )
        except BudgetExceeded as error:
            return SmokeReport(
                status="budget_exceeded", reason=str(error), budget=client.budget.snapshot()
            )
        except (LLMProviderError, StructuredOutputError) as error:
            return SmokeReport(status="error", reason=str(error), budget=client.budget.snapshot())
        return SmokeReport(
            status="ok",
            output=completion.value,
            cache_hit=completion.cache_hit,
            budget=client.budget.snapshot(),
        )


@app.command()
def llm_smoke(prompt: str, config: ConfigPath = None) -> None:
    """Request a short structured answer and print the response and run budget."""
    settings = _settings(config)
    try:
        report = asyncio.run(_smoke(settings, prompt))
    except (OSError, sqlite3.Error):
        typer.echo("Could not read or write the local response cache.", err=True)
        raise typer.Exit(1) from None
    typer.echo(report.model_dump_json(indent=2, exclude_none=True))
    if report.status != "ok":
        raise typer.Exit(1)
