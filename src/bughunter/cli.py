"""Command-line entry points for local analysis and provider checks."""

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
from pydantic import BaseModel, ConfigDict, ValidationError

from bughunter.analysis.python import analyze
from bughunter.config import Settings, describe_settings_error, load_settings
from bughunter.llm import BudgetExceeded, LLMProviderError, StructuredOutputError, client_for
from bughunter.llm.budget import BudgetSnapshot
from bughunter.logging import RunLog, revision
from bughunter.mutation_runner import SuiteError, docker_suite
from bughunter.mutations import run_mutations
from bughunter.sandbox.runner import SandboxError
from bughunter.sandbox.validator import verify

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
        log = RunLog("llm-smoke", settings=settings, prompts={"smoke": "1"})
        report = asyncio.run(_smoke(settings, prompt))
        log.record("result", report.model_dump(mode="json", exclude={"output"}))
    except (OSError, sqlite3.Error):
        typer.echo("Could not read or write the local cache or run log.", err=True)
        raise typer.Exit(1) from None
    typer.echo(
        json.dumps(
            {"run_id": log.run_id, **report.model_dump(mode="json", exclude_none=True)}, indent=2
        )
    )
    if report.status != "ok":
        raise typer.Exit(1)


@app.command("analyze")
def analyze_command(repo: Path) -> None:
    """List Python functions, signatures, calls and referenced tests without importing code."""
    log = RunLog("analyze", flags={"repo": repo.name})
    try:
        project = analyze(repo)
    except (ValueError, SyntaxError, OSError) as error:
        log.record("error", {"type": type(error).__name__})
        typer.echo("Could not read the Python source. Check the directory and syntax.", err=True)
        raise typer.Exit(1) from None
    log.record(
        "result",
        {
            "commit": revision(repo),
            "source_sha256": project.digest(),
            "functions": [f.function_id for f in project.functions],
        },
    )
    typer.echo(
        json.dumps(
            {"run_id": log.run_id, "functions": [f.model_dump() for f in project.functions]},
            indent=2,
        )
    )


@app.command()
def mutate(
    repo: Path,
    seed: int = 0,
    limit: Annotated[int | None, typer.Option(min=1)] = None,
    controls: Annotated[int, typer.Option(min=0)] = 1,
) -> None:
    """Keep deliberate changes detected by the original tests inside Docker."""
    log = RunLog(
        "mutate", seed=seed, flags={"repo": repo.name, "limit": limit, "controls": controls}
    )
    try:
        project = analyze(repo)
        if not project.functions:
            raise SuiteError("No Python functions found in the project.")
        manifest = run_mutations(
            project,
            repo.resolve().name,
            revision(repo),
            seed,
            docker_suite,
            limit=limit,
            controls=controls,
        )
        path = log.directory / "manifest.json"
        path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    except (ValueError, SyntaxError, OSError, SuiteError) as error:
        log.record("error", {"type": type(error).__name__})
        message = (
            str(error) if isinstance(error, SuiteError) else "Check the source and output paths."
        )
        typer.echo(message, err=True)
        raise typer.Exit(1) from None
    killed = sum(case.mutation is not None for case in manifest.cases)
    summary = {
        "run_id": log.run_id,
        "attempted": manifest.attempted,
        "caught": killed,
        "controls": len(manifest.cases) - killed,
        "manifest": str(path),
    }
    log.record("result", manifest.model_dump(mode="json"))
    typer.echo(json.dumps(summary, indent=2))


@app.command("verify")
def verify_command(
    repo: Path,
    test_file: Path,
    expect: Annotated[str, typer.Option(help="Python expression after the test's assert keyword.")],
    timeout: Annotated[int, typer.Option(min=1, max=300)] = 10,
) -> None:
    """Check a single proposed assertion three times inside Docker."""
    log = RunLog("verify", flags={"repo": repo.resolve().name, "timeout": timeout})
    try:
        project = analyze(repo)
        source = test_file.read_text(encoding="utf-8")
        verdict = verify(project.files, source, expect, timeout=timeout)
    except (OSError, ValueError, SyntaxError, SandboxError) as error:
        log.record("error", {"type": type(error).__name__})
        message = (
            str(error) if isinstance(error, SandboxError) else "Check the project and test file."
        )
        typer.echo(message, err=True)
        raise typer.Exit(1) from None
    # Raw pytest output can contain arbitrary project data. Persist only the outcome and timings.
    log.record(
        "result",
        {
            "commit": revision(repo),
            "source_sha256": project.digest(),
            "validator_label": verdict.label,
            "reason": verdict.reason,
            "runs": [
                run.model_dump(mode="json", exclude={"stdout", "stderr", "report"})
                for run in verdict.runs
            ],
        },
    )
    typer.echo(json.dumps({"run_id": log.run_id, **verdict.model_dump(mode="json")}, indent=2))
