"""Durable experiment records. Each run owns a JSONL export of its SQLite events."""

import json
import sqlite3
import subprocess
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, JsonValue, NonNegativeInt

from bughunter.config import ExperimentSettings, Settings


def revision(directory: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "--verify", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


class HypothesisRecord(BaseModel):
    function_id: str
    grounding: str
    hypothesis: dict[str, JsonValue]
    generated_test: str | None = None
    sandbox_result: dict[str, JsonValue] | None = None
    validator_label: str
    fix_diff: str | None = None
    regression_result: dict[str, JsonValue] | None = None
    tokens: NonNegativeInt = 0
    cost_usd: Decimal = Field(default=Decimal(0), ge=0)
    latency_seconds: float = Field(default=0, ge=0)
    # A labeled evaluation case can also record a missed detection.
    truth: Literal["mutant", "control"] | None = None
    detected: bool | None = None


class RunLog:
    def __init__(
        self,
        command: str,
        *,
        root: Path = Path(".bughunter"),
        settings: Settings | None = None,
        seed: int = 0,
        flags: dict[str, JsonValue] | None = None,
        prompts: dict[str, str] | None = None,
        resume: str | None = None,
    ) -> None:
        self.run_id = UUID(resume).hex if resume is not None else uuid4().hex
        self.directory = root / "runs" / self.run_id
        self.database = root / "runs.sqlite3"
        self._secrets = (
            [
                key.get_secret_value()
                for key in (settings.gemini_api_key, settings.openai_api_key, settings.github_token)
                if key
            ]
            if settings
            else []
        )
        arm = settings.experiment if settings else ExperimentSettings(seed=seed)
        if resume is not None:
            if not self.directory.is_dir() or not self.database.is_file():
                raise ValueError("Unknown run ID.")
            previous = self.events("run")
            if not previous or any(
                previous[0].get(key) != value
                for key, value in {
                    "command": command,
                    "flags": flags or {},
                    "prompt_versions": prompts or {},
                    "settings": settings.model_dump(mode="json") if settings else {},
                }.items()
            ):
                raise ValueError("Resume requires the original source, settings and options.")
            return
        self.directory.mkdir(parents=True)
        self.record(
            "run",
            {
                "command": command,
                "code_commit": revision(Path(__file__).resolve().parent),
                "model": settings.llm.model if settings else None,
                "provider": settings.llm.provider if settings else None,
                "prompt_versions": dict(prompts or {}),
                "seed": arm.seed,
                "experiment": arm.model_dump(mode="json"),
                "settings": settings.model_dump(mode="json") if settings else {},
                "flags": flags or {},
            },
        )

    def events(self, kind: str) -> list[dict[str, JsonValue]]:
        with closing(sqlite3.connect(self.database)) as db:
            rows = db.execute("SELECT event FROM events WHERE run_id=? ORDER BY id", (self.run_id,))
            return [
                event["payload"] for (line,) in rows if (event := json.loads(line))["kind"] == kind
            ]

    def redact(self, value: JsonValue) -> JsonValue:
        if isinstance(value, dict):
            return {k: self.redact(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact(v) for v in value]
        if isinstance(value, str):
            for secret in self._secrets:
                value = value.replace(secret, "[redacted]")
        return value

    def record(self, kind: str, payload: dict[str, JsonValue]) -> None:
        event = {
            "run_id": self.run_id,
            "time": datetime.now(UTC).isoformat(),
            "kind": kind,
            "payload": self.redact(payload),
        }
        line = json.dumps(event, ensure_ascii=False, allow_nan=False)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, event TEXT NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS by_run ON events(run_id)")
            db.execute("INSERT INTO events(run_id,event) VALUES (?,?)", (self.run_id, line))
            # Rebuild from committed history plus this transaction to avoid partial JSON lines.
            temp = self.directory / "events.tmp"
            with temp.open("w", encoding="utf-8") as stream:
                for (row,) in db.execute(
                    "SELECT event FROM events WHERE run_id=? ORDER BY id", (self.run_id,)
                ):
                    stream.write(row + "\n")
            temp.replace(self.directory / "events.jsonl")

    def hypothesis(self, result: HypothesisRecord) -> None:
        self.record("hypothesis", result.model_dump(mode="json"))
