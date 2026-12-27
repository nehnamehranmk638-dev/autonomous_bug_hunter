"""Run a fixed pytest command with only a disposable Python snapshot mounted."""

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

from docker.client import DockerClient
from docker.errors import DockerException
from docker.types import LogConfig
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

IMAGE = "bughunter-sandbox:local"
TEST_FILE = "test_bughunter_candidate.py"


class SandboxError(RuntimeError):
    """Infrastructure failures are never test evidence."""


class Execution(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    stdout: str
    stderr: str
    exit_code: int
    duration_seconds: float
    timed_out: bool
    report: dict[str, JsonValue] | None


def run_container(
    folder: Path, image: str, timeout: int, command: list[str] | None = None
) -> tuple[int, bytes]:
    """Use a fresh container for each invocation, including baseline and mutation runs."""
    try:
        client = DockerClient.from_env(timeout=timeout + 5)
        try:
            container = client.containers.create(
                image,
                command=command,
                network_disabled=True,
                network_mode="none",
                read_only=True,
                user="65534:65534",
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                tmpfs={"/tmp": "rw,nosuid,nodev,noexec,size=64m,mode=1777"},
                mem_limit="512m",
                memswap_limit="512m",
                nano_cpus=1_000_000_000,
                pids_limit=64,
                log_config=LogConfig(type="json-file", config={"max-size": "8m", "max-file": "1"}),
                volumes={str(folder.resolve()): {"bind": "/repo", "mode": "ro"}},
            )
            try:
                container.start()
                try:
                    status = container.wait(timeout=timeout)
                except OSError as error:
                    # The SDK can wrap a read timeout as a requests connection error.
                    if isinstance(error, TimeoutError) or "timed out" in str(error).lower():
                        raise TimeoutError from None
                    raise
                return status["StatusCode"], container.logs(stderr=False)
            finally:
                container.remove(force=True)
        finally:
            client.close()
    except TimeoutError:
        raise
    except (DockerException, OSError):
        raise SandboxError(f"Check the local Docker engine and the {image} image.") from None


@contextmanager
def snapshot(files: dict[str, str], test_source: str | None = None) -> Iterator[Path]:
    """Copy Python sources only. Never mount a working checkout or an environment file."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        root.chmod(0o755)
        for name, text in files.items():
            path = Path(name)
            if (
                path.anchor
                or ".." in path.parts
                or "\\" in name
                or ":" in name
                or path.suffix != ".py"
                or path.as_posix().casefold() == TEST_FILE
            ):
                raise ValueError("Expected relative Python paths without a reserved test filename.")
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            target.chmod(0o644)
        if test_source is not None:
            candidate = root / TEST_FILE
            candidate.write_text(test_source, encoding="utf-8")
            candidate.chmod(0o644)
        yield root


def run_test(folder: Path, timeout: int = 10, *, suite: bool = False) -> Execution:
    """The image enforces the pytest deadline. Docker bounds the supervisor as well."""
    if not 1 <= timeout <= 300:
        raise ValueError("Choose a timeout from 1 to 300 seconds.")
    start = monotonic()
    try:
        status, raw = run_container(
            folder, IMAGE, timeout + 3, [str(timeout), "." if suite else TEST_FILE]
        )
    except TimeoutError:
        return Execution(
            stdout="",
            stderr="Docker wait timed out.",
            exit_code=124,
            timed_out=True,
            duration_seconds=monotonic() - start,
            report=None,
        )
    try:
        result = Execution.model_validate_json(raw)
    except ValidationError:
        raise SandboxError("The sandbox returned no usable execution record.") from None
    if result.exit_code != status:
        raise SandboxError("Container and test exit codes disagree.")
    return result
