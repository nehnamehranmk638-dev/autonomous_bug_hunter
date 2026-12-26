"""Run the existing pytest suite against a read-only, disposable source snapshot."""

from pathlib import Path
from typing import Literal

from docker.client import DockerClient
from docker.errors import DockerException
from pydantic import BaseModel, ValidationError

IMAGE = "bughunter-mutation:local"


class SuiteError(RuntimeError):
    """The test suite did not produce comparable results."""


class TestResult(BaseModel):
    nodeid: str
    outcome: Literal["passed", "failed", "skipped", "xfailed", "xpassed"]
    call: dict[str, object] | None = None


class SuiteReport(BaseModel):
    exitcode: int
    tests: list[TestResult]


def outcomes(raw: bytes, exit_code: int) -> dict[str, str]:
    try:
        report = SuiteReport.model_validate_json(raw, strict=True)
    except ValidationError:
        raise SuiteError("The container returned an invalid pytest report.") from None
    results: dict[str, str] = {test.nodeid: test.outcome for test in report.tests}
    if (
        not results
        or len(results) != len(report.tests)
        or exit_code not in (0, 1)
        or exit_code != report.exitcode
        or ("failed" in results.values()) != bool(exit_code)
    ):
        raise SuiteError(
            "pytest did not complete a comparable suite. Check collection and dependencies."
        )
    for test in report.tests:
        if test.outcome == "failed" and (not test.call or test.call.get("outcome") != "failed"):
            raise SuiteError("pytest failed during setup or teardown.")
    return results


def docker_suite(folder: Path) -> dict[str, str]:
    """Only the source snapshot is mounted. The image provides pytest and its reporter."""
    try:
        client = DockerClient.from_env(timeout=35)
        try:
            container = client.containers.create(
                IMAGE,
                network_disabled=True,
                network_mode="none",
                read_only=True,
                user="65534:65534",
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                tmpfs={"/tmp": "rw,nosuid,nodev,size=64m,mode=1777"},
                mem_limit="512m",
                nano_cpus=1_000_000_000,
                pids_limit=64,
                volumes={str(folder.resolve()): {"bind": "/repo", "mode": "ro"}},
            )
            try:
                container.start()
                status = container.wait(timeout=30)
                return outcomes(container.logs(stderr=False), status["StatusCode"])
            finally:
                container.remove(force=True)
        finally:
            client.close()
    except (DockerException, OSError):
        raise SuiteError(
            f"Could not complete the isolated test run. Check Docker, the {IMAGE} image "
            "and the 30-second suite limit."
        ) from None
