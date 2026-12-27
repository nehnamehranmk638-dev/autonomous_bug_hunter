"""Container entry point. Keep pytest output separate from the machine-readable report."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryFile

OUTPUT_LIMIT = 64 * 1024
REPORT_LIMIT = 1024 * 1024


def main() -> int:
    timeout, test_file = sys.argv[1:]
    report_file = Path("/tmp/pytest-report.json")
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-s",
        "-p",
        "no:cacheprovider",
        "-p",
        "evidence",
        "--json-report",
        f"--json-report-file={report_file}",
        "." if test_file == "coverage" else test_file,
    ]
    if test_file == "coverage":
        command[1:1] = ["-m", "coverage", "run", "--data-file=/tmp/.coverage", "--source=/repo"]
    start = time.monotonic()
    timed_out = False
    with TemporaryFile() as stdout, TemporaryFile() as stderr:
        try:
            process = subprocess.run(
                command,
                stdout=stdout,
                stderr=stderr,
                timeout=int(timeout),
                env={**os.environ, "PYTHONPATH": "/opt/bughunter:/repo:/repo/src"},
            )
            status = process.returncode if process.returncode >= 0 else 128 - process.returncode
        except subprocess.TimeoutExpired:
            status = 124
            timed_out = True
        elapsed = time.monotonic() - start
        report = None
        if not timed_out:
            try:
                with report_file.open("rb") as stream:
                    raw = stream.read(REPORT_LIMIT + 1)
                if len(raw) <= REPORT_LIMIT:
                    report = json.loads(raw)
                    if test_file == "coverage":
                        from coverage import Coverage

                        data = Coverage(data_file="/tmp/.coverage", source=["/repo"])
                        data.load()
                        output = Path("/tmp/coverage.json")
                        data.json_report(outfile=str(output))
                        report["coverage"] = json.loads(output.read_bytes())["files"]
            except (ValueError, OSError):
                pass
        stdout.seek(0)
        stderr.seek(0)
        print(
            json.dumps(
                {
                    "stdout": stdout.read(OUTPUT_LIMIT).decode(errors="replace"),
                    "stderr": stderr.read(OUTPUT_LIMIT).decode(errors="replace"),
                    "exit_code": status,
                    "duration_seconds": elapsed,
                    "timed_out": timed_out,
                    "report": report,
                }
            )
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
