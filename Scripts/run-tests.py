#!/usr/bin/env python3
"""Run release tests, retaining console/events/status even when a target crashes.

Additional arguments are forwarded to `swift test`. --output selects an artifact directory;
otherwise a fresh directory under the system temporary directory is retained and printed.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args, flags = parser.parse_known_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="basalt-tests-"))
    output = output.resolve()
    if args.output is not None:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"artifact directory already exists: {output}")
    # Never overwrite the evidence of an earlier run.
    console = output / "console.log"
    # Do not request extra xUnit output: this toolchain failed XML merging after all targets
    # completed successfully. Runner status and complete event records are both mandatory.
    command = ["swift", "test", "-c", "release", "--enable-testable-imports", *flags,
               "--event-stream-output-path", str(output / "events.jsonl"),
               "--event-stream-version", "0"]
    print(f"test artifacts: {output}", flush=True)
    started = datetime.now(timezone.utc).isoformat()
    with console.open("xb") as log:
        try:
            result = subprocess.run(
                command, cwd=Path(__file__).resolve().parent.parent,
                stdout=log, stderr=subprocess.STDOUT, check=False)
            status = result.returncode
        except OSError as error:
            log.write(f"could not launch tests: {error}\n".encode())
            status = 127
    with console.open("rb") as log:
        shutil.copyfileobj(log, sys.stdout.buffer)
    sys.stdout.flush()
    report = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("test-report.py")),
         str(output / "events.jsonl"), "--require-complete"], check=False)
    summary = {"command": command, "started_at": started,
               "finished_at": datetime.now(timezone.utc).isoformat(),
               "runner_returncode": status, "report_returncode": report.returncode}
    (output / "status.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"test runner exit {status}; report exit {report.returncode}; artifacts: {output}", flush=True)
    code = status if status else report.returncode
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main())
