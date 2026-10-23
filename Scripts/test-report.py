#!/usr/bin/env python3
"""Says what a test run did not test.

Reads the Swift Testing event stream a run wrote (`swift test --event-stream-output-path FILE
--event-stream-version 0`) and prints how many tests and test cases were cancelled, which the console summary
folds into "passed". Cancellation often means an absent fixture; consult the test's diagnostic for the reason.
Conditional skips include unavailable capabilities and measurement-only suites (`BASALT_MEASURE=1` runs the latter).
Both skipped suites and individually skipped tests are named so coverage exclusions stay visible.

    Scripts/test-report.py EVENTS.jsonl [--require-none]

`--require-none` exits 1 when anything was cancelled, for a machine that is supposed to hold every fixture.
Exit: 0, or 1 under --require-none with cancellations, or 2 for an unreadable stream.
"""
import json
import sys


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--require-none" in sys.argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    started: dict[str, str] = {}
    cancelled_tests: set[str] = set()
    cancelled_cases = 0
    skipped: set[str] = set()
    failed: set[str] = set()
    known = 0
    try:
        for line in open(args[0], encoding="utf-8"):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            payload = event.get("payload", {})
            kind = payload.get("kind")
            test = payload.get("testID", "")
            if kind == "testStarted":
                started[test] = test
            elif kind == "testCancelled":
                cancelled_tests.add(test)
            elif kind == "testSkipped":
                skipped.add(test)
            elif kind == "testCaseCancelled":
                cancelled_cases += 1
                cancelled_tests.add(test)
            elif kind == "issueRecorded":
                if payload.get("issue", {}).get("isKnown"):
                    known += 1
                else:
                    failed.add(test)
    except OSError as error:
        print(f"cannot read {args[0]}: {error}", file=sys.stderr)
        return 2
    skipped_tests = {name for name in skipped if "/" in name}
    print(
        f"tests started {len(started)}, cancelled {len(cancelled_tests)} "
        f"({cancelled_cases} individual cases), known issues {known}, failing {len(failed)}, "
        f"skipped {len(skipped_tests)}"
    )
    # Collapse members of skipped suites, but keep individually skipped capability tests visible.
    if skipped:
        skipped_suites = skipped - skipped_tests
        standalone = {name for name in skipped_tests if name.split("/", 1)[0] not in skipped_suites}
        print("skipped tests/suites (measurement probes use BASALT_MEASURE=1):")
        for name in sorted(skipped_suites | standalone):
            print(f"  {name}")
    if cancelled_tests:
        print("cancelled tests (see diagnostics; missing fixtures: Scripts/fixtures.sh):")
        for name in sorted(cancelled_tests)[:40]:
            print(f"  {name}")
        if len(cancelled_tests) > 40:
            print(f"  ... and {len(cancelled_tests) - 40} more")
    return 1 if strict and cancelled_tests else 0


if __name__ == "__main__":
    sys.exit(main())
