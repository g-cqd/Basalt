#!/usr/bin/env python3
"""Regression checks for the gate's coverage report; no model or device required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class TestReportTests(unittest.TestCase):
    def report(self, events, *options):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text("".join(json.dumps({"payload": event}) + "\n" for event in events))
            return subprocess.run(
                [sys.executable, str(Path(__file__).with_name("test-report.py")), str(path), *options],
                capture_output=True, text=True, check=False,
            )

    def test_mixed_skips_name_standalone_tests_without_misclassifying_them(self):
        suite = "BasaltMetalTests.MetalHybridAttributionTests"
        member = suite + "/attribution()"
        capability = "BasaltANETests.ANEGraphBackendTests/unavailableRuntime()"
        result = self.report([
            {"kind": "testSkipped", "testID": suite},
            {"kind": "testSkipped", "testID": member},
            {"kind": "testSkipped", "testID": capability},
        ])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("skipped 2", result.stdout)
        self.assertIn("\n  " + suite + "\n", result.stdout)
        self.assertIn("\n  " + capability + "\n", result.stdout)
        self.assertNotIn("\n  " + member + "\n", result.stdout)
        self.assertNotIn("skipped as measurement only", result.stdout)

    def test_require_none_distinguishes_skips_from_fixture_cancellations(self):
        for kind, status in [("testSkipped", 0), ("testCancelled", 1)]:
            with self.subTest(kind=kind):
                result = self.report([{"kind": kind, "testID": "Tests.Suite/example()"}], "--require-none")
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertIn("Tests.Suite/example()", result.stdout)

    def test_complete_check_refuses_missing_run_end_and_names_unfinished_tests(self):
        result = self.report([
            {"kind": "runStarted"},
            {"kind": "testStarted", "testID": "Tests.Suite/unfinished()"},
        ], "--require-complete")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("unfinished()", result.stdout)

    def test_complete_check_refuses_empty_stream_and_unknown_issues(self):
        for events in [[], [
            {"kind": "runStarted"},
            {"kind": "issueRecorded", "testID": "Tests.Suite/broken()", "issue": {"isKnown": False}},
            {"kind": "runEnded"},
        ]]:
            with self.subTest(events=events):
                result = self.report(events, "--require-complete")
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_complete_check_keeps_known_issues_and_fixture_cancellations_visible(self):
        result = self.report([
            {"kind": "runStarted"},
            {"kind": "testStarted", "testID": "Tests.Suite/fixture()"},
            {"kind": "testCancelled", "testID": "Tests.Suite/fixture()"},
            {"kind": "testEnded", "testID": "Tests.Suite/fixture()"},
            {"kind": "issueRecorded", "issue": {"isKnown": True}},
            {"kind": "runEnded"},
        ], "--require-complete")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("known issues 1", result.stdout)
        self.assertIn("cancelled 1", result.stdout)


if __name__ == "__main__":
    unittest.main()
