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


if __name__ == "__main__":
    unittest.main()
