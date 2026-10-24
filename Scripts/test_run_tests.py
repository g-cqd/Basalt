#!/usr/bin/env python3
"""Exercise the actual gate launcher without a compiler or model fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RunTestsTests(unittest.TestCase):
    def run_fixture(self, status, complete=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            swift = root / "swift"
            swift.write_text(
                "#!/usr/bin/env python3\nimport json,sys,os,signal\n"
                "from pathlib import Path\n"
                "path=Path(sys.argv[sys.argv.index('--event-stream-output-path')+1])\n"
                "events=[{'kind':'runStarted'}]\n"
                + ("events.append({'kind':'runEnded'})\n" if complete else "")
                + "path.write_text(''.join(json.dumps({'payload':e})+'\\n' for e in events))\n"
                "print('fixture stdout')\nprint('fixture stderr',file=sys.stderr)\n"
                + (f"os.kill(os.getpid(),{-status})\n" if status < 0 else f"sys.exit({status})\n"))
            swift.chmod(0o700)
            output = root / "artifacts"
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ["PATH"])
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("run-tests.py")), "--output", str(output)],
                env=env, capture_output=True, text=True, check=False)
            summary = json.loads((output / "status.json").read_text())
            log = (output / "console.log").read_text()
            return result, summary, log

    def test_success_keeps_complete_output_and_status(self):
        result, summary, log = self.run_fixture(0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(summary["runner_returncode"], 0)
        self.assertEqual(summary["report_returncode"], 0)
        self.assertIn("fixture stdout", log)
        self.assertIn("fixture stderr", log)

    def test_runner_failure_is_preserved_even_when_report_passes(self):
        result, summary, _ = self.run_fixture(23)
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertEqual(summary["runner_returncode"], 23)
        self.assertEqual(summary["report_returncode"], 0)

    def test_zero_exit_without_completion_is_not_green(self):
        result, summary, _ = self.run_fixture(0, complete=False)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(summary["runner_returncode"], 0)
        self.assertEqual(summary["report_returncode"], 1)

    def test_signal_is_recorded_and_propagated(self):
        result, summary, _ = self.run_fixture(-15)
        self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
        self.assertEqual(summary["runner_returncode"], -15)


if __name__ == "__main__":
    unittest.main()
