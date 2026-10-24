from contextlib import redirect_stdout
import copy
import io
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import bench
import loaded_comparison as loaded


class LoadedComparisonTests(unittest.TestCase):
    def record(self):
        return {
            "prompt": {"tokens": [1, 2]},
            "generated": {"tokens": [3, 4], "text": "ok", "byte_count": 2,
                          "token_count": 2, "finish_reason": "budget_reached"},
            "config": {"context_capacity": 32, "prefill_chunk": 2, "requested_backends": "metal,reference"},
        }

    def test_orders_are_balanced_and_adjacent(self):
        orders = loaded.pair_orders(8)
        self.assertEqual(orders, [("before", "after"), ("after", "before")] * 4)
        with self.assertRaises(ValueError):
            loaded.pair_orders(7)

    def test_correctness_is_not_replaced_by_matching_counts(self):
        baseline = self.record()
        self.assertTrue(loaded.same_work(baseline, copy.deepcopy(baseline), 2))
        for field, value in [("tokens", [3, 5]), ("text", "wrong"), ("byte_count", 3),
                             ("finish_reason", "cancelled"), ("token_count", 1)]:
            candidate = copy.deepcopy(baseline)
            candidate["generated"][field] = value
            self.assertFalse(loaded.same_work(baseline, candidate, 2), field)
        candidate = copy.deepcopy(baseline)
        candidate["prompt"]["tokens"] = [2, 1]
        self.assertFalse(loaded.same_work(baseline, candidate, 2))
        candidate = copy.deepcopy(baseline)
        candidate["config"]["prefill_chunk"] = 1
        self.assertFalse(loaded.same_work(baseline, candidate, 2))
        self.assertFalse(loaded.same_work({}, {}, 2))

    def test_paired_interval_and_missing_samples_are_explicit(self):
        result = loaded.paired_summary([(2.0, 1.0)] * 8)
        self.assertEqual(result["n"], 8)
        self.assertEqual(result["median_after_over_before"], 0.5)
        self.assertEqual(result["bootstrap_95_percent_interval"], [0.5, 0.5])
        missing = loaded.paired_summary([(None, 1.0), (0.0, 1.0)])
        self.assertEqual(missing["n"], 0)
        self.assertEqual(missing["missing_pairs"], [0, 1])
        self.assertIsNone(missing["median_after_over_before"])

    def test_short_soak_or_unbalanced_repetitions_are_refused(self):
        loaded.validate_policy(8, 90)
        for repetitions, soak in [(4, 90), (7, 90), (8, 89), (8, float("nan"))]:
            with self.assertRaises(ValueError):
                loaded.validate_policy(repetitions, soak)

    def exercise_command(self, directory, mismatch=False, change_resource=False):
        root = Path(directory)
        for name in ("before", "after", "model.gguf", "prompt.txt"):
            (root / name).write_text(name)
        bundle = root / "Test.bundle"
        bundle.mkdir()
        shader = bundle / "shader.metal"
        shader.write_text("original")
        args = SimpleNamespace(
            before=str(root / "before"), after=str(root / "after"), models=[str(root / "model.gguf")],
            prompt=str(root / "prompt.txt"), output=str(root / "result.json"), repetitions=6,
            soak=90, tokens=2, context=32, batch=2, decode_batch=8, timeout=120,
            backends="bnns,reference")
        fake = SimpleNamespace(
            Refusal=RuntimeError, BASALT_ROOT=root, RESULTS=root, __file__=__file__,
            sha256=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(),
            machine_fingerprint=lambda: "test-machine", git_commit=lambda p: "test-commit",
            read_die_state=lambda: {"load_1": 100, "thermal_state": "nominal"})

        def runner(argv, **kwargs):
            self.assertEqual(argv[argv.index("--backends") + 1], args.backends)
            record = self.record()
            record["config"]["requested_backends"] = args.backends
            if Path(argv[2]) == Path(args.after).resolve():
                if mismatch:
                    record["generated"]["tokens"] = [3, 5]
                if change_resource:
                    shader.write_text("changed")
            record["timing"] = {"process_seconds": 1, "generation_seconds": .5,
                                 "decode_step_seconds": [.2], "time_to_first_token_seconds": .3}
            Path(argv[argv.index("--json") + 1]).write_text(json.dumps(record))
            return SimpleNamespace(returncode=0, stderr="123 peak memory footprint", stdout="")

        clock = iter(range(0, 1000000, 100))
        with patch.object(loaded, "execute", side_effect=runner), \
             patch.object(loaded.time, "monotonic", side_effect=lambda: next(clock)), \
             redirect_stdout(io.StringIO()):
            loaded.command_compare_loaded(args, fake)
        return json.loads((root / "result.json").read_text())

    def test_busy_command_is_labeled_and_soaks_both_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.exercise_command(directory)
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["valid_for_quiet_absolute_claims"])
        self.assertIsNone(report["energy_comparison"])
        self.assertTrue(report["artifacts_stable"])
        self.assertEqual(len(report["warmup_runs"]), 2)
        self.assertEqual(len(report["pairs"]), 6)
        self.assertEqual(report["metrics"]["gpu_decode_seconds"]["n"], 0)
        self.assertEqual(report["metrics"]["gpu_decode_seconds"]["before"], {"n": 0})
        self.assertEqual(report["pairs"][0]["before"]["state_before"]["load_1"], 100)

    def test_command_refuses_wrong_tokens_before_publishing_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "identical"):
                self.exercise_command(directory, mismatch=True)
            report = json.loads((Path(directory) / "result.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertNotIn("metrics", report)

    def test_resource_change_refuses_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "artifact changed"):
                self.exercise_command(directory, change_resource=True)
            report = json.loads((Path(directory) / "result.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertNotIn("metrics", report)

    def test_timeout_stops_owned_wrapper_and_inference_group(self):
        for stubborn in (False, True):
            with self.subTest(stubborn=stubborn), \
                 patch.object(loaded.subprocess, "Popen") as factory, \
                 patch.object(loaded.os, "killpg") as kill:
                process = factory.return_value
                process.pid = 12345
                expired = loaded.subprocess.TimeoutExpired("test", 1)
                process.communicate.side_effect = ([expired, expired, ("", "")] if stubborn
                                                   else [expired, ("", "")])
                with self.assertRaises(loaded.subprocess.TimeoutExpired):
                    loaded.execute(["test"], cwd="/tmp", timeout=1)
                expected = [call(12345, loaded.signal.SIGTERM)]
                if stubborn:
                    expected.append(call(12345, loaded.signal.SIGKILL))
                self.assertEqual(kill.call_args_list, expected)
                self.assertTrue(factory.call_args.kwargs["start_new_session"])

    def test_existing_quiet_gate_still_refuses_high_load(self):
        state = {"load_1": 100, "thermal_state": "nominal", "low_power_mode": False,
                 "power_source": "ac", "cpu_speed_limit": "100", "probe_ns": 100}
        self.assertTrue(any("load average" in reason for reason in bench.gate(state, None)))
        loaded.validate_policy(8, 90)  # Shared-load policy has no idle-floor calibration prerequisite.

    def test_missing_resource_counter_is_not_reported_as_zero(self):
        self.assertIsNone(loaded.time_counter("unavailable", "peak memory footprint"))
        self.assertEqual(loaded.time_counter("123 peak memory footprint\n456 peak memory footprint", "peak memory footprint"), 456)


if __name__ == "__main__":
    unittest.main()
