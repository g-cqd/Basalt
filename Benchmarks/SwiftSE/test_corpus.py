"""Tests for the likelihood corpus, the `completion` prompt style and the paired comparison."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import compare
import corpus
import swiftse
from swiftscan import functions

SOURCE = """import Foundation

struct Box {
    /// Twice the value.
    func double(_ x: Int) -> Int {
        let y = x * 2
        precondition(y >= 0)
        print(y)
        return y
    }
}
"""


class CompletionPromptTests(unittest.TestCase):
    def test_prompt_stops_at_the_brace_and_the_continuation_is_the_body(self) -> None:
        function = functions(SOURCE)[0]
        text, continuation, start, end = swiftse.completion_prompt(SOURCE, function)
        self.assertTrue(text.endswith("func double(_ x: Int) -> Int {"))
        self.assertEqual(continuation[start:end], function.body(SOURCE))
        self.assertEqual(text + continuation, SOURCE[:function.body_close + 1])

    def test_a_long_prefix_keeps_the_imports(self) -> None:
        source = "import Foundation\n" + "// filler\n" * 300 + SOURCE.split("\n", 1)[1]
        text, *_ = swiftse.completion_prompt(source, functions(source)[0], lines=20)
        self.assertTrue(text.startswith("import Foundation\n// …\n"))
        self.assertLessEqual(text.count("\n"), 22)


class CorpusTests(unittest.TestCase):
    def test_selection_is_not_biased_towards_one_split(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            package = Path(scratch) / "Pkg-0000000"
            module = package / "Sources" / "Mod"
            module.mkdir(parents=True)
            for index in range(60):
                (module / f"F{index}.swift").write_text(SOURCE.replace("x * 2", f"x * {index + 2}"))
            tasks = corpus.pick("Pkg", package, 40, 4, 40, set())
        self.assertEqual(len(tasks), 40)
        self.assertGreater(sum(task.split == "dev" for task in tasks), 12)
        self.assertGreater(sum(task.split == "confirm" for task in tasks), 6)
        self.assertTrue(all(task.package == "Pkg-0000000" for task in tasks))

    def test_identical_bodies_are_taken_once(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            package = Path(scratch) / "Pkg-0000000"
            (package / "Sources" / "Mod").mkdir(parents=True)
            for index in range(3):
                (package / "Sources" / "Mod" / f"F{index}.swift").write_text(SOURCE)
            self.assertEqual(len(corpus.pick("Pkg", package, 6, 4, 40, set())), 1)


class CompareTests(unittest.TestCase):
    def test_paired_changes(self) -> None:
        base = {"a": {"body_logprob_mean": -1.0, "body_logprob_sum": -10.0, "body_tokens": 10, "body_top_share": 0.8},
                "b": {"body_logprob_mean": -0.5, "body_logprob_sum": -5.0, "body_tokens": 10, "body_top_share": 0.9}}
        arm = {"a": {**base["a"], "body_logprob_mean": -1.1, "body_logprob_sum": -11.0},
               "b": {**base["b"], "body_logprob_mean": -0.6, "body_logprob_sum": -6.0}}
        result = compare.compare(base, arm)
        self.assertEqual((result["tasks"], result["down"], result["up"]), (2, 2, 0))
        self.assertAlmostEqual(result["mean"], -0.1)
        self.assertAlmostEqual(result["weighted"], -0.1)


if __name__ == "__main__":
    unittest.main()
