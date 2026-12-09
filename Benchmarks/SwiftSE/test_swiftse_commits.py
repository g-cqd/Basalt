"""Unit tests for SwiftSE-Commits and the scrubber: python3 -m unittest discover -s Benchmarks/SwiftSE"""
import tempfile
import unittest
from pathlib import Path

import json
import os

from scrub import is_work_session, scrub
from swiftse_commits import apply_edits, test_targets


class ScrubTests(unittest.TestCase):
    TERMS = ["Jane Example", "Example", "acmecorp", "jexample"]

    def test_identity_terms_paths_and_hosts_go(self):
        text = ("Jane Example asked from /Users/jexample/Developer/acmecorp-ios on box.local "
                "(jane@example.org, 10.0.0.7): fix the parser")
        out = scrub(text, self.TERMS)
        for gone in ["Jane", "Example", "jexample", "acmecorp", "box.local", "jane@example.org", "10.0.0.7"]:
            self.assertNotIn(gone.lower(), out.lower())
        self.assertIn("~/Developer/", out)
        self.assertNotIn("ci-runner", scrub("evidence at /Users/ci-runner\nnext", []))
        self.assertIn("fix the parser", out)

    def test_credentials_go_and_code_stays(self):
        text = ("use token=abc123secret and ghp_" + "a" * 36 + " then call JSONDecoder().decode(Model.self, "
                "from: data) in Sources/AemiJSON/Decoder.swift; key " + "Zx9" * 15)
        out = scrub(text, [])
        self.assertNotIn("abc123secret", out)
        self.assertNotIn("ghp_", out)
        self.assertNotIn("Zx9Zx9Zx9", out)
        self.assertIn("JSONDecoder().decode(Model.self, from: data)", out)
        self.assertIn("Sources/AemiJSON/Decoder.swift", out)

    def test_the_public_handle_stays(self):
        self.assertIn("github.com/g-cqd/Basalt", scrub("see github.com/g-cqd/Basalt", []))


class WorkSessionTests(unittest.TestCase):
    def test_work_folders_and_work_named_copies_are_excluded_and_the_home_name_is_not(self):
        home = os.path.expanduser("~").replace("/", "-").lstrip("-")
        user = home.split("-")[-1]
        config = Path(tempfile.mkdtemp()) / "sides.json"
        config.write_text(json.dumps({"sides": {
            "personal": {"forbidden": ["acmecorp", user]},
            "company": {"folders": ["~/Developer/acmecorp"]}}}))
        self.assertTrue(is_work_session(f"{home}-Developer-acmecorp-ios", config))
        self.assertTrue(is_work_session(f"{home}-Downloads-acmecorp", config))
        self.assertFalse(is_work_session(f"{home}-Developer-g-cqd-Basalt", config))
        self.assertFalse(is_work_session(home, config))


class EditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "Sources/M").mkdir(parents=True)
        (self.root / "Sources/M/A.swift").write_text("struct A {\n    func f() -> Int {\n        1\n    }  \n}\n")

    def test_exact_and_trailing_whitespace_tolerant_replacements(self):
        answer = ("Sources/M/A.swift\n<<<<<<< SEARCH\n    func f() -> Int {\n        1\n    }\n=======\n"
                  "    func f() -> Int {\n        2\n    }\n>>>>>>> REPLACE\n")
        applied, error = apply_edits(self.root, answer, {"Sources/M/A.swift"})
        self.assertEqual((applied, error), (1, None))
        self.assertIn("        2\n", (self.root / "Sources/M/A.swift").read_text())

    def test_new_files_and_refusals(self):
        create = "Sources/M/B.swift\n<<<<<<< SEARCH\n=======\nstruct B {}\n>>>>>>> REPLACE"
        self.assertEqual(apply_edits(self.root, create, {"Sources/M/B.swift"}), (1, None))
        self.assertEqual((self.root / "Sources/M/B.swift").read_text(), "struct B {}\n")
        outside = "Tests/MTests/T.swift\n<<<<<<< SEARCH\n=======\nx\n>>>>>>> REPLACE"
        self.assertIn("outside the task", apply_edits(self.root, outside, {"Sources/M/A.swift"})[1])
        missing = "Sources/M/A.swift\n<<<<<<< SEARCH\nnot there\n=======\ny\n>>>>>>> REPLACE"
        self.assertIn("not found", apply_edits(self.root, missing, {"Sources/M/A.swift"})[1])
        self.assertEqual(apply_edits(self.root, "no edits at all", {"Sources/M/A.swift"}), (0, "no SEARCH/REPLACE block"))

    def test_targets_come_from_test_paths(self):
        self.assertEqual(test_targets(["Tests/ATests/x.swift", "Tests/BTests/y/z.swift", "Tests/ATests/w.swift"]),
                         ["ATests", "BTests"])


if __name__ == "__main__":
    unittest.main()


class DependencyResolutionTests(unittest.TestCase):
    def test_detects_swiftpm_dependency_resolution_errors(self) -> None:
        import swiftse_commits
        self.assertTrue(swiftse_commits.is_dep_error(
            "error: Dependencies could not be resolved because root depends on 'swift-crypto'"))
        self.assertTrue(swiftse_commits.is_dep_error(
            "error: could not find the commit bd30a75a in https://github.com/g-cqd/Aemi.git"))
        self.assertFalse(swiftse_commits.is_dep_error(
            "Sources/Foo.swift:12:5: error: cannot find 'bar' in scope"))
