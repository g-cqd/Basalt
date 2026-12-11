"""Unit tests for the SwiftSE scanner and harness pieces that need no package or model:
python3 -m unittest discover -s Benchmarks/SwiftSE"""
import unittest
from pathlib import Path

from swiftscan import code_mask, functions, replace_body
from swiftse import Task, answer_body, prompt, split_of, MARKER


def masked(source: str) -> str:
    return "".join(c if code else "·" for c, code in zip(source, code_mask(source)))


class CodeMaskTests(unittest.TestCase):
    def test_comments_and_strings_are_not_code(self):
        source = 'let a = "{" // }\n/* { /* } */ } */ let b = 1'
        self.assertEqual(masked(source).count("{"), 0)
        self.assertIn("let b = 1", masked(source))

    def test_interpolations_are_code_and_nest(self):
        source = 'let s = "x\\(f("}", { 1 }))y"'
        self.assertEqual(masked(source).count("{"), 1)  # the closure's brace, inside the interpolation
        self.assertEqual(masked(source).count("}"), 1)

    def test_multiline_and_raw_strings(self):
        source = 'let a = """\n{ " \\(x) }\n"""\nlet b = #"\\(not) { "# + c'
        text = masked(source)
        self.assertEqual(text.count("{"), 0)
        self.assertIn("x", text)  # the interpolation in the multi-line string is code
        self.assertNotIn("not", text)  # `\(` is not an interpolation in a raw string
        self.assertIn("+ c", text)


class FunctionScanTests(unittest.TestCase):
    SOURCE = '''
protocol P {
    func requirement() -> Int
    func other(_ x: Int)
}

struct S {
    /// Doc with a brace { in it.
    @inlinable
    public static func generic<T: Sequence>(_ items: T) -> [T.Element]
        where T.Element: Equatable {
        let label = "}"
        return items.filter { $0 == $0 }
    }

    func nested() -> Int {
        func inner() -> Int { 1 }
        return inner()
    }
}
'''

    def test_finds_bodies_and_skips_requirements(self):
        found = functions(self.SOURCE)
        self.assertEqual([f.name for f in found], ["generic", "nested", "inner"])
        generic = found[0]
        self.assertTrue(generic.signature(self.SOURCE).startswith("func generic<T: Sequence>"))
        self.assertIn("where T.Element: Equatable", generic.signature(self.SOURCE))
        self.assertIn('let label = "}"', generic.body(self.SOURCE))
        self.assertTrue(generic.body(self.SOURCE).rstrip().endswith("}"))  # the closure's brace, not the body's
        self.assertEqual(found[0].depth, 1)
        self.assertEqual(found[2].depth, 2)

    def test_replace_body_keeps_the_signature(self):
        generic = functions(self.SOURCE)[0]
        replaced = replace_body(self.SOURCE, generic, " return [] ")
        self.assertIn("where T.Element: Equatable { return [] }", replaced)
        self.assertEqual([f.name for f in functions(replaced)], ["generic", "nested", "inner"])


class ContextTests(unittest.TestCase):
    def test_types_from_other_files_are_outlined_and_own_types_are_not(self):
        import tempfile
        from context import ModuleIndex
        root = Path(tempfile.mkdtemp())
        (root / "Limits.swift").write_text(
            "/// Doc.\npublic struct Limits {\n    public var maximum: Int\n"
            "    func check(_ x: Int) -> Bool {\n        x < maximum\n    }\n}\n")
        (root / "Unused.swift").write_text("struct Unused { var x = 1 }\n")
        main = root / "Main.swift"
        main.write_text("struct Local {}\nfunc f(_ l: Limits) -> Local { // Unused in a comment\n    Local()\n}\n")
        context = ModuleIndex(root).context(main, main.read_text())
        self.assertIn("public struct Limits {", context)
        self.assertIn("func check(_ x: Int) -> Bool { … }", context)
        self.assertNotIn("x < maximum", context)
        self.assertNotIn("Doc.", context)
        self.assertNotIn("Unused", context)
        self.assertNotIn("struct Local", context)


class ReapTests(unittest.TestCase):
    def test_a_helper_from_the_package_is_killed_and_others_are_not(self):
        import os
        import subprocess
        import sys
        import tempfile
        import time
        from swiftse import reap
        root = Path(os.path.realpath(tempfile.mkdtemp()))
        mine, other = root / "pkg", root / "other"

        def helper(package: Path) -> subprocess.Popen:
            # The command line of a real helper: its name, then a path inside the package.
            return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "swiftpm-testing-helper",
                                     "--test-bundle-path", f"{package}/.build/Tests.xctest"])

        stray, bystander = helper(mine), helper(other)
        try:
            time.sleep(0.3)
            reap(mine)
            time.sleep(0.3)
            self.assertIsNotNone(stray.poll(), "the package's helper survived")
            self.assertIsNone(bystander.poll(), "another package's helper was killed")
        finally:
            for process in (stray, bystander):
                if process.poll() is None:
                    process.kill()


class LikelihoodTests(unittest.TestCase):
    def test_the_reply_is_the_original_function_and_the_body_range_is_exact(self):
        from swiftse import body_tokens, reference_reply
        source = "struct S {\n    func f(_ x: Int) -> Int {\n        x + 1\n    }\n}\n"
        function = functions(source)[0]
        reply, start, end = reference_reply(source, function)
        self.assertTrue(reply.startswith("```swift\nfunc f(_ x: Int) -> Int {"))
        self.assertTrue(reply.endswith("}\n```"))
        self.assertEqual(reply[start:end], "\n        x + 1\n    ")
        pieces = ["```", "swift", "\n", "func", " f", "(_ x: Int) -> Int {", "\n        x", " + 1", "\n    }", "\n```"]
        self.assertEqual("".join(pieces), reply)
        # A token that starts in the body and runs into the closing brace counts: knowing where the body ends is part of
        # writing it.
        self.assertEqual([pieces[i] for i in body_tokens(pieces, start, end)], ["\n        x", " + 1", "\n    }"])


class DiagnosticsTests(unittest.TestCase):
    def test_coloured_errors_are_found_once_and_invocations_skipped(self):
        from swiftse import diagnostics
        output = ("/p/Sources/M/A.swift:76:41: \x1b[1;31merror: \x1b[1;39mvalue of type 'L' has no member 't'\x1b[0;0m\n"
                  "    |      `- \x1b[1;31merror: \x1b[1;39mvalue of type 'L' has no member 't'\x1b[0;0m\n"
                  "/p/Sources/M/A.swift:76:41: error: value of type 'L' has no member 't'\n"
                  "/usr/bin/swift-frontend -frontend -c /p/Sources/M/A.swift: error: x\n"
                  "error: Build failed\n")
        self.assertEqual(diagnostics(output), "/p/Sources/M/A.swift:76:41: error: value of type 'L' has no member 't'")


class HarnessTests(unittest.TestCase):
    def test_split_is_stable_and_roughly_proportional(self):
        ids = [f"M/f{i}.swift::g#0" for i in range(1000)]
        self.assertEqual([split_of(i) for i in ids], [split_of(i) for i in ids])
        confirm = sum(split_of(i) == "confirm" for i in ids)
        self.assertTrue(330 < confirm < 470, confirm)

    def test_answer_body_takes_the_named_function_from_the_last_block(self):
        answer = ("Thinking aloud.\n```swift\nfunc f() -> Int { 0 }\n```\nFixed:\n"
                  "```swift\npublic func f() -> Int {\n    let s = \"}\"\n    return 2\n}\n```")
        self.assertEqual(answer_body(answer, "f").strip(), 'let s = "}"\n    return 2')
        self.assertIsNone(answer_body("```swift\nfunc g() {}\n```", "f"))
        self.assertEqual(answer_body("func f() { 3 }", "f").strip(), "3")  # no fence at all

    def test_prompt_marks_the_body_and_keeps_the_signature(self):
        source = "import Foundation\n\nstruct S {\n    func f(_ x: Int) -> Int {\n        x + 1\n    }\n}\n"
        function = functions(source)[0]
        task = Task(id="M/S.swift::f#0", module="M", file="Sources/M/S.swift", name="f", occurrence=0,
                    body_lines=1, body_sha="", split="dev")
        text = prompt(task, source, function)
        self.assertIn("func f(_ x: Int) -> Int {\n        " + MARKER, text)
        self.assertNotIn("x + 1", text)
        self.assertIn("struct S {", text)  # the whole file
        self.assertNotIn("// …", text)

    def test_a_long_file_is_cut_to_a_window_with_its_imports(self):
        import swiftse
        before = "\n".join(f"let b{i} = {i}" for i in range(swiftse.WHOLE_FILE_LINES))
        after = "\n".join(f"let a{i} = {i}" for i in range(swiftse.WHOLE_FILE_LINES))
        source = f"import Foundation\n{before}\nfunc f() -> Int {{\n    1\n}}\n{after}\n"
        function = functions(source)[0]
        task = Task(id="M/L.swift::f#0", module="M", file="Sources/M/L.swift", name="f", occurrence=0,
                    body_lines=1, body_sha="", split="dev")
        text = prompt(task, source, function)
        self.assertIn("import Foundation\n// …", text)
        self.assertIn(MARKER, text)
        self.assertNotIn("let b0 = 0", text)  # far before the function
        self.assertNotIn(f"let a{swiftse.WHOLE_FILE_LINES - 1} =", text)  # far after it
        self.assertIn(f"let b{swiftse.WHOLE_FILE_LINES - 1} =", text)  # right before it


if __name__ == "__main__":
    unittest.main()


class DiagnosticsFallbackTests(unittest.TestCase):
    def test_top_level_error_and_tail_fallback_never_return_empty(self) -> None:
        import swiftse
        self.assertIn("error: link command failed", swiftse.diagnostics("info\nerror: link command failed\n"))
        self.assertIn("Undefined symbols", swiftse.diagnostics("Undefined symbols for architecture arm64:\n  _foo"))
        self.assertEqual(swiftse.diagnostics("some unexpected tool failure without marker\n"),
                         "some unexpected tool failure without marker")

    def test_v3_prompt_states_strict_swift6_rules_and_v2_omits_them(self) -> None:
        import swiftse
        source = "func add(_ a: Int, _ b: Int) -> Int {\n    a + b\n}\n"
        fn = functions(source)[0]
        task = Task(id="M/A.swift::add#0", module="M", file="Sources/M/A.swift", name="add", occurrence=0,
                    body_lines=1, body_sha="", split="dev")
        v3 = prompt(task, source, fn)
        v2 = prompt(task, source, fn, version="v2")
        self.assertIn("strictMemorySafety", v3)
        self.assertIn("warnings-as-errors", v3)
        self.assertIn("Explicit integer conversions", v3)
        self.assertNotIn("strictMemorySafety", v2)

    def test_commits_build_commands_target_only_touched_targets(self) -> None:
        import swiftse_commits
        cmds = swiftse_commits.build_commands(["AemiKernelTests", "AemiRuntimeTests"])
        self.assertEqual(len(cmds), 2)
        self.assertNotIn("--build-tests", cmds[0])
        self.assertEqual(cmds[0][-2:], ["--target", "AemiKernelTests"])
        self.assertEqual(cmds[1][-2:], ["--target", "AemiRuntimeTests"])
        self.assertEqual(swiftse_commits.build_commands([]), [swiftse_commits.BUILD])

    def test_commits_write_local_mirrors_generates_swiftpm_v1_schema(self) -> None:
        import json
        import subprocess
        import tempfile
        from pathlib import Path
        import swiftse_commits
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            sibling = root / "SamplePkg"
            clone = Path(tmp) / "clone"
            sibling.mkdir(parents=True)
            clone.mkdir(parents=True)
            subprocess.run(["git", "init", "-q", str(sibling)], check=True)
            subprocess.run(["git", "-C", str(sibling), "remote", "add", "origin", "https://example.invalid/org/SamplePkg.git"], check=True)
            swiftse_commits.write_local_mirrors(clone, root)
            mirrors_file = clone / ".swiftpm" / "configuration" / "mirrors.json"
            self.assertTrue(mirrors_file.is_file())
            doc = json.loads(mirrors_file.read_text())
            self.assertEqual(doc["version"], 1)
            originals = {e["original"] for e in doc["object"]}
            self.assertEqual(originals, {"https://example.invalid/org/SamplePkg.git", "https://example.invalid/org/SamplePkg"})
            self.assertTrue(all(e["mirror"].startswith("file://") for e in doc["object"]))

    def test_commits_apply_edits_handles_backticks_fenced_unclosed_and_new_file_comment(self) -> None:
        import tempfile
        from pathlib import Path
        import swiftse_commits
        with tempfile.TemporaryDirectory() as tmp:
            clone = Path(tmp)
            # Unclosed fenced ```swift block + comment-only SEARCH for a brand-new file
            answer = (
                "```swift\n"
                "`Sources/M/New.swift`\n"
                "<<<<<<< SEARCH\n"
                "// File does not exist yet\n"
                "=======\n"
                "public let answer = 42\n"
                "```\n"
            )
            count, err = swiftse_commits.apply_edits(clone, answer, {"Sources/M/New.swift"})
            self.assertIsNone(err)
            self.assertEqual(count, 1)
            self.assertEqual((clone / "Sources/M/New.swift").read_text(), "public let answer = 42\n")

    def test_repair_prompt_includes_diagnostics_and_v3_rules(self) -> None:
        import swiftse
        task = Task(id="M/A.swift::add#0", module="M", file="Sources/M/A.swift", name="add", occurrence=0,
                    body_lines=1, body_sha="", split="dev")
        text = swiftse.repair_prompt(task, "func add() -> Int { 1 }", "compile_error", "error: missing return")
        self.assertIn("compilation error", text)
        self.assertIn("error: missing return", text)
        self.assertIn("strictMemorySafety", text)

    def test_check_with_repairs_feeds_compiler_error_and_recovers(self) -> None:
        import tempfile
        from pathlib import Path
        from unittest import mock
        import client
        import swiftse
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp)
            src = pkg / "Sources" / "M" / "A.swift"
            src.parent.mkdir(parents=True)
            original = "func add(_ a: Int, _ b: Int) -> Int {\n    a + b\n}\n"
            src.write_text(original)
            fn = functions(original)[0]
            task = Task(id="M/A.swift::add#0", module="M", file="Sources/M/A.swift", name="add", occurrence=0,
                        body_lines=1, body_sha="", split="dev")
            calls = iter([("compile_error", "error: type mismatch", 1.0, 0.0), ("pass", "", 0.5, 0.2)])
            repaired_reply = {
                "choices": [{"finish_reason": "stop", "message": {"content": "```swift\nfunc add(_ a: Int, _ b: Int) -> Int {\n    a + b\n}\n```"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12},
            }
            with mock.patch.object(swiftse, "build_and_test", side_effect=lambda *_: next(calls)), \
                 mock.patch.object(client, "complete", return_value=repaired_reply) as comp:
                res = swiftse.check_with_repairs(
                    pkg, task, original, fn,
                    "```swift\nfunc add(_ a: Int, _ b: Int) -> Int { return \"bad\" }\n```",
                    sample_seed=0, repair_turns=1, sampling=client.Sampling(temperature=0),
                )
            self.assertEqual(res["outcome"], "pass")
            self.assertEqual(res["initial_outcome"], "compile_error")
            self.assertEqual(res["repair_turns"], 1)
            self.assertEqual(comp.call_count, 1)
            self.assertIn("error: type mismatch", comp.call_args.args[1])
            self.assertEqual(src.read_text(), original)



