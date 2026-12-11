#!/usr/bin/env python3
"""SwiftSE-Commits: Swift tasks built from real commits — a request, the code before it, and the tests that came with it.

A task is a commit that changed one to three source files (at most 150 lines) together with tests. The model under
test sees the request (the commit message, or the prompt that led to it in an ask session), the complete source files
the commit touched as they were before it, and the commit's test changes; it replies with SEARCH/REPLACE edits. The
harness applies them at the commit's parent with the commit's tests checked out, builds, and runs the touched test
targets. Only commits whose tests fail at the parent (by a test failure or a compile error) and pass at the commit
become tasks, so a pass means the edits did what the commit did, as far as its tests can tell.

    swiftse_commits.py candidates --root ~/Developer/family --repos Aemi,AemiJSON --per-repo 6 --out cands.jsonl
    swiftse_commits.py validate --cands cands.jsonl --work /tmp/swiftse-commits --out tasks.jsonl
    swiftse_commits.py link --tasks tasks.jsonl --sessions ~/.local/state/ask/sessions
    swiftse_commits.py generate --tasks tasks.jsonl --work /tmp/swiftse-commits --split dev --out dev.jsonl
    swiftse_commits.py check --tasks tasks.jsonl --work /tmp/swiftse-commits --split dev --out dev.jsonl
    swiftse_commits.py score dev.jsonl

Scratch clones under --work are checked out and rewritten freely; the source repositories are only read. Tasks and
results hold commit messages and, once linked, session prompts: keep them outside every repository.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrub import identity_terms, is_work_session, scrub  # noqa: E402
from client import POLITE, Sampling, answered, generate_answers, wait_for_room  # noqa: E402
from swiftse import BUILD, diagnostics, reap, run_bounded, split_of  # noqa: E402

MAX_SOURCE_FILES = 3
MAX_SOURCE_LINES = 150


def git(repo: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


# MARK: - Candidates


def candidates(args: argparse.Namespace) -> None:
    root = Path(args.root).expanduser()
    repos = args.repos.split(",") if args.repos else sorted(p.name for p in root.iterdir())
    out = []
    for name in repos:
        repo = root / name
        if not ((repo / "Package.swift").is_file() and (repo / "Tests").is_dir() and (repo / ".git").exists()):
            continue
        log = git(repo, "log", "--no-merges", "--numstat", "--format=@%H %P", "--", ".")
        found = []
        commit, parents, stats = None, [], []

        def consider():
            if commit is None or len(parents) != 1:
                return
            paths = [path for _, _, path in stats]
            sources = [(a, b, p) for a, b, p in stats if p.startswith("Sources/") and p.endswith(".swift")]
            tests = [p for p in paths if p.startswith("Tests/") and p.endswith(".swift")]
            others = [p for p in paths if not (p.startswith(("Sources/", "Tests/")) and p.endswith(".swift"))]
            lines = sum(a + b for a, b, _ in sources)
            if 1 <= len(sources) <= MAX_SOURCE_FILES and lines <= MAX_SOURCE_LINES and tests and not others:
                found.append({"repo": name, "commit": commit, "parent": parents[0],
                              "sources": [p for _, _, p in sources], "tests": tests, "source_lines": lines})

        for line in log.splitlines():
            if line.startswith("@"):
                consider()
                head, *rest = line[1:].split()
                commit, parents, stats = head, rest, []
            elif line.strip():
                parts = line.split("\t")
                if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                    stats.append((int(parts[0]), int(parts[1]), parts[2]))
        consider()
        # A stable sample; `--newest` favours recent commits whose dependencies are still live.
        if getattr(args, "newest", False):
            pass  # `git log` is already newest-first
        else:
            found.sort(key=lambda c: hashlib.sha256(c["commit"].encode()).hexdigest())
        out.extend(found[:args.per_repo])
        print(f"[candidates] {name}: {len(found)} eligible, {min(len(found), args.per_repo)} taken")
    with open(args.out, "w") as handle:
        for candidate in out:
            handle.write(json.dumps(candidate) + "\n")
    print(f"[candidates] {len(out)} -> {args.out}")


# MARK: - Scratch clones, builds and tests


def write_local_mirrors(clone: Path, root: Path) -> None:
    """Point SwiftPM at local sibling clones under `root` so validation avoids re-cloning family repos over GitHub."""
    entries: list[dict[str, str]] = []
    seen: set[str] = set()
    if root.is_dir():
        for sibling in sorted(root.iterdir()):
            if not (sibling / ".git").exists():
                continue
            url = git(sibling, "config", "--get", "remote.origin.url", check=False).strip()
            if not url:
                continue
            mirror = sibling.resolve().as_uri()
            variants = {url, url[:-4] if url.endswith(".git") else url + ".git"}
            for orig in sorted(variants):
                if orig not in seen:
                    seen.add(orig)
                    entries.append({"mirror": mirror, "original": orig})
    if not entries:
        return
    cfg = clone / ".swiftpm" / "configuration"
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "mirrors.json").write_text(json.dumps({"object": entries, "version": 1}, indent=2) + "\n")


def scratch(work: Path, root: Path, repo: str) -> Path:
    """A scratch clone of `repo`, made once; its working tree belongs to the harness. Each clone sits alone in its own
    directory: packages that prefer a sibling checkout when one exists (Loom) must not find another task's clone."""
    path = work / repo / repo
    if not (path / ".git").exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", str(root / repo), str(path)], check=True)
    write_local_mirrors(path, root)
    return path


DEP_ERROR_MARKERS = (
    "Dependencies could not be resolved",
    "could not find the commit",
    "unable to read tree",
    "Couldn’t check out revision",
    "Couldn't check out revision",
    "Repository not found",
    "Failed to clone repository",
)


def is_dep_error(output: str) -> bool:
    return any(marker in output for marker in DEP_ERROR_MARKERS)


def checkout(clone: Path, commit: str, tests_from: str | None = None, tests: list[str] = ()) -> None:
    """`commit`'s tree, clean; with `tests_from`, the given test files taken from that commit instead."""
    def manifest_digest() -> bytes:
        return b"".join((clone / f).read_bytes() for f in ("Package.swift", "Package.resolved") if (clone / f).exists())

    before = manifest_digest()
    git(clone, "checkout", "--quiet", "--force", "--detach", commit)
    git(clone, "clean", "--quiet", "-fdx", "-e", ".build", "-e", ".swiftpm")
    if manifest_digest() != before:
        # Stale workspace-state.json / checkouts from another commit's Package.resolved poison SwiftPM resolution.
        (clone / ".build" / "workspace-state.json").unlink(missing_ok=True)
    if tests_from:
        present = [path for path in tests if exists(clone, tests_from, path)]
        if present:
            git(clone, "checkout", tests_from, "--", *present)
        for path in set(tests) - set(present):  # deleted by the commit
            (clone / path).unlink(missing_ok=True)


def exists(clone: Path, commit: str, path: str) -> bool:
    return subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{commit}:{path}"],
                          capture_output=True).returncode == 0


def test_targets(tests: list[str]) -> list[str]:
    return sorted({path.split("/")[1] for path in tests if path.count("/") >= 2})


def build_commands(targets: list[str]) -> list[list[str]]:
    """Build only the touched test targets so unrelated package dependencies (e.g. swift-syntax, BoringSSL) are skipped."""
    if not targets:
        return [BUILD]
    base = [arg for arg in BUILD if arg != "--build-tests"]
    return [[*base, "--target", target] for target in targets]


def test_bundle_path(clone: Path, target: str) -> Path | None:
    """Return `<bin>/<target>.xctest` when SwiftPM built a per-target test bundle on macOS."""
    res = subprocess.run(["swift", "build", "--show-bin-path"], cwd=clone, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    bundle = Path(res.stdout.strip()) / f"{target}.xctest"
    return bundle if bundle.exists() else None


def run_test_targets(clone: Path, targets: list[str], test_timeout: int) -> tuple[str, str]:
    """Run each touched test target directly via `xcrun xctest <target>.xctest` when available (avoiding
    SwiftPM requiring unrelated test bundles to exist), falling back to `swift test --skip-build`."""
    bundles = [(t, test_bundle_path(clone, t)) for t in targets] if targets else []
    if bundles and all(b is not None for _, b in bundles):
        t0 = time.time()
        combined = []
        for _, bundle in bundles:
            remaining = max(10, int(test_timeout - (time.time() - t0)))
            test = run_bounded([*POLITE, "xcrun", "xctest", str(bundle)], clone, remaining)
            output = test.stdout + "\n" + test.stderr
            combined.append(output)
            if test.returncode != 0:
                lines = [line for line in output.splitlines()
                         if "recorded an issue" in line or "Fatal error" in line or " failed" in line or "error:" in line]
                return "test_fail", "\n".join(lines[:8])
        all_out = "\n".join(combined)
        if "Test run with 0 tests" in all_out and "Executed 0 tests" in all_out:
            return "no_tests", ""
        return "pass", ""

    command = [*POLITE, "swift", "test", "--skip-build"] + [arg for target in targets for arg in ("--filter", target)]
    test = run_bounded(command, clone, test_timeout)
    output = test.stdout + test.stderr
    if test.returncode != 0:
        lines = [line for line in output.splitlines()
                 if "recorded an issue" in line or "Fatal error" in line or " failed" in line or "error:" in line]
        return "test_fail", "\n".join(lines[:8])
    if "No matching test cases were run" in output or "Test run with 0 tests" in output:
        return "no_tests", ""
    return "pass", ""


def build_and_test(clone: Path, targets: list[str], build_timeout: int, test_timeout: int) -> tuple[str, str, float]:
    """(outcome, detail, seconds): `pass`, `compile_error`, `test_fail`, `build_timeout` or `timeout`."""
    wait_for_room(label=f"building {clone.name}")
    t0 = time.time()
    for cmd in build_commands(targets):
        remaining = max(10, int(build_timeout - (time.time() - t0)))
        try:
            build = run_bounded(cmd, clone, remaining)
        except subprocess.TimeoutExpired:
            return "build_timeout", "build", time.time() - t0
        if build.returncode != 0:
            combined = build.stdout + "\n" + build.stderr
            if is_dep_error(combined):
                # Retry once with a fresh dependency resolution (dropping a stale/rebased Package.resolved + workspace state).
                (clone / "Package.resolved").unlink(missing_ok=True)
                (clone / ".build" / "workspace-state.json").unlink(missing_ok=True)
                try:
                    retry = run_bounded(cmd, clone, build_timeout)
                except subprocess.TimeoutExpired:
                    return "build_timeout", "build", time.time() - t0
                if retry.returncode != 0:
                    retry_out = retry.stdout + "\n" + retry.stderr
                    kind = "dep_error" if is_dep_error(retry_out) else "compile_error"
                    return kind, diagnostics(retry_out) or retry_out[-600:], time.time() - t0
            else:
                return "compile_error", diagnostics(combined) or combined[-600:], time.time() - t0
    try:
        outcome, detail = run_test_targets(clone, targets, test_timeout)
    except subprocess.TimeoutExpired:
        return "timeout", "tests", time.time() - t0
    finally:
        reap(clone)
    return outcome, detail, time.time() - t0


# MARK: - Validation


def validate(args: argparse.Namespace) -> None:
    root, work = Path(args.root).expanduser(), Path(args.work)
    cands = [json.loads(line) for line in Path(args.cands).read_text().splitlines() if line.strip()]
    out = Path(args.out)
    seen = {json.loads(line)["commit"] for line in out.read_text().splitlines() if line.strip()} if out.exists() else set()
    terms = identity_terms()
    with out.open("a") as handle, open(str(out) + ".log", "a") as log:
        for index, cand in enumerate(cands):
            if cand["commit"] in seen:
                continue
            clone = scratch(work, root, cand["repo"])
            targets = test_targets(cand["tests"])
            checkout(clone, cand["commit"])
            after, detail_after, t_after = build_and_test(clone, targets, args.build_timeout, args.test_timeout)
            before, detail_before, t_before = "skipped", "", 0.0
            if after == "pass":
                checkout(clone, cand["parent"], tests_from=cand["commit"], tests=cand["tests"])
                before, detail_before, t_before = build_and_test(clone, targets, args.build_timeout, args.test_timeout)
            kept = after == "pass" and before in ("test_fail", "compile_error")
            record = {**cand, "targets": targets, "after": after, "before": before}
            log.write(json.dumps({**record, "detail_after": detail_after, "detail_before": detail_before}) + "\n")
            log.flush()
            print(f"[validate] {index + 1}/{len(cands)} {cand['repo']} {cand['commit'][:9]}: at commit {after} "
                  f"({t_after:.0f}s), parent+tests {before} ({t_before:.0f}s) -> {'kept' if kept else 'dropped'}",
                  flush=True)
            if not kept:
                continue
            message = scrub(git(clone, "log", "-1", "--format=%B", cand["commit"]).strip(), terms)
            task_id = f"{cand['repo']}@{cand['commit'][:12]}"
            handle.write(json.dumps({"id": task_id, **cand, "targets": targets, "message": message,
                                     "parent_failure": before, "split": split_of(task_id)}) + "\n")
            handle.flush()


# MARK: - Linking ask sessions


NOISE = re.compile(r"^\[(job-|ask\])|^Summary of the conversation|^continue\b|^go on\b|^ok\b", re.I)


def link(args: argparse.Namespace) -> None:
    """Attaches to each task the last substantial user prompt before the session committed it, when found."""
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    subjects = {task["message"].splitlines()[0].strip(): task for task in tasks if task["message"]}
    terms = identity_terms()
    linked = 0
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(args.sessions), "*", "*.jsonl"))):
        if is_work_session(Path(path).parent.name):
            continue
        prompts: list[str] = []
        for line in open(path, errors="replace"):
            try:
                payload = json.loads(line).get("payload") or {}
            except json.JSONDecodeError:
                continue
            if payload.get("kind") == "user" and isinstance(payload.get("text"), str):
                text = payload["text"].strip()
                if len(text) >= 40 and not NOISE.search(text):
                    prompts.append(text)
                continue
            for block in payload.get("blocks") or []:
                if not (isinstance(block, dict) and block.get("type") == "tool_call" and prompts):
                    continue
                arguments = block.get("input") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {"command": arguments}
                # Matched against the scrubbed text, since the subjects were scrubbed when the tasks were made.
                text = scrub(json.dumps(arguments) if isinstance(arguments, dict) else str(arguments), terms)
                for subject, task in subjects.items():
                    if "session_prompt" not in task and len(subject) >= 20 and subject in text:
                        task["session_prompt"] = scrub(prompts[-1], terms)
                        task["session"] = os.path.basename(path)
                        linked += 1
    with open(args.tasks, "w") as handle:
        for task in tasks:
            handle.write(json.dumps(task) + "\n")
    print(f"[link] {linked}/{len(tasks)} tasks linked to the session prompt that led to them")


# MARK: - Running


EDIT = re.compile(
    r"^[`*\s]*(?P<path>[^\n`]+\.swift)[`*\s]*\n<<<<<<< SEARCH\n(?P<search>.*?)\n?=======\n(?P<replace>.*?)\n?>>>>>>> REPLACE",
    re.S | re.M,
)
# Fallback when a model closes a fenced ``` block instead of writing `>>>>>>> REPLACE`.
EDIT_FENCED_UNCLOSED = re.compile(
    r"```[^\n]*\n[`*\s]*(?P<path>[^\n`]+\.swift)[`*\s]*\n<<<<<<< SEARCH\n(?P<search>.*?)\n?=======\n(?P<replace>.*?)\n```",
    re.S | re.M,
)


def parse_edits(answer: str) -> list[tuple[str, str, str]]:
    """Extract `(path, search, replace)` triples from `answer`, tolerating backticks and unclosed fenced blocks."""
    matches = list(EDIT.finditer(answer))
    if not matches:
        matches = list(EDIT_FENCED_UNCLOSED.finditer(answer))
    return [(m.group("path").strip().strip("`*"), m.group("search"), m.group("replace")) for m in matches]


def prompt(task: dict, clone: Path, statement: str) -> str:
    """Read from git at the parent, not from the working tree: prompts are built while other tasks are being checked."""
    from swiftse import SWIFT_STRICT_RULES
    parts = [
        "You are changing a Swift 6 package. Make the change below so the package builds and "
        f"the tests shown pass.\n\n{SWIFT_STRICT_RULES}\n\n## Request\n\n{statement}\n\n"
        "## Source files, as they are now\n"
    ]
    for path in task["sources"]:
        if exists(clone, task["parent"], path):
            text = git(clone, "show", f"{task['parent']}:{path}")
            parts.append(f"\n{path}\n```swift\n{text}\n```\n")
        else:
            parts.append(f"\n{path} does not exist yet; create it if the change needs it.\n")
    tests_diff = git(clone, "diff", task["parent"], task["commit"], "--", *task["tests"])
    parts.append(f"\n## Tests that must pass (their changes in this commit)\n\n```diff\n{tests_diff}\n```\n")
    parts.append(
        "\n## Reply format\n\nReply with SEARCH/REPLACE blocks only, one per change:\n\n"
        "Sources/Module/File.swift\n<<<<<<< SEARCH\nexact lines from the file\n=======\nthe new lines\n"
        ">>>>>>> REPLACE\n\nSEARCH must match the file exactly, including indentation. To create a file, leave "
        "SEARCH empty. Do not edit test files.")
    return "".join(parts)


def apply_edits(clone: Path, answer: str, allowed: set[str]) -> tuple[int, str | None]:
    """(edits applied, error)."""
    applied = 0
    for path, search, replace in parse_edits(answer):
        if path not in allowed:
            return applied, f"edit to a file outside the task: {path}"
        file = clone / path
        text = file.read_text() if file.exists() else ""
        is_new_file = not file.exists()
        search_is_empty = not search.strip() or (
            is_new_file and all(line.strip().startswith("//") or not line.strip() for line in search.splitlines())
        )
        if search_is_empty:
            if text.strip():
                return applied, f"empty SEARCH for an existing file: {path}"
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(replace + "\n")
        elif search in text:
            file.write_text(text.replace(search, replace, 1))
        else:
            # Tolerate trailing whitespace differences, nothing more.
            lines = [line.rstrip() for line in text.split("\n")]
            wanted = [line.rstrip() for line in search.split("\n")]
            at = next((i for i in range(len(lines) - len(wanted) + 1) if lines[i:i + len(wanted)] == wanted), None)
            if at is None:
                return applied, f"SEARCH not found in {path}"
            original = text.split("\n")
            file.write_text("\n".join(original[:at] + replace.split("\n") + original[at + len(wanted):]))
        applied += 1
    return applied, None if applied else "no SEARCH/REPLACE block"


def selected(args: argparse.Namespace) -> list[dict]:
    tasks = [json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    tasks = [task for task in tasks if args.split == "all" or task["split"] == args.split]
    return tasks[:args.limit] if args.limit else tasks


def generate(args: argparse.Namespace) -> None:
    """The model's edits into `<out>.answers.jsonl`; prompts are read from git, so no checkout or build happens."""
    root, work = Path(args.root).expanduser(), Path(args.work)
    jobs = []
    for task in selected(args):
        statement = (task.get("session_prompt") if args.statement == "session" else None) or task["message"]
        text = prompt(task, scratch(work, root, task["repo"]), statement)
        for sample in range(args.samples):
            jobs.append(({"id": task["id"], "sample": sample, "repo": task["repo"], "split": task["split"],
                          "statement": args.statement}, text))
    generate_answers(jobs, Path(args.out + ".answers.jsonl"), Sampling.from_arguments(args), args.server,
                     args.transcripts)


def check(args: argparse.Namespace) -> None:
    """Applies, builds and tests every answer in `<out>.answers.jsonl`; run with the server stopped."""
    root, work = Path(args.root).expanduser(), Path(args.work)
    tasks = {task["id"]: task for task in selected(args)}
    out = Path(args.out)
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()] if out.exists() else []
    rows = [row for row in rows if row["outcome"] != "build_timeout"]
    out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    done = {(row["id"], row["sample"]) for row in rows}
    pending = [row for row in answered(Path(args.out + ".answers.jsonl"))
               if row["id"] in tasks and (row["id"], row["sample"]) not in done]
    with out.open("a") as handle:
        for index, row in enumerate(pending):
            task = tasks[row["id"]]
            clone = scratch(work, root, task["repo"])
            checkout(clone, task["parent"], tests_from=task["commit"], tests=task["tests"])
            applied, error = apply_edits(clone, row["answer"], set(task["sources"]))
            record = {**{key: value for key, value in row.items() if key != "answer"}, "edits": applied}
            if error:
                record.update(outcome="bad_edit", detail=error)
            else:
                outcome, detail, seconds = build_and_test(clone, task["targets"], args.build_timeout, args.test_timeout)
                record.update(outcome=outcome, detail=detail, check_s=round(seconds, 1))
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"[check] {index + 1}/{len(pending)} {task['id']} s{row['sample']}: {record['outcome']}", flush=True)


def score(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for path in args.results for line in Path(path).read_text().splitlines() if line.strip()]
    for split in sorted({row["split"] for row in rows}):
        subset = [row for row in rows if row["split"] == split]
        passed = sum(row["outcome"] == "pass" for row in subset)
        outcomes: dict[str, int] = {}
        for row in subset:
            outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        print(f"{split}: {passed}/{len(subset)} pass ({100 * passed / len(subset):.0f}%)  {outcomes}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("candidates")
    c.add_argument("--root", required=True)
    c.add_argument("--repos", default="")
    c.add_argument("--per-repo", type=int, default=6)
    c.add_argument("--newest", action="store_true", help="take newest eligible commits instead of a hash-shuffled sample")
    c.add_argument("--out", required=True)
    v = commands.add_parser("validate")
    v.add_argument("--root", default="~/Developer/family")
    v.add_argument("--cands", required=True)
    v.add_argument("--work", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--build-timeout", type=int, default=1800)
    v.add_argument("--test-timeout", type=int, default=300)
    k = commands.add_parser("link")
    k.add_argument("--tasks", required=True)
    k.add_argument("--sessions", default="~/.local/state/ask/sessions")
    for name in ("generate", "check"):
        r = commands.add_parser(name)
        r.add_argument("--root", default="~/Developer/family")
        r.add_argument("--tasks", required=True)
        r.add_argument("--work", required=True)
        r.add_argument("--split", choices=["dev", "confirm", "all"], default="dev")
        r.add_argument("--statement", choices=["message", "session"], default="message")
        r.add_argument("--out", required=True, help="results; answers go to <out>.answers.jsonl")
        r.add_argument("--limit", type=int, default=0)
        r.add_argument("--build-timeout", type=int, default=1800)
        r.add_argument("--test-timeout", type=int, default=300)
        Sampling.add_arguments(r)
    s = commands.add_parser("score")
    s.add_argument("results", nargs="+")
    args = parser.parse_args(argv)
    {"candidates": candidates, "validate": validate, "link": link, "generate": generate, "check": check,
     "score": score}[args.command](args)


if __name__ == "__main__":
    main()
