#!/usr/bin/env python3
"""SwiftSE: a Swift software-engineering benchmark built from a package's own functions and tests.

A task is one function of a Swift package with its body removed. The model under test sees the file with the body
replaced by a marker and writes the function; the harness splices the body it wrote back in, rebuilds the package and
runs the function's module tests. A task passes when they all pass. Tasks are kept only if the module's tests catch the
body's removal (`fatalError` in its place fails them), so a pass means the tests saw a working body.

    swiftse.py extract --package DIR --modules AemiColor,AemiDiff --out tasks.jsonl
    swiftse.py generate --package DIR --tasks tasks.jsonl --split dev --out dev.jsonl [--server URL]
    swiftse.py check --package DIR --tasks tasks.jsonl --split dev --out dev.jsonl   # server stopped
    swiftse.py likelihood --package DIR --tasks tasks.jsonl --split dev --thinking off --out ll.jsonl
    swiftse.py score dev.jsonl

The package directory is modified while a task runs and restored after it; give it a scratch copy, never a clone you
work in. Splits are fixed by a hash of the task id: `dev` for iterating, `confirm` held out and scored once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import POLITE, Sampling, answered, generate_answers, wait_for_room  # noqa: E402
from context import ModuleIndex  # noqa: E402
from swiftscan import Function, functions, replace_body  # noqa: E402

MARKER = "/* SWIFTSE: implement this function */"

#: Packages that fail a build when type-checking one function takes over 100 ms make a pass depend on how busy the
#: machine is: an M3 under load took 122 ms on a function of Aemi's tests and failed a commit that builds when idle.
#: Later frontend flags override the package's, so the budgets are lifted for every build the harness makes.
BUILD = [*POLITE, "swift", "build", "--build-tests", "-j", "2",
         "-Xswiftc", "-Xfrontend", "-Xswiftc", "-warn-long-function-bodies=60000",
         "-Xswiftc", "-Xfrontend", "-Xswiftc", "-warn-long-expression-type-checking=60000"]
REMOVED = '\n        fatalError("swiftse: body removed")\n    '


@dataclass
class Task:
    id: str
    module: str
    file: str  # relative to the package
    name: str
    #: Which function of that name in the file, in source order (overloads).
    occurrence: int
    body_lines: int
    body_sha: str
    split: str
    #: For corpus tasks (`corpus.py`): the snapshot directory under the root `--package` names; empty for a task of
    #: the package `--package` names itself.
    package: str = ""


def split_of(task_id: str, confirm_fraction: float = 0.4) -> str:
    """`confirm` for a fixed share of tasks, by hash: stable across runs and machines."""
    bucket = int(hashlib.sha256(task_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "confirm" if bucket < confirm_fraction else "dev"


def locate(source: str, task: Task) -> Function:
    """The task's function in `source`, by name and occurrence; refuses a file whose body changed under the task."""
    matches = [f for f in functions(source) if f.name == task.name]
    if task.occurrence >= len(matches):
        raise LookupError(f"{task.id}: no occurrence {task.occurrence} of {task.name}")
    function = matches[task.occurrence]
    if hashlib.sha256(function.body(source).encode()).hexdigest() != task.body_sha:
        raise LookupError(f"{task.id}: the body changed since extraction")
    return function


# MARK: - Building and testing


ANSI = re.compile(r"\x1b\[[0-9;]*m")


def diagnostics(output: str, limit: int = 8) -> str:
    """The compiler's error lines, colour codes removed (they hide the `: error:` the filter looks for), without the
    echoed compiler invocations, each error once. Falls back to top-level `error:` / linker lines, then the tail of
    the output so a failed build never records an empty diagnostic."""
    cleaned = [line.strip() for line in ANSI.sub("", output).splitlines() if line.strip()]
    compiler: list[str] = []
    fallback: list[str] = []
    for line in cleaned:
        if "Command line" in line or "swift-frontend" in line:
            continue
        if ": error:" in line:
            if line not in compiler:
                compiler.append(line)
        elif line.startswith(("error:", "fatal error:", "ld:", "Undefined symbols")):
            if line not in fallback:
                fallback.append(line)
    chosen = compiler or fallback or cleaned[-limit:]
    return "\n".join(chosen[:limit])


def reap(package: Path) -> None:
    """Kills any testing helper still running from `package`. `swift test` runs the tests in a
    `swiftpm-testing-helper` that leaves its parent's session and outlives it: three helpers stuck in a model's infinite
    loop kept running for over an hour, one at 109% CPU, after their tests had timed out."""
    subprocess.run(["pkill", "-9", "-f", f"swiftpm-testing-helper.*{os.path.realpath(package)}/"], capture_output=True)


def run_bounded(command: list[str], cwd: Path, timeout: int) -> subprocess.CompletedProcess:
    """`subprocess.run` that kills the whole process group on timeout: `swift test` starts a testing helper that
    outlives a killed parent, and two hung helpers once stayed behind for an hour."""
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        raise
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def build_and_test(package: Path, module: str, build_timeout: int = 1800, test_timeout: int = 300) -> tuple[str, str, float, float]:
    """(outcome, detail, build seconds, test seconds); outcome is `pass`, `compile_error`, `test_fail`,
    `build_timeout` (the machine, not the answer: excluded from scores) or `timeout` (the tests hung)."""
    wait_for_room(label=f"building {module}")
    t0 = time.time()
    try:
        build = run_bounded(BUILD, package, build_timeout)
    except subprocess.TimeoutExpired:
        return "build_timeout", "build timed out", time.time() - t0, 0.0
    built = time.time() - t0
    if build.returncode != 0:
        return "compile_error", diagnostics(build.stdout + "\n" + build.stderr), built, 0.0
    t1 = time.time()
    try:
        test = run_bounded([*POLITE, "swift", "test", "--skip-build", "--filter", f"{module}Tests"], package,
                           test_timeout)
    except subprocess.TimeoutExpired:
        return "timeout", "tests timed out", built, time.time() - t1
    finally:
        reap(package)
    tested = time.time() - t1
    if test.returncode != 0:
        lines = [line for line in (test.stdout + test.stderr).splitlines()
                 if "Fatal error" in line or "recorded an issue" in line or "failed" in line]
        return "test_fail", "\n".join(lines[:8]), built, tested
    return "pass", "", built, tested


# MARK: - Extraction


def candidates(package: Path, module: str, min_lines: int, max_lines: int) -> list[tuple[str, Function, int, str]]:
    """(relative file, function, occurrence, source) for every function of a size worth asking for."""
    found = []
    for path in sorted((package / "Sources" / module).rglob("*.swift")):
        source = path.read_text()
        seen: dict[str, int] = {}
        for function in functions(source):
            occurrence = seen.get(function.name, 0)
            seen[function.name] = occurrence + 1
            body = function.body(source)
            if not min_lines <= function.body_lines(source) <= max_lines:
                continue
            if "#if" in body or function.name.startswith("test"):
                continue
            found.append((str(path.relative_to(package)), function, occurrence, source))
    return found


def extract(args: argparse.Namespace) -> None:
    package = Path(args.package).resolve()
    out = Path(args.out)
    tasks: list[Task] = []
    for module in args.modules.split(","):
        outcome, detail, *_ = build_and_test(package, module)
        if outcome != "pass":
            print(f"[extract] {module}: its tests do not pass as checked out ({outcome}); skipped\n{detail}")
            continue
        pool = candidates(package, module, args.min_lines, args.max_lines)
        # A stable order that does not favour the first files.
        pool.sort(key=lambda c: hashlib.sha256(f"{c[0]}:{c[1].name}:{c[2]}".encode()).hexdigest())
        kept = 0
        for relative, function, occurrence, source in pool:
            if kept >= args.per_module:
                break
            path = package / relative
            path.write_text(replace_body(source, function, REMOVED))
            try:
                outcome, _, built, tested = build_and_test(package, module)
            finally:
                path.write_text(source)
            task_id = f"{module}/{relative.split('/', 2)[-1]}::{function.name}#{occurrence}"
            covered = outcome == "test_fail"
            print(f"[extract] {task_id}: {'covered' if covered else outcome} ({built:.1f}s + {tested:.1f}s)", flush=True)
            if not covered:
                continue
            kept += 1
            tasks.append(Task(
                id=task_id, module=module, file=relative, name=function.name, occurrence=occurrence,
                body_lines=function.body_lines(source),
                body_sha=hashlib.sha256(function.body(source).encode()).hexdigest(), split=split_of(task_id)))
        build_and_test(package, module)  # leave the build matching the restored sources
    with out.open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(asdict(task)) + "\n")
    dev = sum(task.split == "dev" for task in tasks)
    print(f"[extract] {len(tasks)} tasks ({dev} dev, {len(tasks) - dev} confirm) -> {out}")


# MARK: - Running


#: Files up to this many lines go into the prompt whole; longer ones (generated tables) are cut to a window.
WHOLE_FILE_LINES = 900
WINDOW_LINES = 220


#: Swift 6.2+/6.4 strict package compiler rules stated explicitly in SwiftSE v3 prompts (t62).
SWIFT_STRICT_RULES = (
    "Compiler rules enforced on this package (build fails on any violation):\n"
    "- Swift 6 strict concurrency and warnings-as-errors (no unused variables, no unreachable code).\n"
    "- Strict memory safety (`.strictMemorySafety()`): avoid unsafe pointers/buffers when safe Swift suffices; "
    "if an unsafe construct is unavoidable, mark it explicitly with `unsafe`; never use `!`, `try!`, or `as!`.\n"
    "- Explicit integer conversions: never mix `Int`, `UInt`, `Int32`, `UInt32`, `Int64`, or `UInt8` implicitly; "
    "convert explicitly (e.g. `Int(x)`, `UInt32(truncatingIfNeeded: y)`).\n"
    "- `ExistentialAny` (`any Protocol` required) and strict import visibility (`InternalImportsByDefault`, "
    "`MemberImportVisibility`)."
)


def prompt(task: Task, source: str, function: Function, context: str = "", whole: int = WHOLE_FILE_LINES,
           window: int = WINDOW_LINES, version: str = "v3") -> str:
    """The whole file with the body replaced by the marker; a file over `whole` lines is cut to `window` lines either
    side of the function, imports kept."""
    masked = replace_body(source, function, f"\n        {MARKER}\n    ")
    lines = masked.splitlines()
    if len(lines) <= whole:
        excerpt = lines
    else:
        at = masked[:function.decl_start].count("\n")
        imports = [line for line in lines if line.startswith("import ") or line.startswith("@testable import ")]
        start, end = max(0, at - window), min(len(lines), at + window)
        excerpt = ([*imports, "// …"] if start > 0 else []) + lines[start:end] + (["// …"] if end < len(lines) else [])
    declared = (
        "\n\nDeclarations this file uses from elsewhere in the module (function bodies left out):\n\n"
        f"```swift\n{context}\n```" if context else "")
    rules = f"\n\n{SWIFT_STRICT_RULES}" if version == "v3" else ""
    return (
        f"This Swift 6 file is from the `{task.module}` module of a Swift package. The body of `func {task.name}` was "
        f"removed; it is marked `{MARKER}`. Write that function so it compiles under strict concurrency and the "
        f"module's existing tests pass. Keep its signature exactly as declared.{rules}\n\n"
        f"```swift\n{chr(10).join(excerpt)}\n```{declared}\n\n"
        f"Reply with the complete `func {task.name}` declaration in one ```swift code block."
    )


def repair_prompt(task: Task, previous_answer: str, outcome: str, detail: str, version: str = "v3") -> str:
    """Follow-up prompt for one-shot compile/test diagnostic repair without re-sending the entire file."""
    rules = f"\n\n{SWIFT_STRICT_RULES}" if version == "v3" else ""
    kind = "compilation error" if outcome == "compile_error" else "test failure"
    return (
        f"Your previous implementation of `func {task.name}` in `{task.module}` hit a {kind}:{rules}\n\n"
        f"```\n{detail.strip()}\n```\n\n"
        f"Previous attempt:\n\n```swift\n{previous_answer.strip()}\n```\n\n"
        f"Fix the issue and reply with the complete `func {task.name}` declaration in one ```swift code block."
    )


def answer_body(answer: str, name: str) -> str | None:
    """The body of the function named `name` in the last Swift code block of `answer`, else of any block."""
    blocks = re.findall(r"```(?:swift)?\s*\n(.*?)```", answer, flags=re.S)
    for block in reversed(blocks or [answer]):
        found = [f for f in functions(block) if f.name == name]
        if found:
            return found[0].body(block)
    return None


def selected(args: argparse.Namespace) -> list[Task]:
    tasks = [Task(**json.loads(line)) for line in Path(args.tasks).read_text().splitlines() if line.strip()]
    tasks = [task for task in tasks if args.split == "all" or task.split == args.split]
    return tasks[:args.limit] if args.limit else tasks


def generate(args: argparse.Namespace) -> None:
    """The model's answers, from the untouched sources, into `<out>.answers.jsonl`. Needs the server; builds nothing."""
    package = Path(args.package).resolve()
    jobs = []
    indexes: dict[str, ModuleIndex] = {}
    for task in selected(args):
        path = package / task.file
        source = path.read_text()
        context = ""
        if args.context == "declarations":
            index = indexes.setdefault(task.module, ModuleIndex(package / "Sources" / task.module))
            context = index.context(path, source)
        text = prompt(task, source, locate(source, task), context,
                      version=getattr(args, "prompt_version", "v3"))
        for sample in range(args.samples):
            jobs.append(({"id": task.id, "sample": sample, "split": task.split, "module": task.module}, text))
    generate_answers(jobs, Path(args.out + ".answers.jsonl"), Sampling.from_arguments(args), args.server,
                     args.transcripts)


def check_with_repairs(
    package: Path,
    task: Task,
    source: str,
    function: Function,
    initial_answer: str,
    sample_seed: int,
    repair_turns: int = 0,
    sampling: Sampling | None = None,
    server: str = "http://127.0.0.1:8765",
    prompt_version: str = "v3",
) -> dict:
    """Splice, build and test `initial_answer`, optionally feeding diagnostics back for up to `repair_turns`."""
    from client import complete, summarise
    path = package / task.file
    answer = initial_answer
    turns_used = 0
    initial_outcome: str | None = None
    while True:
        body = answer_body(answer, task.name)
        if body is None:
            outcome, detail, built, tested = "no_answer", answer[-300:], 0.0, 0.0
        else:
            path.write_text(replace_body(source, function, body))
            try:
                outcome, detail, built, tested = build_and_test(package, task.module)
            finally:
                path.write_text(source)
        if initial_outcome is None:
            initial_outcome = outcome
        if outcome not in ("compile_error", "test_fail") or turns_used >= repair_turns or sampling is None:
            result = {"outcome": outcome, "detail": detail, "build_s": round(built, 1), "test_s": round(tested, 1)}
            if repair_turns > 0:
                result["repair_turns"] = turns_used
                result["initial_outcome"] = initial_outcome
            return result
        turns_used += 1
        followup = repair_prompt(task, answer, outcome, detail, version=prompt_version)
        reply = complete(server, followup, sampling, sample_seed + turns_used * 1000)
        answer, _ = summarise(reply)


def check(args: argparse.Namespace) -> None:
    """Splices, builds and tests every answer in `<out>.answers.jsonl` into `<out>`. Needs no server unless
    `--repair-turns > 0`: stop the server first for normal checks so builds don't compete for memory."""
    package = Path(args.package).resolve()
    tasks = {task.id: task for task in selected(args)}
    out = Path(args.out)
    rows = []
    if out.exists():  # resume: a build timeout was the machine's, so that answer is checked again
        rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
        rows = [row for row in rows if row["outcome"] != "build_timeout"]
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    done = {(row["id"], row["sample"]) for row in rows}
    pending = [row for row in answered(Path(args.out + ".answers.jsonl"))
               if row["id"] in tasks and (row["id"], row["sample"]) not in done]
    repair_turns = getattr(args, "repair_turns", 0)
    sampling = Sampling.from_arguments(args) if repair_turns > 0 else None
    version = getattr(args, "prompt_version", "v3")
    with out.open("a") as handle:
        for index, row in enumerate(pending):
            task = tasks[row["id"]]
            path = package / task.file
            source = path.read_text()
            function = locate(source, task)
            record = {key: value for key, value in row.items() if key != "answer"}
            res = check_with_repairs(
                package, task, source, function, row["answer"], row["sample"],
                repair_turns=repair_turns, sampling=sampling, server=args.server, prompt_version=version,
            )
            record.update(res)
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"[check] {index + 1}/{len(pending)} {task.id} s{row['sample']}: {record['outcome']}", flush=True)
    subprocess.run(BUILD, cwd=package, capture_output=True)


# MARK: - Likelihood of the reference


def reference_reply(source: str, function: Function) -> tuple[str, int, int]:
    """The original function as the reply the prompt asks for, and the character range of its body in that reply."""
    declaration = source[function.decl_start:function.body_close + 1]
    reply = f"```swift\n{declaration}\n```"
    start = len("```swift\n") + (function.body_open + 1 - function.decl_start)
    return reply, start, start + (function.body_close - function.body_open - 1)


#: Lines before the function a `completion` prompt keeps (plus the file's imports).
COMPLETION_LINES = 120


def completion_prompt(source: str, function: Function, lines: int = COMPLETION_LINES) -> tuple[str, str, int, int]:
    """The `completion` style: the code before the body, up to its opening brace, as a raw prompt (no chat template),
    and the body with its closing brace as the continuation; returns (prompt, continuation, body start, body end)."""
    before = source[:function.body_open + 1]
    kept = before.splitlines(keepends=True)
    if len(kept) > lines:
        imports = [line for line in kept if line.startswith("import ") or line.startswith("@testable import ")]
        kept = [*imports, "// …\n", *kept[-lines:]]
    continuation = source[function.body_open + 1:function.body_close + 1]
    return "".join(kept), continuation, 0, function.body_close - function.body_open - 1


def score_reply(server: str, text: str, reply: str, thinking: bool | None, raw: bool = False) -> dict:
    body = {"model": "swiftse", "messages": [{"role": "user", "content": text}], "continuation": reply}
    if raw:
        body = {"model": "swiftse", "prompt": text, "continuation": reply}
    if thinking is not None:
        body["enable_thinking"] = thinking
    request = urllib.request.Request(f"{server}/v1/score", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.load(response)


def body_tokens(pieces: list[str], start: int, end: int) -> list[int]:
    """Indices of the tokens that begin inside the body's character range (pieces' lengths give the offsets), the one
    that carries the closing brace included."""
    indices, offset = [], 0
    for index, piece in enumerate(pieces):
        if start <= offset < end:
            indices.append(index)
        offset += len(piece)
    return indices


def likelihood(args: argparse.Namespace) -> None:
    """Teacher-forced score of every task's original body: deterministic, one pass per task, no build. Rows go to
    `--out`; resumable."""
    package = Path(args.package).resolve()
    out = Path(args.out)
    done = {row["id"] for row in answered(out)} if out.exists() else set()
    indexes: dict[str, ModuleIndex] = {}
    sampling = Sampling.from_arguments(args)
    tasks = [task for task in selected(args) if task.id not in done]
    with out.open("a") as handle:
        for index, task in enumerate(tasks):
            root = package / task.package if task.package else package
            path = root / task.file
            source = path.read_text()
            function = locate(source, task)
            context = ""
            if args.context == "declarations" and args.style == "file":
                module = indexes.setdefault(f"{task.package}/{task.module}",
                                            ModuleIndex(root / "Sources" / task.module))
                context = module.context(path, source)
            if args.style == "completion":
                text, reply, start, end = completion_prompt(source, function)
            else:
                reply, start, end = reference_reply(source, function)
                text = (prompt(task, source, function, context) if args.style == "file"
                        else prompt(task, source, function, whole=0, window=args.window))
            wait_for_room(label=f"scoring {task.id}")
            started = time.time()
            scored = score_reply(args.server, text, reply, sampling.thinking, raw=args.style == "completion")
            inside = body_tokens(scored["tokens"], start, end)
            logprobs = [scored["token_logprobs"][i] for i in inside]
            row = {"id": task.id, "split": task.split, "module": task.module, "style": args.style,
                   "prompt_tokens": scored["prompt_tokens"], "reply_tokens": len(scored["tokens"]),
                   "body_tokens": len(inside), "body_logprob_sum": round(sum(logprobs), 4),
                   "body_logprob_mean": round(sum(logprobs) / max(1, len(logprobs)), 5),
                   "body_top_share": round(sum(scored["greedy"][i] for i in inside) / max(1, len(inside)), 4),
                   "reply_logprob_mean": round(scored["mean_logprob"], 5), "seconds": round(time.time() - started, 1)}
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            print(f"[likelihood] {index + 1}/{len(tasks)} {task.id}: body mean {row['body_logprob_mean']} over "
                  f"{row['body_tokens']} tokens, top {row['body_top_share']} ({row['seconds']}s)", flush=True)


# MARK: - Scoring


def score(args: argparse.Namespace) -> None:
    records = [json.loads(line) for path in args.results for line in Path(path).read_text().splitlines() if line.strip()]
    by_split: dict[str, list[dict]] = {}
    for record in records:
        by_split.setdefault(record["split"], []).append(record)
    for split, rows in sorted(by_split.items()):
        truncated = sum(row.get("finish") == "length" for row in rows)
        looping = sum(row.get("repeat_share", 0) >= 0.3 for row in rows)
        print(f"{split}: {truncated}/{len(rows)} hit the token limit, {looping}/{len(rows)} repeat >= 30% of their "
              "reasoning")
        unscored = [row for row in rows if row["outcome"] == "build_timeout"]
        if unscored:
            print(f"  {len(unscored)} not scored: the build timed out (machine load), not the answer")
        rows = [row for row in rows if row["outcome"] != "build_timeout"]
        if not rows:
            continue
        passed = sum(row["outcome"] == "pass" for row in rows)
        outcomes: dict[str, int] = {}
        for row in rows:
            outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
        print(f"{split}: {passed}/{len(rows)} pass ({100 * passed / len(rows):.0f}%)  {outcomes}")
        modules: dict[str, list[int]] = {}
        for row in rows:
            tally = modules.setdefault(row["module"], [0, 0])
            tally[0] += row["outcome"] == "pass"
            tally[1] += 1
        print("  " + ", ".join(f"{m} {p}/{n}" for m, (p, n) in sorted(modules.items())))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    e = commands.add_parser("extract")
    e.add_argument("--package", required=True)
    e.add_argument("--modules", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--per-module", type=int, default=12)
    e.add_argument("--min-lines", type=int, default=4)
    e.add_argument("--max-lines", type=int, default=40)
    for name in ("generate", "check", "likelihood"):
        r = commands.add_parser(name)
        r.add_argument("--package", required=True)
        r.add_argument("--tasks", required=True)
        r.add_argument("--split", choices=["dev", "confirm", "all"], default="dev")
        r.add_argument("--out", required=True, help="results; answers go to <out>.answers.jsonl")
        r.add_argument("--limit", type=int, default=0)
        r.add_argument("--context", choices=["none", "declarations"], default="declarations",
                       help="declarations: add the outlines of types the file uses from the rest of its module")
        r.add_argument("--prompt-version", choices=["v2", "v3"], default="v3",
                       help="v3 appends Swift 6.2+/6.4 strict compiler rules (strictMemorySafety, warnings-as-errors)")
        Sampling.add_arguments(r)
        if name == "check":
            r.add_argument("--repair-turns", type=int, default=0,
                           help="follow-up diagnostic repair turns via --server on compile_error / test_fail")
        if name == "likelihood":
            r.add_argument("--style", choices=["file", "window", "completion"], default="file",
                           help="file: the generation prompt; window: the same asking prompt with only --window lines "
                                "either side of the function, no declarations; completion: the code before the body as "
                                "a raw prompt, the body as its continuation, no chat template")
            r.add_argument("--window", type=int, default=120)
    s = commands.add_parser("score")
    s.add_argument("results", nargs="+")
    args = parser.parse_args(argv)
    {"extract": extract, "generate": generate, "check": check, "likelihood": likelihood,
     "score": score}[args.command](args)


if __name__ == "__main__":
    main()
