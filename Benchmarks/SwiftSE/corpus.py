#!/usr/bin/env python3
"""A wider likelihood corpus: functions sampled across many Swift packages, for teacher-forced scoring only.

The test-checked SwiftSE tasks need a package whose module tests catch a removed body, and a build per task; 44 dev
tasks from one package are what that gave. Scoring how likely a model finds a function's original body needs neither,
so a corpus can sample many packages cheaply. These tasks are never built or tested: `swiftse.py likelihood` reads them
(`--package` then names the corpus root and each task's `package` field its snapshot directory).

    corpus.py snapshot --root ~/Developer/family --repos AemiCSV,AemiJSON --into ~/Models/basalt/bench/corpus
    corpus.py extract --into ~/Models/basalt/bench/corpus --per-repo 6 --out data/corpus.jsonl

A snapshot is `git archive HEAD` of the repository, in `<into>/<repo>-<short sha>`: the committed sources, so a task
file stays valid when the working clone moves on. Selection is by a hash of the task id, round-robin over a package's
modules so a large module does not crowd out the rest; splits are `swiftse.split_of`, as for the tested tasks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from swiftscan import functions  # noqa: E402
from swiftse import Task, split_of  # noqa: E402

MANIFEST = "manifest.json"


def snapshot(args: argparse.Namespace) -> None:
    into = Path(args.into).expanduser()
    into.mkdir(parents=True, exist_ok=True)
    manifest_path = into / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for repo in args.repos.split(","):
        source = Path(args.root).expanduser() / repo
        sha = subprocess.run(["git", "-C", str(source), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        directory = into / f"{repo}-{sha}"
        if not directory.exists():
            directory.mkdir()
            archive = subprocess.Popen(["git", "-C", str(source), "archive", "HEAD"], stdout=subprocess.PIPE)
            subprocess.run(["tar", "-x", "-C", str(directory)], stdin=archive.stdout, check=True)
            if archive.wait() != 0:
                raise RuntimeError(f"git archive failed for {repo}")
        manifest[repo] = directory.name
        print(f"[snapshot] {repo} -> {directory.name}")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def candidates(package: Path, min_lines: int, max_lines: int) -> dict[str, list[tuple[str, str, int, str]]]:
    """Per module: (relative file, function name, occurrence, body sha) of every function worth asking for."""
    found: dict[str, list[tuple[str, str, int, str]]] = {}
    for path in sorted((package / "Sources").rglob("*.swift")):
        relative = path.relative_to(package)
        module = relative.parts[1]
        try:
            source = path.read_text()
        except UnicodeDecodeError:
            continue
        seen: dict[str, int] = {}
        for function in functions(source):
            occurrence = seen.get(function.name, 0)
            seen[function.name] = occurrence + 1
            body = function.body(source)
            if not min_lines <= function.body_lines(source) <= max_lines:
                continue
            if "#if" in body or function.name.startswith("test"):
                continue
            sha = hashlib.sha256(body.encode()).hexdigest()
            found.setdefault(module, []).append((str(relative), function.name, occurrence, sha))
    return found


def task_id(repo: str, relative: str, name: str, occurrence: int) -> str:
    return f"{repo}/{relative.split('/', 1)[1]}::{name}#{occurrence}"


def pick(repo: str, package: Path, per_repo: int, min_lines: int, max_lines: int, seen_bodies: set[str]) -> list[Task]:
    pools = candidates(package, min_lines, max_lines)
    for pool in pools.values():
        # Salted: `split_of` hashes the bare id, and picking the lowest bare hashes would pick only `confirm` tasks.
        pool.sort(key=lambda c: hashlib.sha256(f"pick:{task_id(repo, c[0], c[1], c[2])}".encode()).hexdigest())
    tasks: list[Task] = []
    modules = sorted(pools, key=lambda m: hashlib.sha256(f"{repo}/{m}".encode()).hexdigest())
    while len(tasks) < per_repo and any(pools[m] for m in modules):
        for module in modules:
            if len(tasks) >= per_repo:
                break
            while pools[module]:
                relative, name, occurrence, sha = pools[module].pop(0)
                if sha in seen_bodies:  # the same body twice (overloads, copies) would count one answer twice
                    continue
                seen_bodies.add(sha)
                identifier = task_id(repo, relative, name, occurrence)
                source = (package / relative).read_text()
                function = [f for f in functions(source) if f.name == name][occurrence]
                tasks.append(Task(id=identifier, module=module, file=relative, name=name, occurrence=occurrence,
                                  body_lines=function.body_lines(source), body_sha=sha, split=split_of(identifier),
                                  package=package.name))
                break
    return tasks


def extract(args: argparse.Namespace) -> None:
    into = Path(args.into).expanduser()
    manifest = json.loads((into / MANIFEST).read_text())
    tasks: list[Task] = []
    seen_bodies: set[str] = set()  # across packages too: vendored copies
    for repo, directory in sorted(manifest.items()):
        chosen = pick(repo, into / directory, args.per_repo, args.min_lines, args.max_lines, seen_bodies)
        tasks.extend(chosen)
        print(f"[extract] {repo}: {len(chosen)} tasks from {len({t.module for t in chosen})} modules")
    with Path(args.out).open("w") as handle:
        for task in tasks:
            handle.write(json.dumps(asdict(task)) + "\n")
    dev = sum(task.split == "dev" for task in tasks)
    print(f"[extract] {len(tasks)} tasks ({dev} dev, {len(tasks) - dev} confirm) -> {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    s = commands.add_parser("snapshot")
    s.add_argument("--root", required=True)
    s.add_argument("--repos", required=True)
    s.add_argument("--into", required=True)
    e = commands.add_parser("extract")
    e.add_argument("--into", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--per-repo", type=int, default=6)
    e.add_argument("--min-lines", type=int, default=4)
    e.add_argument("--max-lines", type=int, default=40)
    args = parser.parse_args()
    snapshot(args) if args.command == "snapshot" else extract(args)


if __name__ == "__main__":
    main()
