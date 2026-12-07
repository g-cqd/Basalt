#!/usr/bin/env python3
"""Checks every draft of an answer that re-drafted its function, not just the last: did re-drafting replace a working
first draft with a broken one, or was the model never right? Builds and tests only; no model.

    drafts.py --package DIR --tasks tasks.jsonl --answers RUN.answers.jsonl --out drafts.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from swiftscan import functions, replace_body  # noqa: E402
from swiftse import Task, build_and_test, locate  # noqa: E402


def drafts(answer: str, name: str) -> list[str]:
    """The body of `name` in every complete Swift code block of `answer`, in order, duplicates removed."""
    bodies: list[str] = []
    for block in re.findall(r"```(?:swift)?\s*\n(.*?)```", answer, flags=re.S):
        for function in functions(block):
            if function.name == name:
                body = function.body(block)
                if body.strip() not in (b.strip() for b in bodies):
                    bodies.append(body)
                break
    return bodies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", required=True)
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    package = Path(args.package).resolve()
    tasks = {task.id: task for task in (Task(**json.loads(line)) for line in open(args.tasks) if line.strip())}
    rows = [json.loads(line) for line in open(args.answers) if line.strip()]
    with open(args.out, "w") as handle:
        for row in rows:
            task = tasks[row["id"]]
            bodies = drafts(row["answer"], task.name)
            if len(bodies) < 2 and row.get("finish") != "length":
                continue
            for index, body in enumerate(bodies):
                path = package / task.file
                source = path.read_text()
                function = locate(source, task)
                path.write_text(replace_body(source, function, body))
                try:
                    outcome, detail, _, _ = build_and_test(package, task.module)
                finally:
                    path.write_text(source)
                handle.write(json.dumps({"id": task.id, "draft": index, "drafts": len(bodies), "outcome": outcome,
                                         "detail": detail}) + "\n")
                handle.flush()
                print(f"[draft] {task.id} draft {index + 1}/{len(bodies)}: {outcome}", flush=True)


if __name__ == "__main__":
    main()
