#!/usr/bin/env python3
"""Per-task view of a SwiftSE run: outcome, length, and how repetitive the answer and reasoning were, recomputed from
the saved transcripts (so runs made before a metric existed are covered too).

    analyse.py RESULTS.jsonl TRANSCRIPTS_DIR
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import loop_metrics  # noqa: E402


def transcript(directory: Path, task_id: str, sample: int) -> dict:
    safe = re.sub(r"[^A-Za-z0-9._#@-]+", "_", f"{task_id}#s{sample}")
    path = directory / f"{safe}.json"
    return json.loads(path.read_text()) if path.exists() else {"reasoning": "", "answer": ""}


def main() -> None:
    results, directory = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in results.read_text().splitlines() if line.strip()]
    outcomes = Counter(row["outcome"] for row in rows)
    scored = [row for row in rows if row["outcome"] != "build_timeout"]
    passed = sum(row["outcome"] == "pass" for row in scored)
    print(f"{len(rows)} answers: {passed}/{len(scored)} pass ({100 * passed / max(1, len(scored)):.0f}%)  {dict(outcomes)}")
    redrafted = 0
    print(f"{'task':<52} {'outcome':<14} {'finish':<7} {'tokens':>6} {'blocks':>6} {'ans.rep':>7}")
    for row in rows:
        t = transcript(directory, row["id"], row["sample"])
        metrics = loop_metrics(t["answer"])
        blocks = t["answer"].count("```") // 2
        redrafted += blocks > 1 or row.get("finish") == "length"
        print(f"{row['id'][:52]:<52} {row['outcome']:<14} {row.get('finish') or '-':<7} "
              f"{row.get('completion_tokens') or 0:>6} {blocks:>6} {metrics['repeat_share']:>7}")
    print(f"\n{redrafted}/{len(rows)} answers re-drafted the function or ran out of tokens")
    by_outcome: dict[str, list[int]] = {}
    for row in rows:
        by_outcome.setdefault(row["outcome"], []).append(row.get("completion_tokens") or 0)
    for outcome, tokens in sorted(by_outcome.items()):
        print(f"  {outcome}: median {sorted(tokens)[len(tokens) // 2]} tokens over {len(tokens)}")


if __name__ == "__main__":
    main()
