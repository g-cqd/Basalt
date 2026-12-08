#!/usr/bin/env python3
"""Paired comparison of likelihood runs (`swiftse.py likelihood`) against a reference run on the same tasks.

    compare.py BASE.jsonl ARM.jsonl [ARM.jsonl ...]

Per arm, over the tasks both runs scored: the mean change in each task's mean body log-probability, a 95% bootstrap
interval for it (tasks resampled, 10,000 draws, fixed seed), how many tasks rose and fell, the token-weighted change
(the change in log-probability per body token over all tasks), and the change in top-choice share. Scores are
deterministic, so the interval is about which tasks were drawn, not about sampling noise.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path


def rows(path: str) -> dict[str, dict]:
    return {row["id"]: row for row in (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip())}


def bootstrap(values: list[float], draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def compare(base: dict[str, dict], arm: dict[str, dict]) -> dict:
    shared = sorted(set(base) & set(arm))
    deltas = [arm[i]["body_logprob_mean"] - base[i]["body_logprob_mean"] for i in shared]
    tokens = sum(base[i]["body_tokens"] for i in shared)
    weighted = sum(arm[i]["body_logprob_sum"] - base[i]["body_logprob_sum"] for i in shared) / max(1, tokens)
    top = sum(arm[i]["body_top_share"] - base[i]["body_top_share"] for i in shared) / max(1, len(shared))
    low, high = bootstrap(deltas) if deltas else (0.0, 0.0)
    return {"tasks": len(shared), "mean": sum(deltas) / max(1, len(deltas)), "low": low, "high": high,
            "up": sum(d > 1e-4 for d in deltas), "down": sum(d < -1e-4 for d in deltas), "weighted": weighted,
            "top": top, "largest": sorted(zip(deltas, shared))[:2] + sorted(zip(deltas, shared))[-2:]}


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base = rows(sys.argv[1])
    print(f"reference {Path(sys.argv[1]).name}: {len(base)} tasks")
    for path in sys.argv[2:]:
        r = compare(base, rows(path))
        print(f"{Path(path).name}: {r['tasks']} tasks, mean change {r['mean']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}], "
              f"{r['up']} up / {r['down']} down, per token {r['weighted']:+.5f}, top share {r['top']:+.4f}")
        for delta, task in r["largest"]:
            print(f"    {delta:+.4f} {task}")


if __name__ == "__main__":
    main()
