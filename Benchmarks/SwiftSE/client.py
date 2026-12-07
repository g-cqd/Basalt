"""The model under test, as both SwiftSE runners call it: one OpenAI-compatible chat request per sample, sampled the way
the model card and the weight-editing papers evaluate (not greedy: reasoning models loop at low temperature), with the
reasoning measured for the loops and truncations an edit might remove."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_tokens: int = 6144
    #: `None` lets the model think as long as it wants within `max_tokens`: what measuring loops needs.
    thinking_budget: int | None = None
    #: `enable_thinking`: `None` keeps the template's default (on for reasoning models).
    thinking: bool | None = None

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--temperature", type=float, default=0.6)
        parser.add_argument("--top-p", type=float, default=0.95)
        parser.add_argument("--top-k", type=int, default=20)
        parser.add_argument("--max-tokens", type=int, default=6144)
        parser.add_argument("--thinking-budget", type=int, default=None)
        parser.add_argument("--thinking", choices=["auto", "on", "off"], default="auto",
                            help="enable_thinking; off answers directly, at a fraction of the tokens")
        parser.add_argument("--samples", type=int, default=1, help="samples per task, seeds 0 ..< samples")
        parser.add_argument("--server", default="http://127.0.0.1:8765")
        parser.add_argument("--transcripts", default=None, help="directory for each sample's reasoning and answer")

    @staticmethod
    def from_arguments(args: argparse.Namespace) -> "Sampling":
        thinking = {"auto": None, "on": True, "off": False}[args.thinking]
        return Sampling(args.temperature, args.top_p, args.top_k, args.max_tokens, args.thinking_budget, thinking)


def complete(server: str, text: str, sampling: Sampling, seed: int) -> dict:
    body = {"model": "swiftse", "messages": [{"role": "user", "content": text}], "seed": seed,
            "temperature": sampling.temperature, "top_p": sampling.top_p, "top_k": sampling.top_k,
            "max_tokens": sampling.max_tokens}
    if sampling.thinking_budget is not None:
        body["thinking_budget"] = sampling.thinking_budget
    if sampling.thinking is not None:
        body["enable_thinking"] = sampling.thinking
    request = urllib.request.Request(f"{server}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.load(response)


def loop_metrics(reasoning: str) -> dict:
    """How repetitive the reasoning is: the share of 80-character windows (stepped by 40) seen before, and the most any
    one non-trivial line repeats. A looping trace scores high on both; a long but productive one does not."""
    windows = [reasoning[i:i + 80] for i in range(0, max(0, len(reasoning) - 80), 40)]
    seen: set[str] = set()
    repeated = 0
    for window in windows:
        repeated += window in seen
        seen.add(window)
    lines = [line.strip() for line in reasoning.splitlines() if len(line.strip()) >= 20]
    counts: dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    return {"repeat_share": round(repeated / len(windows), 3) if windows else 0.0,
            "max_line_repeats": max(counts.values(), default=0),
            "reasoning_chars": len(reasoning), "wait_count": len(re.findall(r"\bWait\b", reasoning))}


def summarise(reply: dict) -> tuple[str, dict]:
    """(answer, record fields) from a chat completion."""
    choice = reply["choices"][0]
    message = choice["message"]
    usage = reply.get("usage", {})
    reasoning = message.get("reasoning_content") or ""
    answer = message.get("content") or ""
    fields = {"finish": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
              "completion_tokens": usage.get("completion_tokens"),
              "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
              **loop_metrics(reasoning)}
    # Without thinking, the loops move into the answer: the model re-drafts the function until the token limit.
    answer_metrics = loop_metrics(answer)
    fields.update(answer_repeat_share=answer_metrics["repeat_share"],
                  answer_max_line_repeats=answer_metrics["max_line_repeats"],
                  answer_code_blocks=answer.count("```") // 2)
    return answer, fields


def save_transcript(directory: str | None, name: str, reply: dict) -> None:
    if not directory:
        return
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    message = reply["choices"][0]["message"]
    safe = re.sub(r"[^A-Za-z0-9._#@-]+", "_", name)
    (path / f"{safe}.json").write_text(json.dumps(
        {"reasoning": message.get("reasoning_content") or "", "answer": message.get("content") or ""}))


# MARK: - Sharing the machine


#: Builds and tests run under a background QoS clamp (CPU and I/O yield to anything the user is doing) and two jobs at
#: a time. A 9B model decoding next to an eight-way Swift build pushed a 16 GB machine into paging hard enough to stall
#: an app's main thread for six minutes; the harness must never be the reason the machine is unusable.
POLITE = ["taskpolicy", "-c", "background"]


def memory_level() -> tuple[int, int]:
    """(percent of memory available, VM pressure level: 1 normal, 2 warning, 4 critical), from the kernel."""
    def read(name: str, default: int) -> int:
        try:
            return int(subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip())
        except ValueError:
            return default
    return read("kern.memorystatus_level", 100), read("kern.memorystatus_vm_pressure_level", 1)


def wait_for_room(minimum_available: int = 30, label: str = "") -> None:
    """Blocks while less than `minimum_available` percent of memory is available or the kernel reports pressure."""
    waited = 0
    while True:
        available, pressure = memory_level()
        if available >= minimum_available and pressure <= 1:
            if waited:
                print(f"[guard] resuming {label} after {waited}s ({available}% available)", flush=True)
            return
        if waited % 60 == 0:
            print(f"[guard] waiting before {label}: {available}% available, pressure {pressure}", flush=True)
        time.sleep(10)
        waited += 10


# MARK: - Generating apart from checking


def generate_answers(jobs: list[tuple[dict, str]], answers: Path, sampling: Sampling, server: str,
                     transcripts: str | None) -> None:
    """Asks the model for every `(key, prompt)` not yet answered in `answers`, one at a time, appending
    `{**key, "answer": …, **fields}` rows. Checking is a separate pass, so no build runs while the model is loaded."""
    done = set()
    if answers.exists():
        done = {(row["id"], row["sample"]) for row in map(json.loads, answers.read_text().splitlines()) if row}
    pending = [(key, text) for key, text in jobs if (key["id"], key["sample"]) not in done]
    with answers.open("a") as handle:
        for index, (key, text) in enumerate(pending):
            wait_for_room(label=f"generating {key['id']}")
            started = time.time()
            reply = complete(server, text, sampling, seed=key["sample"])
            save_transcript(transcripts, f"{key['id']}#s{key['sample']}", reply)
            answer, fields = summarise(reply)
            handle.write(json.dumps({**key, "answer": answer, "generate_s": round(time.time() - started, 1),
                                     **fields}) + "\n")
            handle.flush()
            print(f"[generate] {index + 1}/{len(pending)} {key['id']} s{key['sample']}: {fields['finish']}, "
                  f"{fields['completion_tokens']} tokens ({fields['reasoning_tokens']} reasoning) in "
                  f"{time.time() - started:.0f}s, repeat {fields['repeat_share']}", flush=True)


def answered(answers: Path) -> list[dict]:
    return [json.loads(line) for line in answers.read_text().splitlines() if line.strip()] if answers.exists() else []
