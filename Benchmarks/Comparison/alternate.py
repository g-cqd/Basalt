#!/usr/bin/env python3
"""Basalt against its opponents, alternated, on a machine that never goes quiet.

`bench.py measure` is the better instrument and should be preferred whenever it
will run. It refuses unless the machine is on AC, under a load-average and
thermal ceiling, with a fixed-work probe near its calibrated floor -- and it
writes nothing when any of those fails, including mid-run. On a machine that
throttles, or that runs processes this project does not control, those
conditions can simply never arrive.

This is the fallback, and it trades a different set of guarantees:

  * Both engines run in the SAME MINUTES, alternating one repetition at a time,
    with the leading engine swapped every pair. Drift is charged to both
    equally, which is the property that matters for a ratio.
  * The reported figure is the MINIMUM over repetitions, not the mean. A
    minimum discards the windows where something else ran; a mean averages
    them in.
  * Nothing is written to `results/`. These are comparisons, not calibration
    data, and they must not be mistaken for the gated record.

What it therefore CANNOT tell you: any absolute rate. Do not quote a
milliseconds figure from here as this machine's speed, and do not compare a
number from one invocation against a number from another -- only ratios taken
within a single run are meaningful, because only those alternated.

The flags mirror `bench.py`'s exactly, so this measures the configuration the
gated harness measures: greedy on all three engines, a fixed token count with
end-of-sequence suppressed, and both engines chunking the prompt identically.

usage:  python3 alternate.py [repetitions]        # default 5
"""
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODELS = Path("/tmp/basalt-models")
BASALT = ROOT / "Benchmarks/.build/release/BasaltRun"
LLAMA = Path("/tmp/llamacpp/build/bin/llama-completion")
MLXPY = Path("/tmp/basalt-mlxlm-venv/bin/python")
PROMPT = HERE / "prompt-long.txt"
TOKENS = 64

GGUF = [
    "SmolLM2-135M-Instruct-Q4_0.gguf",
    "SmolLM2-135M-Instruct-Q4_K_M.gguf",
    "SmolLM2-135M-Instruct-Q5_K_M.gguf",
    "SmolLM2-135M-Instruct-Q6_K.gguf",
    "SmolLM2-135M-Instruct-Q8_0.gguf",
    "SmolLM2-135M-Instruct-f16.gguf",
    # Only checkpoints `bench.py verify` grades text-identical belong here. A
    # model whose tokeniser splits the prompt differently from llama.cpp's has
    # the two engines doing different amounts of work, and timing that compares
    # tokenisers rather than engines -- which is why TinyLlama is absent from
    # this list at both its quantisations.
    "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
    "qwen2.5-0.5b-instruct-q6_k.gguf",
    "qwen2.5-0.5b-instruct-q8_0.gguf",
    "Qwen3-0.6B-Q8_0.gguf",
    "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
]
MLX = "mlx-qwen"


def basalt(model, scratch):
    argv = [str(BASALT), "--model", str(MODELS / model), "--prompt-file", str(PROMPT),
            "--tokens", str(TOKENS), "--ctx", "1024", "--prefill-chunk", "512",
            "--ignore-eos", "--measure-prefill", "--json", scratch]
    if subprocess.run(argv, capture_output=True, text=True, timeout=600).returncode != 0:
        return None
    d = json.load(open(scratch))
    return {
        # The median over this run's own steps, then the minimum across runs:
        # llama.cpp reports only a mean, so a per-run median is the closest
        # like-for-like summary Basalt can offer.
        "decode": statistics.median(d["timing"]["decode_step_seconds"]),
        "prefill": d["region"]["prefill_device_seconds"],
    }


def llamacpp(model):
    argv = [str(LLAMA), "-m", str(MODELS / model), "-f", str(PROMPT), "-no-cnv",
            "--no-escape", "-n", str(TOKENS), "--temp", "0", "--top-k", "1",
            "-s", "0", "--ignore-eos", "-c", "1024", "-b", "512", "-ub", "512",
            "-fa", "on", "-ngl", "99", "-t", "4"]
    p = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    text = p.stdout + p.stderr
    prompt = re.search(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens", text)
    # Anchored on the colon and whitespace that only the generation line has:
    # a bare `\beval time` also matches inside "prompt eval time", which
    # silently reports prefill-divided-by-prompt-length as the decode step.
    generate = re.search(r":\s+eval time =\s*([\d.]+) ms /\s*(\d+) (?:tokens|runs)", text)
    if not prompt or not generate:
        return None
    return {
        "prefill": float(prompt.group(1)) / 1000.0,
        "decode": float(generate.group(1)) / 1000.0 / int(generate.group(2)),
    }


def mlxlm(model, scratch):
    argv = [str(MLXPY), str(HERE / "mlxlm_run.py"), "--model", str(MODELS / model),
            "--tokens", str(TOKENS), "--prompt-file", str(PROMPT), "--json", scratch]
    if subprocess.run(argv, capture_output=True, text=True, timeout=600).returncode != 0:
        return None
    # mlxlm_run.py writes its timings at the top level, not under a "timing"
    # object the way BasaltRun does.
    t = json.load(open(scratch))
    steps = t.get("decode_step_seconds")
    return {
        # `prompt_time` stops when the FIRST TOKEN lands, so it covers prefill
        # plus one decode step. It is not the same quantity as Basalt's
        # isolated prefill; see the caveat printed below the table.
        "prefill": t.get("prefill_seconds") or t.get("prompt_time"),
        "decode": statistics.median(steps) if isinstance(steps, list) else None,
    }


def race(model, opponent, reps):
    ours, theirs = [], []
    for index in range(reps):
        order = ["basalt", "them"] if index % 2 == 0 else ["them", "basalt"]
        for who in order:
            if who == "basalt":
                got = basalt(model, "/tmp/alternate-basalt.json")
                if got:
                    ours.append(got)
            else:
                got = (llamacpp(model) if opponent == "llama.cpp"
                       else mlxlm(model, "/tmp/alternate-mlxlm.json"))
                if got:
                    theirs.append(got)
        print(f"  {model} pair {index + 1}/{reps}", file=sys.stderr)
    if not ours or not theirs:
        return None

    def best(rows, key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return min(values) if values else None

    row = {"model": model, "opponent": opponent,
           "our_prefill": best(ours, "prefill"), "their_prefill": best(theirs, "prefill"),
           "our_decode": best(ours, "decode"), "their_decode": best(theirs, "decode")}
    # A row missing any of the four is dropped rather than printed with a hole:
    # a partial row invites a ratio taken against whatever survived.
    if any(row[k] is None for k in
           ("our_prefill", "their_prefill", "our_decode", "their_decode")):
        print(f"  dropping {model}: an engine reported no usable timing", file=sys.stderr)
        return None
    return row


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    for path, what in [(BASALT, "BasaltRun (Comparison/build.sh)"),
                       (MODELS, "the checkpoint directory")]:
        if not path.exists():
            raise SystemExit(f"refusing: {what} is not at {path}")

    rows = []
    for model in GGUF:
        if not (MODELS / model).exists():
            continue
        if got := race(model, "llama.cpp", reps):
            rows.append(got)
    if (MODELS / MLX).exists():
        if got := race(MLX, "mlx-lm", reps):
            rows.append(got)

    print()
    print(f"minimum of {reps} alternated repetitions; ratios are Basalt / opponent, "
          "so below 1.000 is a Basalt win")
    print(f"{'model':34} {'vs':10} {'pp ms':>8} {'them':>8} {'ratio':>7} "
          f"{'tg ms':>8} {'them':>8} {'ratio':>7} {'whole':>7}")
    print("-" * 104)
    for r in rows:
        prefill = r["our_prefill"] / r["their_prefill"]
        decode = r["our_decode"] / r["their_decode"]
        # Prefill plus the generated tokens: the quantity a caller waits for,
        # and the only one of the three that is a complete job.
        whole = ((r["our_prefill"] + TOKENS * r["our_decode"])
                 / (r["their_prefill"] + TOKENS * r["their_decode"]))
        print(f"{r['model']:34} {r['opponent']:10} "
              f"{r['our_prefill'] * 1000:8.1f} {r['their_prefill'] * 1000:8.1f} {prefill:7.3f} "
              f"{r['our_decode'] * 1000:8.3f} {r['their_decode'] * 1000:8.3f} {decode:7.3f} "
              f"{whole:7.3f}")
    print()
    print("mlx-lm's prefill stops at the first token and so includes one decode step;")
    print("Basalt's is measured on a fresh cache and is an upper bound. That column")
    print("is not one quantity, and the `whole` column is the honest comparison.")


if __name__ == "__main__":
    main()
