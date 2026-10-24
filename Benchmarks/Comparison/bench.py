#!/usr/bin/env python3
"""Cross-engine comparison harness: Basalt against llama.cpp and mlx-lm.

The claim this exists to test is "Basalt beats all currently known backends".
That claim is not currently checkable, and this harness is built around the
three reasons why -- so that each reason becomes a thing the code enforces
rather than a caveat someone remembers to write down.

  1. No external baseline had been measured. `llama.cpp` is now built with
     Metal at a pinned commit and is driven here as a first-class engine, not
     as a footnote. `mlx-lm` is the second, added because "all known backends"
     had quietly meant "the one backend we measured": mlx-lm is Apple's own and
     is the reference implementation for the MLX format, so an MLX result
     without it is an unopposed one.

**The matrix is not square, and that is a property of the engines.** llama.cpp
has no safetensors reader and `mlx_lm.gguf` only *exports* GGUF, so neither can
be pointed at the other's checkpoints. A GGUF row is Basalt against llama.cpp; an
MLX row is Basalt against mlx-lm; no row has all three. Every cell states its own
field in `opponents`, because "Basalt beat the field" otherwise reads as one
claim when it is two.

One consequence is worth stating up front: the MLX comparison is *stronger* than
the GGUF one. llama.cpp's CLI emits text, so `verify` can only compare text there
and identical text is evidence rather than proof of identical tokens. mlx-lm
accepts token ids and reports the ids it produced, so the MLX check is exact --
the same ids in, the same ids out.
  2. Every Basalt number so far was taken while a second toolchain was
     compiling, at load average 3.5-5.5, which makes all of them upper bounds
     on the time and therefore lower bounds on the speed. `measure` refuses to
     run at all unless the machine is quiet, and re-checks after every single
     repetition so that a daemon waking up mid-cell invalidates that cell
     instead of silently skewing it.
  3. Only one real backend existed. That one is not this harness's to fix, but
     the record it writes names every backend that was selected *and* every one
     that was rejected and why, so a future reader can tell which engine
     actually ran.

Four rules that are easy to get wrong and are enforced here rather than
documented:

  * **Correctness gates speed.** `verify` runs first and compares greedy output
    byte-for-byte. Two engines that produce different text are not comparable at
    any speed, and a harness that reports tokens/sec for divergent output is
    reporting a number about nothing.
  * **A record states its own coverage.** `verify` used to print six MATCH lines
    that a reader would naturally take as "Basalt is correct". They meant
    "Basalt is correct on ONE architecture at six quantisations", and the
    difference was not academic: the rotary pairing is chosen from the family
    name, so varying only the quantisation exercises one branch of that choice
    and inherits the other. The other branch was wrong for the entire life of
    the project -- every Gemma, Qwen, Phi, Falcon, StableLM, OLMo-2 and
    Starcoder2 checkpoint was rotated the llama way -- and no number of
    quantisations could have found it. So the record now names which
    architectures ran, which rotary pairing each exercised, which families were
    refused and for what, and which files were left out and why.
  * **Median and IQR, never mean and standard deviation.** Thermal throttling
    and scheduler interference both truncate at the fast end and have no bound
    at the slow end, so the distribution is skewed right. A mean of a
    right-skewed sample reports the tail; the median reports the typical token.
  * **Cold and warm are different populations.** The first run pays page-cache
    misses, dyld, and Metal shader compilation -- llama.cpp's embedded metallib
    took 12.4 s to load on the very first invocation on this machine and ~0.1 s
    afterwards. Averaging that into a warm number is how a 100x outlier gets
    laundered into a 10% claim, so the cold run is reported separately and never
    pooled.

Usage:
    ./bench.py preflight                 # is the machine quiet enough? (no measurement)
    ./bench.py calibrate                 # record the unthrottled speed-of-light probe
    ./bench.py verify                    # greedy output equality; safe on a busy machine
    ./bench.py measure                   # the real thing; refuses unless quiet
    ./bench.py measure --dry-run         # exercise the whole path, mark output invalid
    ./bench.py compare-loaded --before OLD --after NEW --models FILE.gguf
                                        # distinct paired observations under shared load
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BASALT_ROOT = HERE.parent.parent
REPO_ROOT = BASALT_ROOT.parent

# --------------------------------------------------------------------------
# Paths. Everything external lives outside the repository on purpose: a 4 GB
# checkout of a baseline engine is not this project's history.
# --------------------------------------------------------------------------

LLAMA_SRC = Path("/tmp/llamacpp/src")
LLAMA_BIN = Path("/tmp/llamacpp/build/bin")
LLAMA_COMPLETION = LLAMA_BIN / "llama-completion"
LLAMA_TOKENIZE = LLAMA_BIN / "llama-tokenize"
LLAMA_BENCH = LLAMA_BIN / "llama-bench"

BASALT_RUN = BASALT_ROOT / "Benchmarks" / ".build" / "release" / "BasaltRun"
SOCWATT = HERE / "socwatt"
DIESTATE = HERE / "diestate"

# mlx-lm: Apple's own, and the reference implementation for the MLX format.
# A virtualenv under /tmp for the same reason llama.cpp lives there -- a
# competitor's dependency tree is not this project's history -- and NOT the
# system Python, which nothing here is allowed to touch.
#
#     python3 -m venv /tmp/basalt-mlxlm-venv
#     /tmp/basalt-mlxlm-venv/bin/python -m pip install mlx-lm
MLXLM_PYTHON = Path("/tmp/basalt-mlxlm-venv/bin/python")
MLXLM_RUN = HERE / "mlxlm_run.py"

MODELS = Path("/tmp/basalt-models")
RESULTS = HERE / "results"
CALIBRATION_FILE = RESULTS / "calibration.json"

# Six quantisations of SmolLM2 and two other architectures.
#
# The six were the whole set for the life of the project, and six MATCH lines
# read as "Basalt is correct" when they meant "Basalt is correct on ONE
# architecture at six quantisations". That gap hid a real bug: the loader
# rotated every checkpoint in consecutive pairs, which is right for the llama
# lineage SmolLM2 belongs to and wrong for Gemma, Qwen, Phi, Falcon, StableLM,
# OLMo-2 and Starcoder2 -- and wrong invisibly, because the two pairings agree
# to first order in the angle. Adding a second quantisation could never have
# found it. Adding a second architecture did.
#
# Qwen2.5 and Qwen3 are here because `qwen2` and `qwen3` are the largest
# families on the other side of that decision after Gemma, and because they are
# structurally unlike each other as well as unlike SmolLM2: Qwen2.5 carries
# biases on all three attention projections, Qwen3 carries none and normalises
# queries and keys per head at a stated head width that is not the embedding
# width over the head count.
DEFAULT_MODELS = [
    "SmolLM2-135M-Instruct-Q4_0.gguf",
    "SmolLM2-135M-Instruct-Q4_K_M.gguf",
    "SmolLM2-135M-Instruct-Q5_K_M.gguf",
    "SmolLM2-135M-Instruct-Q6_K.gguf",
    "SmolLM2-135M-Instruct-Q8_0.gguf",
    "SmolLM2-135M-Instruct-f16.gguf",
    # A fourth architecture, and the reason this list is not three families in
    # six quantisations: OLMo 2 normalises AFTER each sub-block and ships no
    # `attn_norm`, and normalises whole query and key projections rather than
    # per head. Both were refusals until the runtime learned them.
    "OLMo-2-0425-1B-Instruct-Q4_K_M.gguf",
    "qwen2.5-0.5b-instruct-q6_k.gguf",
    "qwen2.5-0.5b-instruct-q8_0.gguf",
    "Qwen3-0.6B-Q8_0.gguf",
    # The only checkpoint here above a billion parameters, and the answer to
    # this file's own caveat that nothing under one supports a scale claim. It
    # is 2.5x the next largest and it compiles on BOTH paths: decode reads its
    # packed bytes in register, and prefill unpacks 1.31 B block parameters to
    # 2.44 GiB of resident fp16 against a 6.50 GiB ceiling. A 7B would not --
    # prefill residency is 2 x parameter count whatever the quantisation, so
    # the ceiling is a parameter count (~3.4 B) and not a file size.
    "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
    # The hybrid linear-attention family (Qwen3.5): every fourth block is gated full attention with half its head
    # rotated, the rest are gated delta-net blocks whose state is a matrix per value head and cannot be rewound.
    # Two quantisations of the 0.8B, a 2B K-quant, and a 9B that lives outside /tmp (absent
    # files are skipped like any other). The 9B is past the ceiling the Qwen2.5-1.5B comment above describes for
    # prefill, so its prefill runs on the host path. It lives in ~/.models/llm and is read-only there: symlink it
    # into /tmp/basalt-models (`ln -s ~/.models/llm/Ornith-1.5-9B-Q4_K_M.gguf /tmp/basalt-models/`), because the
    # correctness record is keyed by file name and a model named by absolute path would never match it.
    "Qwen3.5-0.8B-Q8_0.gguf",
    "Qwen3.5-0.8B-Q4_0.gguf",
    "Qwen3.5-2B-Q4_K_M.gguf",
    "Ornith-1.5-9B-Q4_K_M.gguf",
    # The first non-GGUF checkpoint in the set, and the only row with a
    # different opponent. It is here rather than behind `--models` because the
    # MLX loader spent its whole life with unit tests and no checkpoint, and a
    # format that is not in the default set is a format nobody runs. It is
    # deliberately the LAST entry so that the GGUF files above stay a
    # readable eight -- see the per-format tally `verify` prints.
    "mlx-qwen",
]

# GGUF checkpoints in the default set, as a count a reader can check against.
# The standing rule is that these are byte-identical to llama.cpp after every
# change; adding an MLX row must not turn "8/8" into a number nobody recognises.
DEFAULT_GGUF_COUNT = sum(1 for m in DEFAULT_MODELS if m.endswith(".gguf"))

# Files on this machine that are deliberately NOT in the default set, and why.
#
# Written down rather than simply omitted. A comparison whose model list is the
# list the winner happens to do well on is a comparison about nothing, and the
# only defence is to state what was left out at the same volume as what was put
# in. Every one of these is reachable with `--models` and every one of them is
# reported in the coverage block whether or not it was run.
EXCLUDED_MODELS = {
    "TinyLlama-1.1B-Chat-v1.0.Q2_K.gguf": (
        "No longer a quantisation gap -- Q2_K and the Q3_K tensors a Q2_K_M "
        "mix carries beside it now decode on the host and on Metal, and this "
        "file continues a short prompt exactly as llama.cpp continues it. It "
        "is excluded for the SAME reason as its Q4_K_M sibling below: "
        "TinyLlama's SentencePiece splits this prompt into 892 pieces where "
        "llama.cpp splits it into 889, so a text comparison grades the "
        "tokeniser and not the arithmetic. The decoder is held instead by "
        "Q2KAgreementTests, which reads 45 genuinely-Q2_K tensors through this "
        "packing and through the trusted Q4_K_M reading of the same weights."
    ),
    "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf": (
        "Diverges as TEXT because its SentencePiece splits this prompt into "
        "892 pieces where llama.cpp splits it into 889. The second reason it "
        "used to diverge -- Basalt's decoder dropping the leading space of the "
        "first generated piece -- is fixed; see `gemma-2b-it-q4_k_m.gguf` "
        "below. The architecture is verified instead by "
        "ArchitectureCheckpointTests, which feeds llama.cpp's identifiers "
        "straight in and gets llama.cpp's identifiers back, all 24 of them."
    ),
    "gemma-2b-it-q4_k_m.gguf": (
        "Verified at the IDENTIFIER level by GemmaCheckpointTests. It used to "
        "fail the text comparison on one character: Basalt's SentencePiece "
        "decoder stripped the leading space of the first generated piece -- "
        "correct at the start of a document, where the space is an encoding "
        "artefact, and wrong for a continuation, where it is the model's own "
        "token. llama.cpp keeps it, because its incremental path passes "
        "`lstrip = 0`. That divergence was in how identical tokens are "
        "RENDERED, it was invisible on every byte-level-BPE model in the "
        "default set, and it is why six MATCH lines never surfaced it. Fixed: "
        "`DecodingPosition` makes the caller say whether a run starts a "
        "document or resumes one, and the harness decodes generated tokens as "
        "the continuation they are."
    ),
    "gemma-4-E4B-it-UD-IQ2_M.gguf": (
        "Refused at the gate as `per-layer attention geometry`: it declares "
        "`gemma4.attention.key_length_swa = 256` against a `key_length` of "
        "512, and this runtime has one head width, one rotary table set and "
        "one cache plane geometry by construction. Behind that refusal sit "
        "four more it would hit -- per-layer embeddings, key/value cache "
        "sharing across layers, sliding-window attention, and per-layer "
        "rotary bases. Its quantisation is NOT the obstacle; every tensor "
        "type in the file is decodable. Listed here because a file on this "
        "machine that appears in neither list is the one outcome the rule "
        "above forbids."
    ),
}

# --------------------------------------------------------------------------
# The gate.
#
# Every threshold here was chosen against an observed failure on this machine,
# not picked for looking round.
# --------------------------------------------------------------------------

# The stated contamination window was load 3.5-5.5. 2.5 sits below that with
# margin while still being reachable on a machine that has a browser open.
MAX_LOAD_1 = 2.5
# 15% slower than the calibrated floor. Below that and you are inside the
# run-to-run noise of the probe itself; above it and something is stealing the
# clock. This is the check that actually works on this machine, because
# `pmset -g therm` reports nothing here at all.
MAX_PROBE_RATIO = 1.15
# Soak before the first measured run. Long enough for the die to leave its
# idle-clock boost and settle, short enough that the whole protocol finishes.
SOAK_SECONDS = 90.0
# Idle baseline for the energy figure. Whole-SoC counters include the machine's
# resting draw, and on a short run that is most of the total. Sampled repeatedly
# because consecutive one-second windows here have read 0.78 W and 4.40 W.
IDLE_BASELINE_SECONDS = 5.0
IDLE_BASELINE_SAMPLES = 7
# If the idle samples spread more than this fraction of their own median, the
# machine is not resting and there is no baseline to subtract.
MAX_IDLE_RELATIVE_SPREAD = 0.25
MIN_REPETITIONS = 5


class Refusal(Exception):
    """Raised when the harness will not produce a number.

    Deliberately not a warning. The failure mode this whole file exists to
    prevent is a plausible-looking measurement taken under conditions that
    invalidate it, and a warning on stderr is exactly how such a number gets
    published anyway.
    """


# --------------------------------------------------------------------------
# Machine state
# --------------------------------------------------------------------------


def read_die_state(reference_ns: float = 0.0) -> dict[str, Any]:
    if not DIESTATE.exists():
        raise Refusal(f"{DIESTATE} is not built; run `{HERE}/build.sh`")
    argv = [str(DIESTATE)]
    if reference_ns:
        argv += ["--reference-ns", str(reference_ns)]
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def load_calibration() -> dict[str, Any] | None:
    if CALIBRATION_FILE.exists():
        return json.loads(CALIBRATION_FILE.read_text())
    return None


def gate(
    state: dict[str, Any],
    calibration: dict[str, Any] | None,
    *,
    include_load_average: bool = True,
) -> list[str]:
    """Every reason the machine is unfit to measure on. Empty means fit.

    `include_load_average` is off once measuring has begun. See below.
    """
    problems: list[str] = []

    # Load average is a *preflight* instrument and nothing else. Once this
    # script is itself driving the workload -- and the 90-second soak exists
    # precisely to drive it hard -- the one-minute average is dominated by the
    # measurement, so re-checking it between repetitions refuses on load this
    # script created. A run died exactly that way at load 2.78 with a 6% idle
    # baseline, nominal thermals and AC power: every instrument that measures
    # the machine said fit, and the one that measures our own queue said stop.
    #
    # What actually detects a competitor mid-run is the fixed-work probe below.
    # It times a known quantity of work and compares it to calibration, so it
    # reports delivered speed rather than inferring it from a queue length, and
    # it cannot be fooled by the harness's own load.
    if include_load_average and state["load_1"] >= MAX_LOAD_1:
        problems.append(
            f"1-minute load average is {state['load_1']:.2f}, needs to be under "
            f"{MAX_LOAD_1}. Earlier Basalt numbers were taken at 3.5-5.5 and are "
            f"upper bounds because of it."
        )

    if state["thermal_state"] != "nominal":
        problems.append(
            f"NSProcessInfo.thermalState is '{state['thermal_state']}', needs "
            f"'nominal'. The die is already being managed."
        )

    if state["low_power_mode"]:
        problems.append("Low Power Mode is on, which caps clocks outright.")

    if state["power_source"] != "ac":
        problems.append(
            f"Power source is '{state['power_source']}'. On battery the SoC runs "
            f"to a different power target; a run taken there is not comparable "
            f"to one taken on AC."
        )

    limit = state["cpu_speed_limit"]
    if limit not in ("not_recorded", "100"):
        problems.append(
            f"pmset reports CPU_Speed_Limit={limit}. Anything below 100 means "
            f"the CPU is being clamped."
        )

    # The empirical check. `pmset -g therm` prints "No CPU power status has been
    # recorded" on this machine, so gating on it alone would pass
    # unconditionally and look like a check while being none.
    if calibration is None:
        problems.append(
            "No speed-of-light calibration on record. Run `./bench.py calibrate` "
            "on a quiet machine first -- without it the only throttle signal is "
            "pmset, which reports nothing on this hardware."
        )
    else:
        ratio = state["probe_ns"] / calibration["probe_ns"]
        if ratio > MAX_PROBE_RATIO:
            problems.append(
                f"Fixed-work probe is {ratio:.2f}x its calibrated floor "
                f"({state['probe_ns']:.0f} ns against {calibration['probe_ns']:.0f} ns), "
                f"over the {MAX_PROBE_RATIO}x limit. The die is slower right now "
                f"than it is when idle, whatever pmset says."
            )
        if calibration.get("machine") != machine_fingerprint():
            problems.append(
                "Calibration was taken on a different machine or OS build; "
                "re-run `./bench.py calibrate`."
            )

    return problems


def machine_fingerprint() -> str:
    build = subprocess.run(
        ["sw_vers", "-buildVersion"], capture_output=True, text=True
    ).stdout.strip()
    model = subprocess.run(
        ["sysctl", "-n", "hw.model"], capture_output=True, text=True
    ).stdout.strip()
    return f"{model}/{build}"


# --------------------------------------------------------------------------
# Provenance. A number without these is not reproducible and should not be
# quoted.
# --------------------------------------------------------------------------


def git_commit(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        return result.stdout.strip() + ("-dirty" if dirty else "")
    except subprocess.CalledProcessError:
        return "unknown"


def sha256(path: Path) -> str:
    """Digest of a file, or of a checkpoint DIRECTORY's weights and config.

    A GGUF checkpoint is one file and an MLX checkpoint is a directory, so a
    fingerprint that only knew how to open files would have silently reported
    `unknown` for every MLX cell -- the one field that makes a number
    attributable. Directories are digested over their sorted relative names and
    contents, so a renamed shard changes the digest.
    """
    digest = hashlib.sha256()
    if path.is_dir():
        for member in sorted(p for p in path.rglob("*") if p.is_file()):
            digest.update(str(member.relative_to(path)).encode())
            with member.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
        return digest.hexdigest()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_bytes(path: Path) -> int:
    """Bytes the checkpoint occupies, whether it is a file or a directory."""
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size


def is_mlx_checkpoint(path: Path) -> bool:
    """Whether this is an MLX checkpoint rather than a GGUF file.

    The same test ``MLXFormat`` uses: MLX recognises a *directory* carrying a
    `config.json`, GGUF recognises a file. This is what decides which competitor
    a model can be raced against, because neither competitor reads the other's
    format -- see ``ENGINES_BY_FORMAT``.
    """
    return path.is_dir() and (path / "config.json").is_file()


def stale_binary() -> str | None:
    """Whether `BasaltRun` predates the source it is supposed to have been built
    from.

    Compares the executable's mtime against the newest file under `Sources`,
    `Package.swift` and this directory's own `BasaltRun/`. A rebuild relinks and
    so always moves the mtime forward; an edited source that was never rebuilt
    does not. Deliberately one-directional -- it cannot tell a *correct* build
    from a lucky one, only an obviously stale build from a plausible one, which
    is the failure that actually happened.

    Dotfiles are skipped because they are not source and nothing compiles them.
    Finder writes `.DS_Store` into any directory a window has been opened on,
    which refused a whole verification run that was otherwise sound -- a gate
    that fires on something the build cannot depend on teaches people to pass
    `--force`, which is the opposite of what it is for.
    """
    if not BASALT_RUN.exists():
        return f"{BASALT_RUN} does not exist; run build.sh"
    built = BASALT_RUN.stat().st_mtime
    newest, newest_path = 0.0, None
    roots = [
        BASALT_ROOT / "Sources",
        HERE / "BasaltRun",
        BASALT_ROOT / "Package.swift",
        BASALT_ROOT / "Benchmarks" / "Package.swift",
    ]
    for root in roots:
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = [
                p
                for p in root.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.parts)
            ]
        else:
            continue
        for path in candidates:
            stamp = path.stat().st_mtime
            if stamp > newest:
                newest, newest_path = stamp, path
    if newest > built:
        return (
            f"{BASALT_RUN.name} was built at "
            f"{datetime.datetime.fromtimestamp(built).isoformat(timespec='seconds')} "
            f"but {newest_path} changed at "
            f"{datetime.datetime.fromtimestamp(newest).isoformat(timespec='seconds')}. "
            "The record would name a commit the binary was not built from. "
            "Rebuild: swift build --package-path Benchmarks -c release --product BasaltRun"
        )
    return None


def provenance(models: list[Path]) -> dict[str, Any]:
    build_flags = "unknown"
    cache = Path("/tmp/llamacpp/build/CMakeCache.txt")
    if cache.exists():
        wanted = (
            "CMAKE_BUILD_TYPE",
            "GGML_METAL:",
            "GGML_METAL_EMBED_LIBRARY",
            "GGML_ACCELERATE",
            "GGML_BLAS:",
            "LLAMA_CURL",
        )
        build_flags = ";".join(
            line.strip()
            for line in cache.read_text().splitlines()
            if any(line.startswith(w) for w in wanted)
        )

    return {
        "harness_sha256": sha256(Path(__file__)),
        # Fingerprinted beside the harness because it decides what mlx-lm was
        # actually asked to do -- whether EOS was disabled, whether the prompt
        # went in as ids, which sampler was built. A record naming a version of
        # mlx-lm but not the script driving it does not identify the run.
        "mlxlm_runner_sha256": sha256(MLXLM_RUN) if MLXLM_RUN.exists() else None,
        "basalt_commit": git_commit(BASALT_ROOT),
        # **The commit above describes the source tree, not the binary, and this
        # harness does not build.** A `measure` run stamps whatever
        # `git rev-parse` says while executing whatever `.build/release` happens
        # to hold, and nothing made those agree. That is not hypothetical: a
        # stored table once carried a decode figure a whole millisecond a token
        # away from a `headtohead.sh` record taken hours earlier, and the entire
        # difference was that the two ran different binaries -- the faster one
        # built from a working tree that is in no commit, so it cannot be
        # rebuilt and its number cannot be attributed to anything. So the binary
        # is fingerprinted too, and `stale_binary` refuses when it is older than
        # the source it is supposed to be.
        "basalt_run_sha256": sha256(BASALT_RUN) if BASALT_RUN.exists() else None,
        "basalt_run_built_at": (
            datetime.datetime.fromtimestamp(BASALT_RUN.stat().st_mtime).isoformat()
            if BASALT_RUN.exists()
            else None
        ),
        "llamacpp_commit": git_commit(LLAMA_SRC),
        "llamacpp_build_flags": build_flags,
        "os": {
            "product_version": platform.mac_ver()[0],
            "build_version": subprocess.run(
                ["sw_vers", "-buildVersion"], capture_output=True, text=True
            ).stdout.strip(),
            "machine": machine_fingerprint(),
            "arch": platform.machine(),
        },
        "mlxlm_versions": mlxlm_versions(),
        "models": {
            str(m): {
                "sha256": sha256(m),
                "bytes": model_bytes(m),
                "format": "mlx" if is_mlx_checkpoint(m) else "gguf",
                # Read off the filename, then cross-checked against what
                # llama.cpp reports the file type to be, because a mislabelled
                # file is a comparison between two quantisations.
                "quantisation_from_name": quantisation_of(m),
            }
            for m in models
        },
    }


def mlxlm_versions() -> dict[str, Any]:
    """What mlx-lm and mlx the venv actually holds, or why there is none.

    Recorded beside `llamacpp_commit` and for the same reason: a competitor's
    version is part of what a ratio is a ratio *of*.
    """
    if not MLXLM_PYTHON.exists():
        return {"available": False, "reason": f"{MLXLM_PYTHON} does not exist"}
    probe = (
        "import json,mlx.core,mlx_lm;"
        "print(json.dumps({'mlx_lm': getattr(mlx_lm,'__version__',None),"
        "'mlx': mlx.core.__version__}))"
    )
    result = subprocess.run(
        [str(MLXLM_PYTHON), "-c", probe], capture_output=True, text=True
    )
    if result.returncode != 0:
        return {"available": False, "reason": result.stderr.strip()[-400:]}
    return {"available": True, **json.loads(result.stdout)}


def quantisation_of(path: Path) -> str:
    # An MLX checkpoint states its packing in config.json rather than in its
    # name, and it is a *different scheme* from anything ggml writes -- affine
    # with the scale and bias in sibling planes -- so it is spelled differently
    # here too. A cell labelled `Q4_0` beside a cell labelled `MLX-4bit-g64` is
    # a reader's only warning that these are not the same 4 bits.
    if is_mlx_checkpoint(path):
        try:
            config = json.loads((path / "config.json").read_text())
        except (OSError, json.JSONDecodeError):
            return "mlx-unknown"
        block = config.get("quantization") or {}
        bits, group = block.get("bits"), block.get("group_size")
        if bits is None:
            return "mlx-f16"
        return f"MLX-{bits}bit-g{group}"
    # Case-insensitive, and normalised upward. Repositories disagree about the
    # spelling -- `SmolLM2-...-Q8_0.gguf` against `qwen2.5-...-q8_0.gguf` -- and
    # a case-sensitive pattern reported the second as "unknown", which made the
    # coverage block claim less than the run had actually covered.
    match = re.search(r"(f16|bf16|q\d[_a-z0-9]*|iq\d[_a-z0-9]*)", path.name, re.IGNORECASE)
    if not match:
        return "unknown"
    found = match.group(1)
    return found.lower() if found.lower() in ("f16", "bf16") else found.upper()


# --------------------------------------------------------------------------
# Statistics. Median and IQR, deliberately. See the module docstring.
# --------------------------------------------------------------------------


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarise(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    q1, q3 = quantile(values, 0.25), quantile(values, 0.75)
    return {
        "n": len(values),
        "median": statistics.median(values),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": min(values),
        "max": max(values),
    }


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------


@dataclass
class Cell:
    """One (engine, model, configuration) combination to measure."""

    engine: str
    model: Path
    prompt_file: Path
    tokens: int
    context: int
    batch: int
    threads: int
    flash_attention: str
    gpu_layers: int

    # The prompt as identifiers, for the engine that can be handed them. Empty
    # where they are not known yet, in which case that engine tokenises the file
    # itself and the record says which happened.
    prompt_ids: tuple[int, ...] = ()


def llama_tokenize(model: Path, prompt_file: Path, add_bos: bool) -> list[int]:
    argv = [str(LLAMA_TOKENIZE), "-m", str(model), "-f", str(prompt_file), "--ids"]
    if not add_bos:
        argv.append("--no-bos")
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    match = re.search(r"\[[\d,\s]*\]", out)
    if not match:
        raise Refusal(f"llama-tokenize produced no id list:\n{out}")
    return json.loads(match.group(0))


LLAMA_TIMINGS = {
    "load": re.compile(r"load time\s*=\s*([\d.]+) ms"),
    "prefill": re.compile(r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens"),
    "decode": re.compile(r"eval time\s*=\s*([\d.]+) ms /\s*(\d+) runs"),
    "total": re.compile(r"total time\s*=\s*([\d.]+) ms /\s*(\d+) tokens"),
}


def run_llama(cell: Cell, energy_json: Path | None) -> dict[str, Any]:
    """One llama.cpp completion, greedy, raw (no chat template)."""
    argv = [
        str(LLAMA_COMPLETION),
        "-m", str(cell.model),
        "-f", str(cell.prompt_file),
        # Raw completion. Without this llama.cpp enters conversation mode and
        # wraps the prompt in the checkpoint's chat template -- on this machine
        # that turned a 5-word prompt into 14 tokens, which would have made
        # every prefill comparison meaningless.
        "-no-cnv",
        "--no-escape",
        "-n", str(cell.tokens),
        # Greedy, spelled three ways because the defaults are not greedy:
        # temperature 0 collapses the distribution, top-k 1 forces argmax, and
        # a fixed seed makes the remaining RNG draw irrelevant.
        "--temp", "0",
        "--top-k", "1",
        "-s", "0",
        # Fixed token count on both sides. Without it a terminator ends one
        # engine early and the two runs do different amounts of work.
        "--ignore-eos",
        "-c", str(cell.context),
        "-b", str(cell.batch),
        "-ub", str(cell.batch),
        "-fa", cell.flash_attention,
        "-ngl", str(cell.gpu_layers),
        "-t", str(cell.threads),
        # llama.cpp warms up with an empty run by default, and now both engines
        # do: BasaltRun runs one untimed pass through its regions before its
        # isolated prefill, for the same reason. `--no-warmup` was passed here
        # while Basalt had no warm path, to keep both sides cold — but the two
        # colds were asymmetric: llama.cpp's weight upload happens in its
        # *untimed* load phase, where Basalt's first GPU use of a weight was
        # inside the timed prefill, worth 10-42 ms of buffer creation and
        # residency by the states/head split BasaltRun reports. Warm-standard
        # on both sides is the configuration both engines' users actually run.
    ]
    if energy_json:
        argv = [str(SOCWATT), "-o", str(energy_json), "--"] + argv

    started = time.monotonic()
    result = subprocess.run(argv, capture_output=True, text=True)
    wall = time.monotonic() - started
    if result.returncode != 0:
        raise Refusal(f"llama.cpp failed ({result.returncode}):\n{result.stderr[-2000:]}")

    stderr = result.stderr
    timings: dict[str, Any] = {}
    for name, pattern in LLAMA_TIMINGS.items():
        match = pattern.search(stderr)
        if match:
            timings[name + "_ms"] = float(match.group(1))
            if match.lastindex and match.lastindex >= 2:
                timings[name + "_count"] = int(match.group(2))

    prefill_ms = timings.get("prefill_ms")
    decode_ms = timings.get("decode_ms")
    decode_runs = timings.get("decode_count", 0)
    # llama.cpp reports the decode phase only as a total and a count, i.e. it
    # hands back a MEAN per token and nothing else. There is no per-token
    # distribution available without patching it, so the median and IQR for
    # this side are taken across whole-process repetitions rather than across
    # tokens. That is a coarser statistic than Basalt's and it is labelled as
    # such wherever it is used.
    mean_decode_step_s = (decode_ms / 1000.0 / decode_runs) if decode_runs else None

    file_type = None
    ft = re.search(r"file type\s*=\s*(\S+)", stderr)
    if ft:
        file_type = ft.group(1)

    return {
        "engine": "llama.cpp",
        "argv": argv,
        "text": result.stdout,
        "file_type": file_type,
        "prefill_seconds": prefill_ms / 1000.0 if prefill_ms is not None else None,
        "prefill_tokens": timings.get("prefill_count"),
        "mean_decode_step_seconds": mean_decode_step_s,
        "decode_tokens": decode_runs,
        "load_seconds": timings.get("load_ms", 0) / 1000.0,
        # Defined to match Basalt's time-to-first-token, which is one prefill
        # plus one decode step. llama.cpp does not report the first token's
        # arrival, so this is DERIVED, not observed, and inherits the mean.
        "derived_ttft_seconds": (
            prefill_ms / 1000.0 + mean_decode_step_s
            if prefill_ms is not None and mean_decode_step_s is not None
            else None
        ),
        "ttft_is_derived": True,
        "decode_is_mean_only": True,
        "process_seconds": wall,
    }


def run_basalt(cell: Cell, energy_json: Path | None) -> dict[str, Any]:
    """One Basalt generation, greedy, through the same process boundary."""
    record_path = RESULTS / "tmp-basalt.json"
    argv = [
        str(BASALT_RUN),
        "--model", str(cell.model),
        "--prompt-file", str(cell.prompt_file),
        "--tokens", str(cell.tokens),
        "--ctx", str(cell.context),
        # Matched to llama.cpp's -ub rather than left at Basalt's whole-prompt
        # default. A 795-token prompt is one GEMM at chunk 795 and two at chunk
        # 512, and those are different amounts of arithmetic per launch with
        # different arithmetic intensity. Leaving each engine on its own default
        # would compare two prefill strategies while calling it one number.
        "--prefill-chunk", str(cell.batch),
        "--ignore-eos",
        "--measure-prefill",
        "--json", str(record_path),
    ]
    if energy_json:
        argv = [str(SOCWATT), "-o", str(energy_json), "--"] + argv

    started = time.monotonic()
    result = subprocess.run(argv, capture_output=True, text=True)
    wall = time.monotonic() - started
    if result.returncode != 0:
        raise Refusal(f"basalt-run failed ({result.returncode}):\n{result.stderr[-2000:]}")

    record = json.loads(record_path.read_text())
    steps = record["timing"]["decode_step_seconds"]
    return {
        "engine": "basalt",
        "argv": argv,
        "text": record["generated"]["text"],
        # The two terms GGUF does not state and the loader decides from the
        # family name. Surfaced so that `verify` can say which *architectures*
        # it covered rather than only which files, which is the difference
        # between "Basalt is correct" and "Basalt is correct on one
        # architecture at six quantisations".
        "architecture": record.get("architecture", {}),
        "generated_tokens": record["generated"]["tokens"],
        "generated_byte_count": record["generated"]["byte_count"],
        "prompt_tokens": record["prompt"]["tokens"],
        "prompt_token_count": record["prompt"]["token_count"],
        "prompt_byte_count": record["prompt"]["byte_count"],
        "prefill_seconds": record["timing"]["prefill_seconds"],
        "ttft_seconds": record["timing"]["time_to_first_token_seconds"],
        "ttft_is_derived": False,
        "decode_step_seconds": steps,
        "decode_is_mean_only": False,
        "median_decode_step_seconds": statistics.median(steps) if steps else None,
        # The same statistic llama.cpp reports, computed the same way, so a
        # mean-to-mean comparison is available. Without it the headline compares
        # Basalt's MEDIAN per-token time against llama.cpp's MEAN per-token
        # time -- and on a right-skewed distribution the median is the smaller
        # number, so that comparison silently favours Basalt by exactly the
        # amount the distribution is skewed.
        "mean_decode_step_seconds": (sum(steps) / len(steps)) if steps else None,
        "load_seconds": record["timing"]["load_seconds"],
        "process_seconds": wall,
        "config": record["config"],
        "energy_in_process": record.get("energy"),
        "finish_reason": record["generated"]["finish_reason"],
    }


def run_mlxlm(cell: Cell, energy_json: Path | None) -> dict[str, Any]:
    """One mlx-lm generation, greedy, through the same process boundary.

    **Why mlx-lm is here at all.** The goal is stated against every known
    backend and only llama.cpp had ever been measured. mlx-lm is Apple's own and
    is the reference implementation for this checkpoint format, which makes it
    the strictest available oracle for the MLX path: unlike llama.cpp it can be
    handed token *ids*, so a disagreement cannot be blamed on tokenisation.

    **It cannot be raced on GGUF, and llama.cpp cannot be raced on MLX.** That is
    a property of the engines, not of this harness -- `mlx_lm.gguf` only
    *exports* GGUF, and llama.cpp has no safetensors reader. So the matrix is not
    square, and ``cells[].opponents`` says so per row rather than leaving a
    reader to assume every engine ran on everything.
    """
    if not MLXLM_PYTHON.exists():
        raise Refusal(
            f"mlx-lm is not installed at {MLXLM_PYTHON}. Create it with:\n"
            f"    python3 -m venv /tmp/basalt-mlxlm-venv\n"
            f"    /tmp/basalt-mlxlm-venv/bin/python -m pip install mlx-lm"
        )
    record_path = RESULTS / "tmp-mlxlm.json"
    # Ids, not text, wherever the caller has them. This is the one place a
    # comparison can be made stricter than the llama.cpp one: both engines are
    # handed the identical prompt ids, so tokenisation is outside the measured
    # region on both sides and outside the correctness claim entirely. Falling
    # back to the file means mlx-lm tokenises it itself, and the record says so
    # through `prompt_source`.
    prompt_argv = (
        ["--prompt-ids", ",".join(str(t) for t in cell.prompt_ids)]
        if cell.prompt_ids
        else ["--prompt-file", str(cell.prompt_file)]
    )
    argv = [
        str(MLXLM_PYTHON),
        str(MLXLM_RUN),
        "--model", str(cell.model),
        # Fixed token count, matching `--ignore-eos` on the other two engines: a
        # terminator that ended one engine early would have them doing different
        # amounts of work. `mlxlm_run.py` clears `eos_token_ids` to get it.
        "--tokens", str(cell.tokens),
        *prompt_argv,
        "--json", str(record_path),
    ]
    if energy_json:
        argv = [str(SOCWATT), "-o", str(energy_json), "--"] + argv

    started = time.monotonic()
    result = subprocess.run(argv, capture_output=True, text=True)
    wall = time.monotonic() - started
    if result.returncode != 0:
        # An engine that cannot load a model is a reportable outcome and not a
        # crash. `mlxlm_run.py` classifies the three distinct exceptions
        # mlx-lm raises for a GGUF path and emits a JSON record for each, so
        # the reason survives into the record rather than being a traceback.
        reason = result.stdout.strip() or result.stderr.strip()[-2000:]
        try:
            failure = json.loads(reason)
            reason = f"{failure['error']['reason']}: {failure['error'].get('message', '')}"
        except (json.JSONDecodeError, KeyError, TypeError):
            pass
        raise Refusal(f"mlx-lm failed ({result.returncode}): {reason}")

    record = json.loads(record_path.read_text())
    steps = record["decode_step_seconds"]
    return {
        "engine": "mlx-lm",
        "argv": argv,
        "text": record["text"],
        "generated_tokens": record["generated_tokens"],
        "prompt_tokens": record["prompt_tokens"],
        "prompt_token_count": record["prompt_token_count"],
        # mlx-lm's `prompt_time` stops when the FIRST TOKEN lands, so it covers
        # prefill plus one decode step. Not the same convention as llama.cpp's
        # `prompt eval time` or Basalt's isolated prefill, and stated rather than
        # quietly compared.
        "prefill_seconds": record["prefill_seconds"],
        "prefill_includes_first_decode_step": True,
        "prefill_tokens": record["prompt_token_count"],
        "ttft_seconds": record["time_to_first_token_seconds"],
        "ttft_is_derived": False,
        # Per token and observed, like Basalt's and unlike llama.cpp's, because
        # `stream_generate` yields once per token and each yield is timed. The
        # first yield is excluded: it carries prefill and a ~0.2 s detokenizer
        # construction that mlx-lm pays on every call.
        "decode_step_seconds": steps,
        "decode_is_mean_only": False,
        "median_decode_step_seconds": statistics.median(steps) if steps else None,
        "mean_decode_step_seconds": (sum(steps) / len(steps)) if steps else None,
        "generation_tps": record["generation_tps"],
        "load_seconds": record["load_seconds"],
        # Excluded from load_seconds and worth seeing: importing mlx and mlx_lm
        # is a fixed Python cost that neither compiled engine pays, and folding
        # it into a load comparison would be a statement about CPython.
        "import_seconds": record["import_seconds"],
        "detokenizer_init_seconds": record["detokenizer_init_seconds"],
        "process_seconds": wall,
        "finish_reason": record["finish_reason"],
        "natural_finish_reason": record["natural_finish_reason"],
        "peak_memory_gb": record["peak_memory_gb"],
    }


# Which competitor each checkpoint format can be raced against. Neither reads
# the other's files, so this is the shape of the matrix and not a policy.
ENGINES_BY_FORMAT = {"gguf": ("basalt", "llama.cpp"), "mlx": ("basalt", "mlx-lm")}

RUNNERS = {"basalt": run_basalt, "llama.cpp": run_llama, "mlx-lm": run_mlxlm}


# --------------------------------------------------------------------------
# Correctness. This runs before any timing and it decides whether timing means
# anything at all.
# --------------------------------------------------------------------------


# llama.cpp's CLI prints this after generation ends, whatever was generated.
# Verified empirically on this build by generating 8, 16, 24 and 25 tokens from
# the same prompt: the two newlines are present in all four, identical, and the
# 24-token output is a strict prefix of the 25-token output once they are
# removed. So this is the tool's epilogue and not model output.
LLAMA_CLI_EPILOGUE = "\n\n"


def normalise_completion(full_output: str, prompt_text: str) -> tuple[str, bool]:
    """Strip llama.cpp's prompt echo and its fixed CLI epilogue.

    Returns the completion and whether the epilogue was found.

    Deliberately NOT `rstrip()`. Stripping trailing whitespace would silently
    hide a real divergence in which one engine emits trailing newlines and the
    other does not -- which is exactly the kind of off-by-one-token difference
    this check exists to catch. Only the one known constant suffix is removed,
    and only when it is exactly present.
    """
    text = full_output
    if text.startswith(prompt_text):
        text = text[len(prompt_text):]
    if text.endswith(LLAMA_CLI_EPILOGUE):
        return text[: -len(LLAMA_CLI_EPILOGUE)], True
    return text, False


def architecture_coverage(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """What this run actually covered, in the terms that decide correctness.

    **Why the record has to say this itself.** Six MATCH lines are read as
    "Basalt is correct". They meant "Basalt is correct on one architecture at
    six quantisations", and the difference was load-bearing: the rotary pairing
    is chosen per *family*, so a matrix that varies only the quantisation
    exercises exactly one of the two branches and cannot tell you the other one
    is wired backwards. It was, for the life of the project.

    So the coverage block names the axis the file list obscures. Which
    architectures ran; which rotary pairing each of them exercised; whether both
    pairings were exercised at all; which families were refused and by which
    refusal. A reader who wants to know whether a claim generalises can see the
    shape of the evidence instead of counting filenames.
    """
    architectures: dict[str, dict[str, Any]] = {}
    for finding in findings:
        shape = finding.get("basalt_architecture") or {}
        family = shape.get("family")
        if not family:
            continue
        entry = architectures.setdefault(
            family,
            {
                "rope_pairing": shape.get("rope_pairing"),
                "activation": shape.get("activation"),
                "files": [],
                "quantisations": [],
                "matched": 0,
                "diverged": 0,
                "uncompared": 0,
            },
        )
        entry["files"].append(finding["model"])
        entry["quantisations"].append(finding["quantisation"])
        # Three outcomes, not two. A model whose opponent refused it was
        # compared against nothing, and counting that as a divergence would
        # report a disagreement that never happened -- while counting it as a
        # match would claim a verification that never happened either.
        verdict = finding.get("generated_text_match")
        entry["uncompared" if verdict is None else "matched" if verdict else "diverged"] += 1
        # A family whose two files disagree about the pairing is a loader that
        # decided it from something other than the family, which is a different
        # bug from any this block is about and has to be visible.
        if entry["rope_pairing"] != shape.get("rope_pairing"):
            entry["rope_pairing"] = "INCONSISTENT"

    by_pairing: dict[str, list[str]] = {}
    for family, entry in architectures.items():
        by_pairing.setdefault(entry["rope_pairing"] or "unknown", []).append(family)

    verified = {f for f, e in architectures.items() if e["matched"] and not e["diverged"]}
    missing = sorted({"interleaved", "halved"} - set(by_pairing))
    return {
        "architectures": architectures,
        "architecture_count": len(architectures),
        "families_verified": sorted(verified),
        "rope_pairings_exercised": {k: sorted(v) for k, v in sorted(by_pairing.items())},
        "rope_pairings_not_exercised": missing,
        "both_rope_pairings_exercised": not missing,
        "refused": [
            {"model": f["model"], "refusal": f.get("basalt_refusal")}
            for f in findings
            if f.get("basalt_supported") is False
        ],
        "excluded_from_default_set": EXCLUDED_MODELS,
        "note": (
            "The rotary pairing is decided from the family name and is stated "
            "nowhere in a GGUF file, so it is the term a quantisation sweep "
            "cannot reach. `rope_pairings_exercised` is therefore the number to "
            "read before quoting any correctness claim: a run that exercised "
            "one of them has tested one branch of that decision and inherited "
            "the other. A refusal is a result and is listed as one -- Basalt "
            "declining a family it cannot compute is the correct outcome, and "
            "is not the same as that family being untested."
        ),
    }


def verify_against_mlxlm(
    cell: Cell, basalt: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Basalt against mlx-lm on one MLX checkpoint, identifier for identifier.

    **This is a stricter check than the llama.cpp one, and it is worth saying
    why rather than letting it read as the same test on a different file.** The
    llama.cpp comparison is text equality with a caveat attached: its CLI emits
    text, so identical text is strong evidence of identical tokens and not
    proof. mlx-lm can be handed token ids and reports the ids it generated, so
    here the claim is the exact one -- the same ids in, the same ids out, and
    tokenisation is not part of the question at all.

    - Returns: the finding, and whether it matched.
    """
    prompt_ids = tuple(basalt["prompt_tokens"])
    fed = replace(cell, engine="mlx-lm", prompt_ids=prompt_ids)
    try:
        mlx = run_mlxlm(fed, None)
    except Refusal as refusal:
        print(f"  NO OPPONENT {cell.model.name}: {str(refusal).strip().splitlines()[0]}")
        return (
            {
                "model": cell.model.name,
                "quantisation": quantisation_of(cell.model),
                "format": "mlx",
                "opponent": "mlx-lm",
                "basalt_supported": True,
                "basalt_architecture": basalt["architecture"],
                "opponent_refusal": str(refusal).strip().splitlines()[0],
                # Unverifiable is not the same as verified, and not the same as
                # failed. `all_match` is left alone and the gap is named.
                "generated_text_match": None,
            },
            True,
        )

    theirs = mlx["generated_tokens"]
    ours = basalt["generated_tokens"]
    token_match = ours == theirs
    # Where they part, by index. "They differ" is not a finding.
    divergence = None
    if not token_match:
        limit = min(len(ours), len(theirs))
        index = next((i for i in range(limit) if ours[i] != theirs[i]), limit)
        divergence = {
            "first_differing_token_index": index,
            "common_prefix_tokens": ours[:index],
            "basalt_continues": ours[index : index + 12],
            "mlxlm_continues": theirs[index : index + 12],
        }
    finding = {
        "model": cell.model.name,
        "quantisation": quantisation_of(cell.model),
        "format": "mlx",
        "opponent": "mlx-lm",
        "basalt_supported": True,
        "basalt_architecture": basalt["architecture"],
        # Fed to mlx-lm rather than tokenised by it, so this is an identity and
        # not a comparison. Recorded anyway: if it ever stops being an identity
        # the harness has stopped feeding ids.
        "prompt_tokens_match": prompt_ids == tuple(mlx["prompt_tokens"]),
        "basalt_prompt_tokens": list(prompt_ids),
        "mlxlm_prompt_tokens": mlx["prompt_tokens"],
        "prompt_fed_as_ids": True,
        "generated_tokens_match": token_match,
        # Named the same as the GGUF findings so `measure`'s coverage gate and
        # the coverage block read one field across both formats. Here it is
        # backed by identifier equality, which is the stronger claim.
        "generated_text_match": token_match,
        "basalt_generated_tokens": ours,
        "mlxlm_generated_tokens": theirs,
        "basalt_text": basalt["text"],
        "mlxlm_text": mlx["text"],
        "text_match": basalt["text"] == mlx["text"],
        "basalt_finish_reason": basalt["finish_reason"],
        "mlxlm_natural_finish_reason": mlx["natural_finish_reason"],
        "divergence": divergence,
    }
    shape = basalt["architecture"]
    status = "MATCH" if token_match else "DIVERGES"
    print(
        f"  {status:9} {cell.model.name}  [{shape.get('family', '?')}, "
        f"rope {shape.get('rope_pairing', '?')}, {shape.get('activation', '?')}]"
        f"  vs mlx-lm"
    )
    print(
        f"            {len(ours)} generated ids compared directly "
        f"(prompt fed as {len(prompt_ids)} ids to both) -> "
        f"{'identical' if token_match else 'DISAGREE'}"
    )
    if not finding["text_match"] and token_match:
        # Identical ids rendered differently is a detokeniser difference and not
        # a model difference. Said out loud so it is not read as a divergence.
        print("            ids identical, rendered text differs (detokeniser only)")
    if divergence:
        print(f"            first difference at token {divergence['first_differing_token_index']}")
        print(f"              basalt: {divergence['basalt_continues']}")
        print(f"              mlx-lm: {divergence['mlxlm_continues']}")
    return finding, token_match


def command_verify(args: argparse.Namespace) -> int:
    """Greedy output equality, before anybody talks about speed.

    Correctness does not depend on how busy the machine is, so unlike `measure`
    this deliberately does NOT gate on load. A wrong answer is wrong at any
    load average.

    It does gate on a stale binary, for the same reason `measure` does and with
    more at stake: `measure` refuses to run at all unless a `verify` record
    already covers this configuration, so a correctness claim stamped against a
    commit that did not produce it is the one lie the whole protocol rests on.
    """
    RESULTS.mkdir(exist_ok=True)
    if stale := stale_binary():
        raise Refusal(stale)
    prompt_file = Path(args.prompt)
    prompt_text = prompt_file.read_text()
    models = [MODELS / name for name in args.models]

    findings: list[dict[str, Any]] = []
    coverage_gaps: list[str] = []
    all_match = True

    for model in models:
        if not model.exists():
            print(f"  SKIP {model.name}: not on disk")
            continue

        cell = Cell(
            engine="both",
            model=model,
            prompt_file=prompt_file,
            tokens=args.tokens,
            context=args.context,
            batch=args.batch,
            threads=args.threads,
            flash_attention=args.flash_attn,
            gpu_layers=args.gpu_layers,
        )

        # An engine refusing a model is a legitimate outcome and a reportable
        # one, not a crash. It is also the asymmetry most likely to flatter
        # whichever engine supports fewer formats: a comparison run only on the
        # quantisations both engines can load silently becomes a comparison on
        # the narrower engine's home ground.
        try:
            basalt = run_basalt(cell, None)
        except Refusal as refusal:
            print(f"  UNSUPPORTED {model.name}: basalt refused it")
            findings.append(
                {
                    "model": model.name,
                    "quantisation": quantisation_of(model),
                    "basalt_supported": False,
                    "basalt_refusal": str(refusal).strip().splitlines()[-1],
                    "generated_text_match": None,
                }
            )
            coverage_gaps.append(model.name)
            continue

        # An MLX checkpoint is raced against mlx-lm and never against
        # llama.cpp, which cannot read one. Split here rather than inside the
        # comparison because the two comparisons are not the same strength:
        # against llama.cpp only TEXT can be compared, because its CLI emits
        # text and re-tokenising it asks a different question. Against mlx-lm
        # the IDENTIFIERS can be compared, because both engines can be handed
        # the same ids and both report the ids they produced.
        if is_mlx_checkpoint(model):
            finding, matched = verify_against_mlxlm(cell, basalt)
            findings.append(finding)
            all_match = all_match and matched
            continue

        llama = run_llama(cell, None)
        llama_text, epilogue_found = normalise_completion(llama["text"], prompt_text)

        # Tokeniser agreement on the prompt, checked separately. If the two
        # engines split the prompt differently they are not doing the same
        # work, and any tokens/sec comparison between them is arithmetic on
        # incomparable units even when the output text happens to agree.
        llama_prompt_ids = llama_tokenize(model, prompt_file, add_bos=True)
        llama_prompt_ids_nobos = llama_tokenize(model, prompt_file, add_bos=False)
        basalt_prompt_ids = basalt["prompt_tokens"]
        prompt_match = basalt_prompt_ids in (llama_prompt_ids, llama_prompt_ids_nobos)

        text_match = basalt["text"] == llama_text
        # Where they diverge, to the character. "They differ" is not a finding;
        # "they agree for 61 characters and then Basalt says X where llama.cpp
        # says Y" is.
        divergence = None
        if not text_match:
            limit = min(len(basalt["text"]), len(llama_text))
            index = next(
                (i for i in range(limit) if basalt["text"][i] != llama_text[i]), limit
            )
            divergence = {
                "first_differing_character": index,
                "common_prefix": basalt["text"][:index],
                "basalt_continues": basalt["text"][index : index + 80],
                "llamacpp_continues": llama_text[index : index + 80],
            }

        finding = {
            "model": model.name,
            "quantisation": quantisation_of(model),
            "basalt_supported": True,
            # The family and the two conventions decided from it. Recorded per
            # finding rather than only in the summary so that a reader can see
            # which architecture each MATCH line is a MATCH *for*.
            "basalt_architecture": basalt["architecture"],
            "prompt_tokens_match": prompt_match,
            "basalt_prompt_tokens": basalt_prompt_ids,
            "llamacpp_prompt_tokens_with_bos": llama_prompt_ids,
            "llamacpp_prompt_tokens_without_bos": llama_prompt_ids_nobos,
            "basalt_prompt_byte_count": basalt["prompt_byte_count"],
            # Surfaced rather than assumed. If the epilogue ever stops being
            # present, the stripping above silently became a no-op and the
            # comparison is doing something other than what it says.
            "llamacpp_epilogue_found": epilogue_found,
            "generated_text_match": text_match,
            "basalt_text": basalt["text"],
            "llamacpp_text": llama_text,
            "basalt_generated_tokens": basalt["generated_tokens"],
            "basalt_generated_byte_count": basalt["generated_byte_count"],
            "basalt_finish_reason": basalt["finish_reason"],
            "divergence": divergence,
        }
        findings.append(finding)

        shape = basalt["architecture"]
        status = "MATCH" if text_match else "DIVERGES"
        print(
            f"  {status:9} {model.name}  [{shape.get('family', '?')}, "
            f"rope {shape.get('rope_pairing', '?')}, {shape.get('activation', '?')}]"
        )
        print(
            f"            prompt tokens: basalt {len(basalt_prompt_ids)} "
            f"({basalt['prompt_byte_count']} bytes) vs llama.cpp "
            f"{len(llama_prompt_ids)} with BOS / {len(llama_prompt_ids_nobos)} without"
            f"  -> {'agree' if prompt_match else 'DISAGREE'}"
        )
        if divergence:
            print(f"            first difference at character {divergence['first_differing_character']}")
            print(f"              basalt: {divergence['basalt_continues']!r}")
            print(f"              llama : {divergence['llamacpp_continues']!r}")
        all_match = all_match and text_match and prompt_match

    out = RESULTS / "correctness.json"
    out.write_text(
        json.dumps(
            {
                "kind": "correctness",
                "provenance": provenance([m for m in models if m.exists()]),
                "prompt": prompt_text,
                "tokens": args.tokens,
                "sampling": "greedy (temp 0, top-k 1, seed 0) on every side",
                "note": (
                    "The two comparisons here are NOT the same strength, and the "
                    "`opponent` field on each finding says which one it is. "
                    "Against llama.cpp (GGUF) the check is TEXT equality: its "
                    "CLI emits text, not ids, and re-tokenising its output would "
                    "be a different question, since re-tokenisation is not "
                    "guaranteed to reproduce a generation's id sequence. "
                    "Byte-identical text under greedy sampling is strong "
                    "evidence of identical tokens; it is not proof. Against "
                    "mlx-lm (MLX) the check is IDENTIFIER equality and it is "
                    "exact: both engines are handed the same prompt ids and both "
                    "report the ids they generated, so tokenisation is not part "
                    "of the question. A finding with `opponent_refusal` set was "
                    "verified against nothing, and is neither a match nor a "
                    "divergence."
                ),
                "all_match": all_match,
                # Named explicitly so that a later reader can see which models
                # were compared and which were quietly not. "Basalt wins on
                # every model we could run it on" is a materially weaker claim
                # than "Basalt wins", and the difference is this list.
                "models_basalt_cannot_load": coverage_gaps,
                "coverage_note": (
                    "Every model in this list was loadable by llama.cpp and "
                    "refused by Basalt. Any headline comparison is therefore "
                    "restricted to Basalt's supported subset, which is a "
                    "narrower claim than it appears."
                ),
                # The axis the file list hides. See architecture_coverage().
                "coverage": architecture_coverage(findings),
                "findings": findings,
            },
            indent=2,
        )
    )
    print(f"\n  written: {out}")

    # The coverage block, printed rather than left in the JSON. A reader who
    # takes away "six MATCH lines, so Basalt is correct" has read the run
    # exactly backwards, and the only fix that works is for the run to say what
    # it covered as loudly as it says what passed.
    coverage = architecture_coverage(findings)
    print(f"\n  COVERAGE: {coverage['architecture_count']} architecture(s)")
    for family, entry in sorted(coverage["architectures"].items()):
        print(
            f"    {family:10} rope {entry['rope_pairing']:12} {entry['activation']:9} "
            f"{entry['matched']} match / {entry['diverged']} diverge"
            + (f" / {entry['uncompared']} uncompared" if entry["uncompared"] else "")
            + f"   [{', '.join(entry['quantisations'])}]"
        )
    for pairing, families in coverage["rope_pairings_exercised"].items():
        print(f"    rotary {pairing:12} exercised by: {', '.join(families)}")
    if coverage["rope_pairings_not_exercised"]:
        print(
            f"    NOT EXERCISED: {', '.join(coverage['rope_pairings_not_exercised'])} rotation. "
            f"That branch of the loader is untested by this run."
        )
    for refusal in coverage["refused"]:
        print(f"    REFUSED  {refusal['model']}: {refusal['refusal']}")
    print("    not in the default set, and why:")
    for name, why in sorted(EXCLUDED_MODELS.items()):
        print(f"      {name}: {why.split('.')[0]}.")

    # The tally, per format and per opponent. Two engines were compared here and
    # they are not the same opponent on the same files, so one "N/N matched"
    # line would be a number about two different questions.
    for fmt, opponent in (("gguf", "llama.cpp"), ("mlx", "mlx-lm")):
        rows = [
            f
            for f in findings
            if f.get("basalt_supported") and (f.get("format", "gguf") == fmt)
        ]
        if not rows:
            continue
        compared = [f for f in rows if f.get("generated_text_match") is not None]
        matched = sum(1 for f in compared if f["generated_text_match"])
        basis = "identifiers" if fmt == "mlx" else "text"
        print(
            f"\n  vs {opponent:10} ({fmt}): {matched}/{len(compared)} matched on {basis}"
            + (
                f", {len(rows) - len(compared)} with no opponent"
                if len(rows) != len(compared)
                else ""
            )
        )

    if coverage_gaps:
        print(f"\n  Basalt could not load {len(coverage_gaps)}: {', '.join(coverage_gaps)}")
        print("  llama.cpp loads these. The comparison runs on Basalt's subset.")
    if not all_match:
        print("\n  Engines produce different output. That IS the finding.")
        print("  Do not run `measure` until this is resolved: a speed comparison")
        print("  between engines that produce different text compares nothing.")
        return 1
    return 0


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def measure_idle_baseline(dry_run: bool) -> tuple[dict[str, Any], float]:
    """The machine's resting draw, which every energy figure has to be net of.

    Repeated rather than sampled once, and summarised by median, because these
    counters are extremely spiky: consecutive one-second windows on this machine
    read 0.78 W and 4.40 W depending on whether a daemon happened to wake. A
    single sample is not a baseline, it is a coin flip.

    The spread is also used as evidence in its own right. If the inter-quartile
    range of the idle samples is a large fraction of their median, the machine
    is not idle, whatever the load average says -- and an energy number computed
    against that baseline would be quoting noise to three decimal places.
    """
    print(
        f"  measuring idle baseline: {IDLE_BASELINE_SAMPLES} x "
        f"{IDLE_BASELINE_SECONDS:.0f}s ..."
    )
    samples = []
    for index in range(IDLE_BASELINE_SAMPLES):
        path = RESULTS / f"idle-baseline-{index}.json"
        subprocess.run(
            [str(SOCWATT), "-o", str(path), "--idle", str(IDLE_BASELINE_SECONDS)], check=True
        )
        sample = json.loads(path.read_text())
        if not sample["available"]:
            raise Refusal("IOReport counters unavailable; energy cannot be reported")
        samples.append(sample)

    watts = [s["total_joules"] / s["seconds"] for s in samples if s["seconds"]]
    stats = summarise(watts)
    median_watts = stats["median"]
    relative_spread = stats["iqr"] / median_watts if median_watts else float("inf")

    print(
        f"  idle baseline: {median_watts:.2f} W median, IQR {stats['iqr']:.2f} W "
        f"({relative_spread * 100:.0f}% of median), range "
        f"{stats['min']:.2f}-{stats['max']:.2f} W"
    )
    # A noisy baseline disqualifies the *energy* figure and nothing else.
    # Timing is wall clock and does not subtract this number, so refusing the
    # whole run here would throw away a valid throughput comparison to protect
    # a claim the record can simply decline to make. The gates that do govern
    # timing -- load, the fixed-work probe, thermal state and power source --
    # have already passed by the time this runs.
    usable = relative_spread <= MAX_IDLE_RELATIVE_SPREAD
    if not usable:
        print(
            f"  ENERGY UNAVAILABLE: spread is over the "
            f"{MAX_IDLE_RELATIVE_SPREAD * 100:.0f}% limit, so joules per token are not "
            f"reported. Timing is unaffected and continues."
        )

    return (
        {
            "samples": samples,
            "watts": watts,
            "statistics": stats,
            "relative_spread": relative_spread,
            "baseline_usable": usable,
            "scope": "whole-soc",
        },
        median_watts if usable else None,
    )


def soak(cells: list[Cell], seconds_wanted: float) -> dict[str, Any]:
    """Drive the machine to thermal steady state before the first measurement.

    A die at idle clock is briefly *faster* than a die at steady state, so the
    first run of an unsoaked sequence is systematically optimistic and every
    later run pays for it. Soaking with the real workload rather than a
    synthetic load means the blocks that are about to be measured are the ones
    brought up to temperature.

    **Takes the cells rather than naming the engines.** It used to call
    `run_llama` and `run_basalt` outright, which is fine while every model is a
    GGUF and crashes the moment one is not: llama.cpp cannot open an MLX
    checkpoint, so the soak would have died before the first measurement on an
    MLX-only run. The engines that are about to race are the engines that soak.
    """
    engines = ", ".join(cell.engine for cell in cells)
    print(f"  soaking for {seconds_wanted:.0f}s with the workload under test ({engines})...")
    started = time.monotonic()
    iterations = 0
    while time.monotonic() - started < seconds_wanted:
        for cell in cells:
            RUNNERS[cell.engine](cell, None)
        iterations += 1
    state = read_die_state()
    print(
        f"  soaked: {iterations} iterations, thermal_state={state['thermal_state']}, "
        f"load_1={state['load_1']:.2f}"
    )
    return {"seconds": time.monotonic() - started, "iterations": iterations, "after": state}


def energy_summary(
    warm: list[dict[str, Any]], cell: Cell, idle_watts: float
) -> dict[str, Any]:
    """Joules per generated token, gross and net of the machine's resting draw.

    Both numbers are reported because neither alone is honest. The gross figure
    includes the idle draw the machine would have burned doing nothing, which
    systematically favours the faster engine -- it holds the measurement window
    open for less time and so is charged less idle. The net figure removes that,
    but it can go negative or near-zero if the baseline was taken under
    different conditions, which is itself a signal that the baseline is stale.

    Both are WHOLE-SOC, on both sides. IOReport's counters are in the power
    manager and have no notion of a process, so this is not "the energy Basalt
    used"; it is "the energy the machine used while Basalt was the only thing
    running". That is the same quantity measured for llama.cpp, which is the
    only reason the two are comparable at all.
    """
    # No baseline means no honest net figure, and the gross figure alone
    # systematically favours the faster engine -- it holds the window open for
    # less time and so is charged less idle. So energy is declined outright
    # rather than reported in a form that flatters whoever won on time.
    if idle_watts is None:
        return {
            "available": False,
            "scope": "whole-soc",
            "declined": "the idle baseline was too noisy to subtract",
        }

    usable = [r for r in warm if r["energy_whole_soc"]["available"]]
    if not usable:
        return {"available": False, "scope": "whole-soc"}

    gross = [r["energy_whole_soc"]["total_joules"] for r in usable]
    seconds = [r["energy_whole_soc"]["seconds"] for r in usable]
    net = [g - idle_watts * s for g, s in zip(gross, seconds)]

    net_stats = summarise(net)
    # A negative net means the machine drew LESS power running the engine than
    # it did during the idle baseline, which is not physical. It means the
    # baseline was taken under heavier conditions than the run -- a stale or
    # contaminated baseline. Surfaced rather than clamped to zero, because
    # clamping would turn a broken measurement into a plausible small number.
    baseline_invalid = net_stats["median"] < 0

    return {
        "available": True,
        "scope": "whole-soc",
        "baseline_invalid": baseline_invalid,
        "baseline_invalid_note": (
            "Net energy is negative: the machine drew less power running this "
            "engine than during the idle baseline. That is not physical; the "
            "baseline was taken under heavier load than the run. Do not quote "
            "net joules per token from this record."
            if baseline_invalid
            else None
        ),
        "note": (
            "Whole-SoC on BOTH engines, measured by the same external instrument "
            "(socwatt). Not per-process: these counters cannot be attributed to a "
            "task. Includes process startup and model load."
        ),
        "idle_watts_subtracted": idle_watts,
        "gross_joules": summarise(gross),
        "net_joules": net_stats,
        "gross_joules_per_token": summarise([g / cell.tokens for g in gross]),
        "net_joules_per_token": summarise([n / cell.tokens for n in net]),
        "by_block_joules": {
            block: summarise([r["energy_whole_soc"][f"{block}_joules"] for r in usable])
            for block in ("cpu", "gpu", "dram", "ane")
        },
        "dram_read_bytes": summarise([r["energy_whole_soc"]["dram_read_bytes"] for r in usable]),
        "dram_write_bytes": summarise(
            [r["energy_whole_soc"]["dram_write_bytes"] for r in usable]
        ),
    }


def one_repetition(
    cell: Cell,
    index: int,
    calibration: dict[str, Any] | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Runs one engine once, gated before and after."""
    runner = RUNNERS[cell.engine]
    energy_dir = RESULTS / "energy"
    energy_dir.mkdir(parents=True, exist_ok=True)

    before = read_die_state(calibration["probe_ns"] if calibration else 0)
    problems = gate(before, calibration, include_load_average=False)
    if problems and not dry_run:
        raise Refusal(
            f"machine became unfit before {cell.engine} repetition {index}:\n  - "
            + "\n  - ".join(problems)
        )

    energy_json = energy_dir / f"{cell.engine}-{cell.model.stem}-{index}.json"
    record = runner(cell, energy_json)
    record["energy_whole_soc"] = json.loads(energy_json.read_text())

    after = read_die_state(calibration["probe_ns"] if calibration else 0)
    after_problems = gate(after, calibration, include_load_average=False)
    # Checked after as well as before: a daemon that woke up during the run
    # would otherwise contaminate the sample invisibly. The cell is marked
    # rather than silently dropped, so the record shows what happened.
    record["contaminated"] = bool(after_problems)
    record["contamination_reasons"] = after_problems
    record["die_state_before"] = before
    record["die_state_after"] = after
    # The first run is a different population: cold page cache, cold dyld,
    # cold Metal pipeline state. Kept and labelled, never pooled.
    record["is_cold"] = index == 0

    if after_problems and not dry_run:
        raise Refusal(
            f"machine became unfit DURING {cell.engine} repetition {index}:\n  - "
            + "\n  - ".join(after_problems)
            + "\n  That repetition is discarded; the run is not salvageable."
        )
    return record


def race(
    cells: list[Cell],
    repetitions: int,
    calibration: dict[str, Any] | None,
    dry_run: bool,
    idle_watts: float,
) -> list[dict[str, Any]]:
    """Runs the engines against each other one repetition at a time.

    **The alternative is what this replaces, and it was quietly wrong.**
    Running every repetition of one engine and then every repetition of the
    other puts minutes of machine drift between the two halves of a ratio, and
    all of that drift lands on one side. It showed: the same cell, with no
    change to either engine, moved from 1.027 to 1.157 between two sessions
    that were each internally gated and valid — one taken on a cold quiet
    machine at 0.33 W idle, the other on a warm one at 4.05 W.

    So the engines alternate within a repetition, and **which of them goes
    first alternates too**, because whichever runs second inherits a die the
    other just warmed. Over a whole number of cycles each engine takes each
    position equally often, and the ratio stops being a statement about the
    order they were run in.

    **The rotation generalises the two-engine reversal rather than replacing
    it.** With three engines -- mlx-lm is the third -- reversing gives the
    middle engine the middle slot every single time, which is precisely the
    defect this exists to remove. Rotating by the repetition index gives every
    engine every position; on two cells it *is* the old reversal, so no
    previously recorded two-engine cell changes meaning.

    - Complexity: O(*repetitions* × *cells*) process launches.
    """
    runs: dict[str, list[dict[str, Any]]] = {cell.engine: [] for cell in cells}
    for index in range(repetitions):
        shift = index % len(cells)
        order = cells[shift:] + cells[:shift]
        for cell in order:
            runs[cell.engine].append(one_repetition(cell, index, calibration, dry_run))
    return [
        summarise_cell(cell, runs[cell.engine], repetitions, idle_watts) for cell in cells
    ]


def summarise_cell(
    cell: Cell,
    runs: list[dict[str, Any]],
    repetitions: int,
    idle_watts: float,
) -> dict[str, Any]:
    warm = [r for r in runs if not r["is_cold"]]
    cold = [r for r in runs if r["is_cold"]]

    def field_of(records: list[dict], key: str) -> list[float]:
        return [r[key] for r in records if r.get(key) is not None]

    # llama.cpp is the only engine here with no per-token distribution; it
    # reports a total and a count, so its median is taken across processes.
    # Basalt and mlx-lm both yield per token and both get a real median.
    decode_key = (
        "mean_decode_step_seconds"
        if cell.engine == "llama.cpp"
        else "median_decode_step_seconds"
    )
    ttft_key = "derived_ttft_seconds" if cell.engine == "llama.cpp" else "ttft_seconds"

    summary = {
        "engine": cell.engine,
        "model": cell.model.name,
        "format": "mlx" if is_mlx_checkpoint(cell.model) else "gguf",
        # Who this cell could actually be raced against, stated per row. The
        # matrix is not square: llama.cpp cannot read an MLX checkpoint and
        # mlx-lm cannot read a GGUF, so "Basalt beat the field" means a
        # different field on different rows.
        "opponents": list(
            ENGINES_BY_FORMAT["mlx" if is_mlx_checkpoint(cell.model) else "gguf"]
        ),
        "quantisation": quantisation_of(cell.model),
        "config": {
            "tokens": cell.tokens,
            "context": cell.context,
            "batch": cell.batch,
            "ubatch": cell.batch,
            "threads": cell.threads,
            "flash_attention": cell.flash_attention,
            "gpu_layers": cell.gpu_layers,
        },
        "repetitions": repetitions,
        "warm": {
            "prefill_seconds": summarise(field_of(warm, "prefill_seconds")),
            "time_to_first_token_seconds": summarise(field_of(warm, ttft_key)),
            "decode_step_seconds": summarise(field_of(warm, decode_key)),
            # Mean on BOTH engines, so the headline can be checked against a
            # comparison that does not mix statistics. llama.cpp has no choice
            # but to report a mean; this is Basalt held to the same standard.
            "decode_step_seconds_mean_matched": summarise(
                field_of(warm, "mean_decode_step_seconds")
            ),
            "process_seconds": summarise(field_of(warm, "process_seconds")),
        },
        "cold": {
            "prefill_seconds": field_of(cold, "prefill_seconds"),
            "time_to_first_token_seconds": field_of(cold, ttft_key),
            "decode_step_seconds": field_of(cold, decode_key),
            "process_seconds": field_of(cold, "process_seconds"),
        },
        "ttft_is_derived": runs[0]["ttft_is_derived"],
        "decode_is_mean_only": runs[0]["decode_is_mean_only"],
        "energy": energy_summary(warm, cell, idle_watts),
        "any_contaminated": any(r["contaminated"] for r in runs),
        "runs": runs,
    }
    return summary


def command_measure(args: argparse.Namespace) -> int:
    RESULTS.mkdir(exist_ok=True)
    calibration = load_calibration()

    # Before anything else, and before the machine gate: a stale binary makes
    # every number below an answer about a tree nobody can name.
    if stale := stale_binary():
        raise Refusal(stale)

    if args.repetitions < MIN_REPETITIONS:
        raise Refusal(
            f"{args.repetitions} repetitions is below the {MIN_REPETITIONS} the "
            f"protocol requires. A median and an IQR over fewer than five points "
            f"are not summaries of anything."
        )

    state = read_die_state(calibration["probe_ns"] if calibration else 0)
    problems = gate(state, calibration)

    if problems:
        print("REFUSING TO MEASURE. The machine is not fit:\n")
        for problem in problems:
            print(f"  - {problem}")
        print()
        if not args.dry_run:
            print("  Nothing was measured and nothing was written.")
            print("  Re-run this exact command when the machine is quiet:\n")
            print(f"    {shlex_join(sys.argv)}\n")
            return 1
        print("  --dry-run: proceeding anyway. Output will be marked INVALID and")
        print("  must not be quoted as a result.\n")

    # Correctness first. A speed number for engines that disagree is not a
    # result, so the harness will not even collect one.
    correctness = RESULTS / "correctness.json"
    if not correctness.exists():
        raise Refusal(
            "No correctness record. Run `./bench.py verify` first -- comparing "
            "the speed of two engines before checking they produce the same text "
            "is the single commonest way these comparisons go wrong."
        )
    verdict = json.loads(correctness.read_text())
    if not verdict["all_match"] and not args.dry_run:
        raise Refusal(
            "The last `verify` found the engines producing different output. "
            "Fix that first; a speed comparison between them measures nothing."
        )

    # The correctness record has to be about the configuration being measured.
    # Verifying on a 5-token prompt and then measuring an 795-token one would
    # leave the entire prefill GEMM path unverified -- and that is precisely the
    # path where two engines are most likely to disagree numerically, because it
    # is where accumulation order differs.
    prompt_text = Path(args.prompt).read_text()
    verified_models = {
        f["model"] for f in verdict["findings"] if f.get("generated_text_match")
    }
    mismatches = []
    if verdict["prompt"] != prompt_text:
        mismatches.append("the prompt differs from the one that was verified")
    if verdict["tokens"] != args.tokens:
        mismatches.append(
            f"verified at {verdict['tokens']} tokens, measuring at {args.tokens}"
        )
    unverified = [m for m in args.models if m not in verified_models]
    if unverified:
        mismatches.append(f"never verified: {', '.join(unverified)}")
    if mismatches:
        message = (
            "The correctness record does not cover what you are about to "
            "measure:\n  - " + "\n  - ".join(mismatches) + "\n  Re-run `verify` "
            "with the same --prompt, --tokens and --models."
        )
        if not args.dry_run:
            raise Refusal(message)
        print(f"  WARNING (dry run, would refuse): {message}\n")
    else:
        print(
            f"  correctness: {len(verified_models)} model(s) verified "
            f"byte-identical at this exact configuration"
        )

    models = [MODELS / name for name in args.models if (MODELS / name).exists()]
    if not models:
        raise Refusal(f"none of {args.models} are in {MODELS}")

    prompt_file = Path(args.prompt)

    # The prompt as ids, per model, so mlx-lm is fed identifiers rather than
    # text. Taken from the verify record, which is the same prompt at the same
    # token count -- the gate above has already refused if it is not.
    ids_by_model = {
        f["model"]: tuple(f.get("basalt_prompt_tokens") or ())
        for f in verdict["findings"]
    }

    def cell_for(engine: str, model: Path) -> Cell:
        return Cell(
            engine=engine,
            model=model,
            prompt_file=prompt_file,
            tokens=args.tokens,
            context=args.context,
            batch=args.batch,
            threads=args.threads,
            flash_attention=args.flash_attn,
            gpu_layers=args.gpu_layers,
            prompt_ids=ids_by_model.get(model.name, ()),
        )

    idle, idle_watts = measure_idle_baseline(args.dry_run)

    # Soaked with whichever engines the first model can actually be raced
    # against. Naming llama.cpp unconditionally would crash the soak on an
    # MLX-only run, before a single number was taken.
    first_format = "mlx" if is_mlx_checkpoint(models[0]) else "gguf"
    soak_record = soak(
        [cell_for(engine, models[0]) for engine in ENGINES_BY_FORMAT[first_format]],
        args.soak,
    )

    cells = []
    for model in models:
        # Which competitor this checkpoint has. Neither reads the other's
        # format, so this is not a choice -- it is the shape of the matrix, and
        # it is why `cells[].opponents` exists.
        engines = ENGINES_BY_FORMAT["mlx" if is_mlx_checkpoint(model) else "gguf"]
        print(f"  racing {' against '.join(engines)} on {model.name} ...")
        cells.extend(
            race(
                [cell_for(engine, model) for engine in engines],
                args.repetitions,
                calibration,
                args.dry_run,
                idle_watts,
            )
        )

    bad_baseline = [c["engine"] for c in cells if c["energy"].get("baseline_invalid")]
    invalid = bool(problems) or any(c["any_contaminated"] for c in cells)
    report = {
        "kind": "measurement",
        "valid": not invalid,
        "invalid_reasons": problems
        + (
            ["one or more cells were contaminated mid-run"]
            if any(c["any_contaminated"] for c in cells)
            else []
        )
        + (
            [
                f"net energy went negative for {', '.join(bad_baseline)}: the idle "
                f"baseline was taken under heavier load than the runs"
            ]
            if bad_baseline
            else []
        ),
        "dry_run": args.dry_run,
        "provenance": provenance(models),
        "gate": {
            "max_load_1": MAX_LOAD_1,
            "max_probe_ratio": MAX_PROBE_RATIO,
            "calibration": calibration,
            "state_at_start": state,
        },
        "idle_baseline": idle,
        "idle_watts": idle_watts,
        "soak": soak_record,
        "sampling": "greedy on both sides: temperature 0, top-k 1, seed 0, no penalties",
        "caveats": CAVEATS,
        "cells": cells,
    }
    out = RESULTS / ("measurement-INVALID.json" if invalid else "measurement.json")
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n  written: {out}")
    if invalid:
        print("  Marked INVALID. These numbers must not be quoted.")
        return 1
    return 0


CAVEATS = [
    "THE MATRIX IS NOT SQUARE. llama.cpp cannot read an MLX checkpoint and "
    "mlx-lm cannot read a GGUF -- `mlx_lm.gguf` only exports. So a GGUF row is "
    "Basalt against llama.cpp and an MLX row is Basalt against mlx-lm, and "
    "there is no row on which all three ran. `cells[].opponents` states the "
    "field per row. 'Basalt beat the field' therefore means a different field "
    "on different rows, and the two fields have never been compared to each "
    "other on anything.",
    "MLX and GGUF 4-bit are not the same 4 bits. MLX affine quantisation keeps "
    "one fp16 scale and one fp16 bias per group in sibling planes; ggml's "
    "Q4_0 interleaves a single scale into the block. At group 64 that is 4.5 "
    "bits per weight against 4.5, but the checkpoints are separately quantised "
    "from separately trained releases and are not bit-comparable. Quantisation "
    "is spelled `MLX-4bit-g64` rather than `Q4_0` for exactly this reason.",
    "mlx-lm's prefill number is its own `prompt_time`, which stops when the "
    "FIRST TOKEN lands -- so it covers prefill plus one decode step. "
    "llama.cpp's `prompt eval time` and Basalt's isolated prefill do not. The "
    "three prefill figures are therefore NOT the same quantity and must not be "
    "put in one column without the convention beside them.",
    "mlx-lm pays two fixed Python costs no compiled engine pays: importing mlx "
    "and mlx_lm, and constructing a streaming detokeniser on every "
    "`stream_generate` call (~0.2 s on a 151k vocabulary). Both are reported "
    "separately -- `import_seconds`, `detokenizer_init_seconds` -- and the "
    "second lands inside any externally measured time-to-first-token. Subtract "
    "it before comparing TTFT, or the comparison is partly about CPython.",
    "Energy on BOTH sides is whole-SoC, not per-process. IOReport's PMP counters "
    "live in the power manager, which knows about silicon blocks and not about "
    "tasks. Subtract idle_watts * seconds before quoting joules per token.",
    "llama.cpp reports its decode phase only as a total and a token count, i.e. a "
    "MEAN per token. Basalt reports every individual decode step. The median and "
    "IQR for llama.cpp are therefore taken across process repetitions, not across "
    "tokens, and are a coarser statistic than Basalt's.",
    "BECAUSE OF THAT, the headline decode_step_seconds compares Basalt's MEDIAN "
    "per-token time against llama.cpp's MEAN per-token time. On a right-skewed "
    "distribution the median is the smaller number, so that comparison favours "
    "Basalt by however much the distribution is skewed. Use "
    "decode_step_seconds_mean_matched for a mean-to-mean comparison; if the two "
    "disagree, the skew is the story.",
    "Thread count is pinned for llama.cpp (-t) but Basalt exposes no equivalent "
    "flag, so its degree of CPU parallelism is unpinned and unrecorded. With "
    "-ngl 99 most work is on the GPU and this matters little, but it is not "
    "controlled.",
    "Greedy tie-breaking differs in principle: Basalt breaks an argmax tie "
    "towards the lower token id, llama.cpp's top-k sort does not specify. A tie "
    "would produce a divergence that is not a bug in either engine.",
    "llama.cpp's time-to-first-token is DERIVED (prompt eval time + mean decode "
    "step), because its CLI does not report when the first token arrived. "
    "Basalt's is observed directly.",
    "Basalt's --prefill-chunk is forced to equal llama.cpp's -ub so both chunk "
    "the prefill identically. Neither engine's default was accepted: llama.cpp "
    "defaults to -b 2048 -ub 512 with flash attention 'auto', Basalt to a "
    "single whole-prompt pass. Both are pinned in cells[].config.",
    "Read correctness.json's `coverage` block before quoting any correctness "
    "claim from this file. Which MODELS ran is in the filenames; which "
    "ARCHITECTURES ran is not, and the architecture is what decides the rotary "
    "pairing and the feed-forward non-linearity. A sweep that varies only the "
    "quantisation exercises one branch of that decision and silently inherits "
    "the other -- which is exactly how this project ran every checkpoint in "
    "consecutive-pair rotation for its whole life while six MATCH lines said "
    "it was correct.",
    "These cells are small models: 135M, 0.5B and 0.6B. A model this size does "
    "not stress memory bandwidth the way a 7B does, and per-token fixed "
    "overhead dominates. The results do not generalise across model SCALES "
    "even where they now span several architectures, and 'beats all known "
    "backends' is not supported by anything under a billion parameters.",
    "`--ignore-eos` had to be made to mean the same thing on both sides before "
    "any model whose greedy answer reaches end-of-sequence could be compared. "
    "llama.cpp's flag implies `--logit-bias EOS-inf`, i.e. the token is never "
    "chosen; BasaltRun's meant only 'do not stop', so the same run emitted "
    "end-of-sequence and then repeated it. On SmolLM2 at this prompt length "
    "that never came up. On a gemma-2b-it it turned two engines that agreed "
    "into a DIVERGES with 64 <eos> on one side.",
    "Basalt's isolated prefill is measured on a fresh cache immediately before "
    "the generation run, so it pays first-touch allocation that the in-stream "
    "prefill does not. It has been observed LONGER than the whole "
    "time-to-first-token as a result. Treat prefill_seconds as an upper bound.",
    "tokens/sec is not comparable across tokenisers. Both token counts and byte "
    "counts are recorded so the reader can check whether the two engines split "
    "the prompt the same way.",
    "Generated-token-id equality is not verified, only text equality. See "
    "correctness.json's note.",
]


def shlex_join(argv: list[str]) -> str:
    import shlex

    return " ".join(shlex.quote(a) for a in argv)


# --------------------------------------------------------------------------
# Remaining commands
# --------------------------------------------------------------------------


def command_preflight(args: argparse.Namespace) -> int:
    calibration = load_calibration()
    state = read_die_state(calibration["probe_ns"] if calibration else 0)
    problems = gate(state, calibration)
    print(json.dumps(state, indent=2))
    if problems:
        print("\nNOT FIT TO MEASURE:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nFit to measure.")
    return 0


def command_calibrate(args: argparse.Namespace) -> int:
    """Record the machine's unthrottled speed of light.

    Takes the MINIMUM over many repetitions, not the median: the fastest time
    ever observed is the closest available estimate of an unperturbed die, and
    every source of error here can only make a sample slower.
    """
    RESULTS.mkdir(exist_ok=True)
    state = read_die_state()
    if state["load_1"] >= MAX_LOAD_1 and not args.force:
        print(
            f"REFUSING TO CALIBRATE at load {state['load_1']:.2f}. A reference "
            f"taken on a busy machine is too slow, which would raise the ceiling "
            f"and let every later contaminated run through the gate. This is the "
            f"one measurement that MUST be taken on an idle machine."
        )
        return 1
    out = subprocess.run(
        [str(DIESTATE), "--calibrate", "--reps", str(args.reps)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    record = json.loads(out)
    record["machine"] = machine_fingerprint()
    record["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    CALIBRATION_FILE.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))
    print(f"\n  written: {CALIBRATION_FILE}")
    return 0


def command_compare_loaded(args: argparse.Namespace) -> int:
    from loaded_comparison import command_compare_loaded as compare
    try:
        return compare(args, sys.modules[__name__])
    except ValueError as error:
        raise Refusal(str(error)) from error


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser, *, opponents: bool = True) -> None:
        # The same defaults for `verify` and `measure`, so that the correctness
        # record and the timing record are about the same configuration. They
        # are checked against each other before any measurement is taken.
        p.add_argument("--models", nargs="+", default=DEFAULT_MODELS if opponents else None, required=not opponents)
        # The long prompt by default. A five-token prompt makes prefill a
        # rounding error and a GEMV, so it tests neither the compute-bound
        # regime nor the kernel that regime uses. 795 tokens is a real GEMM.
        p.add_argument("--prompt", default=str(HERE / "prompt-long.txt"))
        p.add_argument("--tokens", type=int, default=64)
        p.add_argument("--context", type=int, default=1024)
        # Recorded on both sides rather than accepting either engine's default:
        # llama.cpp defaults to -b 2048 -ub 512 -fa auto, Basalt to a whole-prompt
        # prefill. Silently accepting both is how a comparison ends up measuring
        # two different configurations.
        p.add_argument("--batch", type=int, default=512)
        if opponents:
            p.add_argument("--threads", type=int, default=4)
            p.add_argument("--flash-attn", default="on", choices=["on", "off", "auto"])
            p.add_argument("--gpu-layers", type=int, default=99)

    preflight = sub.add_parser("preflight", help="report machine fitness; measures nothing")
    preflight.set_defaults(func=command_preflight)

    calibrate = sub.add_parser("calibrate", help="record the unthrottled speed-of-light probe")
    calibrate.add_argument("--reps", type=int, default=40)
    calibrate.add_argument("--force", action="store_true")
    calibrate.set_defaults(func=command_calibrate)

    verify = sub.add_parser("verify", help="greedy output equality; safe on a busy machine")
    add_common(verify)
    verify.set_defaults(func=command_verify)

    measure = sub.add_parser("measure", help="the real thing; refuses unless the machine is quiet")
    add_common(measure)
    measure.add_argument("--repetitions", type=int, default=7)
    measure.add_argument("--soak", type=float, default=SOAK_SECONDS)
    measure.add_argument(
        "--dry-run",
        action="store_true",
        help="exercise the whole path on a busy machine; output is marked INVALID",
    )
    measure.set_defaults(func=command_measure)

    loaded = sub.add_parser("compare-loaded", help="balanced A/B observations under shared load; not quiet absolute claims")
    add_common(loaded, opponents=False)
    loaded.add_argument("--before", required=True, help="preserved release BasaltRun executable with its adjacent .bundle resources")
    loaded.add_argument("--after", default=str(BASALT_RUN), help="candidate release BasaltRun executable")
    loaded.add_argument("--output", help="unused JSON output path; raw runs are retained beside it")
    loaded.add_argument("--repetitions", type=int, default=8, help="even pairs per arm, minimum 6")
    loaded.add_argument("--soak", type=float, default=SOAK_SECONDS)
    loaded.add_argument("--decode-batch", type=int, default=8)
    loaded.add_argument("--backends", default="metal,reference", help="matched BasaltRun backend list for both arms")
    loaded.add_argument("--timeout", type=float, default=120, help="timeout per child, seconds")
    loaded.set_defaults(func=command_compare_loaded)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except Refusal as refusal:
        print(f"\nREFUSED: {refusal}\n", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
