#!/usr/bin/env python3
"""
Single-shot greedy generation probe for mlx-lm, for cross-engine benchmark harnesses.

Prints one JSON record on stdout. Everything mlx-lm / transformers / MLX might print
is redirected to stderr, so stdout is guaranteed to be exactly one JSON document.

Design notes (verified empirically against mlx-lm 0.31.3 / mlx 0.32.2):

  * Token ids in.  ``mlx_lm.generate.stream_generate`` declares
    ``prompt: Union[str, mx.array, List[int]]`` and does
    ``if not isinstance(prompt, mx.array): ... prompt = mx.array(prompt)``.
    A plain ``list[int]`` is therefore passed straight through with no tokenisation.
    We use that path by default so tokenisation never enters the measurement.

  * Greedy.  ``mlx_lm.sample_utils.make_sampler(temp=0.0)`` returns
    ``lambda x: mx.argmax(x, axis=-1)`` -- literal argmax, no RNG involved.

  * No early EOS stop.  There is no argument for this: ``stream_generate`` hardcodes
    ``if token in tokenizer.eos_token_ids: break``.  ``TokenizerWrapper.__setattr__``
    special-cases ``eos_token_ids``, so assigning ``tokenizer.eos_token_ids = []``
    empties the set and the break can never fire.  Verified: with EOS cleared,
    ``stream_generate`` emits token-for-token the same ids as the raw
    ``generate_step`` generator (which has no EOS logic at all).
    We still report where EOS *would* have stopped, via ``natural_finish_reason``.

  * One yield per token.  With EOS cleared, ``stream_generate`` yields exactly
    ``max_tokens`` responses: ``max_tokens - 1`` from the loop plus a final summary
    response that carries the last token.  Collecting ``response.token`` from every
    yield gives each generated id exactly once, in order.
    (Caveat, only relevant if you re-enable EOS: on an EOS stop the final summary
    response carries the EOS token itself even though it is absent from the text.)

  * Timing.  See the ``timing_convention`` block in the emitted record.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA_VERSION = 1
ENGINE = "mlx-lm"


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mlxlm_probe.py",
        description="Run one greedy mlx-lm generation and print a JSON record on stdout.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model", required=True, help="Path to an MLX checkpoint directory (or HF repo id).")
    p.add_argument("--tokens", type=int, required=True, help="Exact number of tokens to generate (max_tokens).")

    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt-ids", help="Explicit prompt token ids, e.g. '1,2,3' or '[1, 2, 3]'.")
    src.add_argument("--prompt-file", help="File holding either a JSON array of ids or raw prompt text.")
    src.add_argument("--prompt", help="Prompt text (tokenised locally, then fed as ids).")

    p.add_argument("--json", dest="json_out", help="Also write the JSON record to this path.")
    p.add_argument(
        "--raw-text-prompt",
        action="store_true",
        help="Fallback path: hand the text to stream_generate as a str and let mlx-lm "
             "tokenise it internally, instead of tokenising here and passing ids.",
    )
    p.add_argument(
        "--chat-template",
        action="store_true",
        help="Wrap --prompt / --prompt-file text in the model's chat template before tokenising.",
    )
    p.add_argument(
        "--add-special-tokens",
        choices=("auto", "true", "false"),
        default="auto",
        help="add_special_tokens for local tokenisation of text prompts. 'auto' reproduces "
             "mlx-lm's own rule (add unless the text already starts with the BOS token). "
             "Default: auto.",
    )
    p.add_argument(
        "--stop-on-eos",
        action="store_true",
        help="Restore mlx-lm's default behaviour of stopping at an EOS token. Off by default: "
             "the harness fixes the token budget across engines.",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=0,
        help="Throwaway generations before the measured one. The first generation in a process "
             "pays extra Metal kernel-compilation cost (~0.14s of prefill on an M1 for a 0.5B "
             "model). Default 0 (measure cold).",
    )
    p.add_argument("--seed", type=int, default=0, help="mx.random.seed value. Irrelevant for argmax; set for hygiene.")
    p.add_argument("--indent", type=int, default=None, help="json.dumps indent for stdout. Default: single line.")
    return p


def parse_ids(text: str, where: str) -> List[int]:
    """Accept '[1, 2, 3]', '1,2,3', or whitespace-separated ints."""
    text = text.strip()
    if text.startswith("["):
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: looks like JSON but did not parse: {exc}") from exc
        if not isinstance(value, list) or not all(isinstance(i, int) for i in value):
            raise ValueError(f"{where}: JSON must be a flat array of integers")
        return [int(i) for i in value]

    parts = [tok for tok in text.replace(",", " ").split() if tok]
    if not parts:
        raise ValueError(f"{where}: no token ids found")
    try:
        return [int(tok) for tok in parts]
    except ValueError as exc:
        raise ValueError(f"{where}: not a list of integers ({exc})") from exc


def looks_like_id_array(text: str) -> bool:
    stripped = text.strip()
    if not stripped.startswith("["):
        return False
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(value, list) and all(isinstance(i, int) for i in value)


# ---------------------------------------------------------------- error labelling


def classify_load_error(exc: BaseException, model: str) -> str:
    """Give the harness a stable reason string so it can refuse rather than crash."""
    path = Path(model)
    name = type(exc).__name__
    lowered = model.lower().rstrip("/")

    if lowered.endswith(".gguf"):
        # mlx-lm has no GGUF reader. mlx_lm.gguf only exports (convert_to_gguf).
        # Pointing load() at a .gguf file raises NotADirectoryError on
        # "<file>.gguf/config.json"; a missing one raises HFValidationError because
        # mlx-lm falls through to treating the string as a Hugging Face repo id.
        return "unsupported_format_gguf"
    if path.is_dir() and any(path.glob("*.gguf")) and not any(path.glob("*.safetensors")):
        return "unsupported_format_gguf"
    if name == "HFValidationError":
        return "path_not_found_or_invalid_repo_id"
    if isinstance(exc, (FileNotFoundError, NotADirectoryError)) and "config.json" in str(exc):
        return "not_an_mlx_checkpoint"
    if isinstance(exc, FileNotFoundError) and "safetensors" in str(exc):
        return "no_safetensors_weights"
    return "load_failed"


# ------------------------------------------------------------------------- work


def run(args: argparse.Namespace, record: Dict[str, Any]) -> None:
    t_import = time.perf_counter()
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load
    import mlx_lm

    record["import_seconds"] = time.perf_counter() - t_import
    record["mlx_lm_version"] = getattr(mlx_lm, "__version__", None)
    record["mlx_version"] = getattr(mx, "__version__", None)
    record["python_version"] = platform.python_version()
    record["platform"] = f"{platform.system()} {platform.release()} {platform.machine()}"
    try:
        info = mx.device_info()
        record["device"] = {
            "name": info.get("device_name"),
            "memory_size_bytes": info.get("memory_size"),
            "max_recommended_working_set_size_bytes": info.get("max_recommended_working_set_size"),
        }
    except Exception:
        record["device"] = None

    mx.random.seed(args.seed)

    # -- load, timed on its own -------------------------------------------------
    # lazy=False makes load_model() run mx.eval(model.parameters()), so weights are
    # materialised here and do not leak into the prefill measurement.
    record["load_stage"] = "loading"
    t_load = time.perf_counter()
    model, tokenizer = load(args.model, lazy=False)
    mx.eval(model.parameters())
    mx.synchronize()
    record["load_seconds"] = time.perf_counter() - t_load
    record["load_stage"] = "loaded"
    record["peak_memory_gb_after_load"] = mx.get_peak_memory() / 1e9

    record["tokenizer_class"] = type(getattr(tokenizer, "_tokenizer", tokenizer)).__name__
    record["bos_token"] = tokenizer.bos_token
    record["bos_token_id"] = getattr(tokenizer, "bos_token_id", None)
    default_eos = sorted(int(i) for i in tokenizer.eos_token_ids)
    record["eos_token_ids"] = default_eos

    # -- build the prompt -------------------------------------------------------
    prompt_ids: Optional[List[int]] = None
    prompt_text: Optional[str] = None

    if args.prompt_ids is not None:
        prompt_ids = parse_ids(args.prompt_ids, "--prompt-ids")
        record["prompt_source"] = "ids"
    else:
        if args.prompt is not None:
            raw = args.prompt
            record["prompt_source"] = "text"
        else:
            raw = Path(args.prompt_file).read_text()
            if looks_like_id_array(raw):
                prompt_ids = parse_ids(raw, "--prompt-file")
                record["prompt_source"] = "file-ids"
            else:
                record["prompt_source"] = "file-text"

        if prompt_ids is None:
            if args.chat_template:
                prompt_ids = list(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": raw}], add_generation_prompt=True
                    )
                )
                record["chat_template_applied"] = True
                prompt_text = tokenizer.decode(prompt_ids)
            else:
                record["chat_template_applied"] = False
                prompt_text = raw
                if args.add_special_tokens == "auto":
                    # mlx-lm's own rule from stream_generate().
                    add_special = tokenizer.bos_token is None or not raw.startswith(tokenizer.bos_token)
                else:
                    add_special = args.add_special_tokens == "true"
                record["add_special_tokens"] = add_special
                prompt_ids = list(tokenizer.encode(raw, add_special_tokens=add_special))

    record.setdefault("chat_template_applied", False)
    record["prompt_tokens"] = [int(i) for i in prompt_ids]
    record["prompt_token_count"] = len(prompt_ids)
    record["prompt_text"] = prompt_text if prompt_text is not None else tokenizer.decode(prompt_ids)

    # -- greedy sampler ---------------------------------------------------------
    sampler = make_sampler(temp=0.0)
    record["sampler"] = "mlx_lm.sample_utils.make_sampler(temp=0.0) -> mx.argmax"
    record["temperature"] = 0.0
    record["greedy"] = True

    # -- EOS policy -------------------------------------------------------------
    if args.stop_on_eos:
        record["eos_policy"] = "default (stream_generate breaks on tokenizer.eos_token_ids)"
    else:
        tokenizer.eos_token_ids = []
        record["eos_policy"] = "disabled (tokenizer.eos_token_ids cleared to an empty set)"
    record["eos_stop_enabled"] = bool(args.stop_on_eos)

    # -- pre-build a detokenizer so we can price it -----------------------------
    # TokenizerWrapper.detokenizer is a property that CONSTRUCTS a fresh
    # BPEStreamingDetokenizer on every access, walking the whole vocab. It costs
    # ~0.2s for Qwen2's 151k vocab and stream_generate does it before generating,
    # so it lands inside any externally measured time-to-first-token.
    t_detok = time.perf_counter()
    _ = tokenizer.detokenizer
    record["detokenizer_init_seconds"] = time.perf_counter() - t_detok
    record["detokenizer_class"] = type(_).__name__

    # -- optional warmup --------------------------------------------------------
    record["warmup_runs"] = int(args.warmup)
    for _i in range(max(0, args.warmup)):
        for _r in stream_generate(
            model, tokenizer, prompt=list(prompt_ids), max_tokens=min(4, args.tokens), sampler=sampler
        ):
            pass

    # -- the measured generation ------------------------------------------------
    stream_prompt: Any
    if args.raw_text_prompt:
        if record["prompt_text"] is None:
            raise ValueError("--raw-text-prompt requires a text prompt (--prompt or --prompt-file)")
        stream_prompt = record["prompt_text"]
        record["prompt_passed_as"] = "str (mlx-lm tokenised internally)"
    else:
        stream_prompt = list(int(i) for i in prompt_ids)
        record["prompt_passed_as"] = "list[int] (no tokenisation inside the timed region)"

    tokens: List[int] = []
    segments: List[str] = []
    per_yield: List[float] = []
    last = None

    t_mark = time.perf_counter()
    t_start = t_mark
    for response in stream_generate(
        model, tokenizer, prompt=stream_prompt, max_tokens=args.tokens, sampler=sampler
    ):
        now = time.perf_counter()
        per_yield.append(now - t_mark)
        t_mark = now
        tokens.append(int(response.token))
        segments.append(response.text)
        last = response
    total_wall = time.perf_counter() - t_start

    if last is None:
        raise RuntimeError("stream_generate produced no responses")

    record["generated_tokens"] = tokens
    record["generated_token_count"] = len(tokens)
    record["text"] = "".join(segments)
    record["text_decoded"] = tokenizer.decode(tokens)
    record["finish_reason"] = last.finish_reason

    # Where EOS *would* have ended it, had we not disabled the check.
    eos_hits = [i for i, tok in enumerate(tokens) if tok in default_eos]
    record["eos_encountered"] = bool(eos_hits)
    record["first_eos_index"] = eos_hits[0] if eos_hits else None
    record["natural_finish_reason"] = "stop" if eos_hits else "length"

    # -- timings ----------------------------------------------------------------
    record["time_to_first_token_seconds"] = per_yield[0]
    record["per_yield_seconds"] = per_yield
    record["decode_step_seconds"] = per_yield[1:]
    record["decode_step_convention"] = (
        "One entry per generated token EXCLUDING the first. Index 0 of per_yield_seconds "
        "covers detokenizer construction + prefill + the first decode step, so it is "
        "reported separately as time_to_first_token_seconds and omitted here. "
        "len(decode_step_seconds) == generated_token_count - 1."
    )
    record["total_generate_wall_seconds"] = total_wall

    # mlx-lm's own numbers, straight off the final GenerationResponse.
    record["prompt_tps"] = last.prompt_tps
    record["generation_tps"] = last.generation_tps
    record["mlx_lm_prompt_tokens"] = last.prompt_tokens
    record["mlx_lm_generation_tokens"] = last.generation_tokens
    record["prefill_seconds"] = (last.prompt_tokens / last.prompt_tps) if last.prompt_tps else None
    record["prefill_convention"] = (
        "mlx-lm's own prompt_time, recovered as prompt_tokens / prompt_tps. mlx-lm starts this "
        "clock after the detokenizer is built and stops it when the first token lands, so it "
        "covers prefill PLUS the first decode step, and excludes detokenizer_init_seconds. "
        "That is why prefill_seconds < time_to_first_token_seconds."
    )
    record["peak_memory_gb"] = last.peak_memory
    record["timing_convention"] = {
        "load_seconds": "mlx_lm.utils.load(lazy=False) + mx.eval(params) + mx.synchronize().",
        "import_seconds": "Cost of importing mlx / mlx_lm. Excluded from load_seconds.",
        "detokenizer_init_seconds": (
            "Cost of one TokenizerWrapper.detokenizer access. stream_generate pays this on every "
            "call, before generating. Subtract it from time_to_first_token_seconds for a "
            "compute-only TTFT."
        ),
        "time_to_first_token_seconds": (
            "Wall clock from just before the stream_generate call to the first yield. Includes "
            "detokenizer construction, wired_limit setup, prefill and the first decode step."
        ),
        "prefill_seconds": "mlx-lm's convention; see prefill_convention.",
        "decode_step_seconds": "see decode_step_convention.",
        "generation_tps": "mlx-lm's own: generation_tokens / (time since the first token).",
        "prompt_tps": "mlx-lm's own: prompt_tokens / prefill_seconds.",
        "peak_memory_gb": "mx.get_peak_memory() at the final yield; process-wide, not reset per run.",
    }


# ------------------------------------------------------------------------- main


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine": ENGINE,
        "model_path": args.model,
        "requested_tokens": args.tokens,
        "ok": False,
    }

    real_stdout = sys.stdout
    exit_code = 0

    # Anything mlx-lm, transformers or MLX prints goes to stderr, so stdout stays
    # exactly one JSON document. mlx-lm's wired_limit(), for one, print()s a
    # [WARNING] to stdout for models near the working-set limit.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            run(args, record)
            record["ok"] = True
        except BaseException as exc:  # noqa: BLE001 - the harness wants the reason, not a crash
            stage = record.get("load_stage", "importing")
            reason = classify_load_error(exc, args.model) if stage != "loaded" else "generate_failed"
            record["ok"] = False
            record["error"] = {
                "reason": reason,
                "stage": stage,
                "type": type(exc).__name__,
                "module": type(exc).__module__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            record.setdefault("finish_reason", "error")
            exit_code = 2

    payload = json.dumps(record, indent=args.indent, ensure_ascii=False)
    print(payload, file=real_stdout, flush=True)
    if args.json_out:
        Path(args.json_out).write_text(payload + "\n")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
