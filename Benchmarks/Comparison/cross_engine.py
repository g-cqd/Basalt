#!/usr/bin/env python3
"""Cross-engine serving benchmark: Basalt vs llama-server vs Magnitude vs Ollama vs mlx-lm.

Measures the same three workloads over each server's OpenAI-compatible `/v1/chat/completions` endpoint:
  1. Single-stream TTFT and decode throughput on `prompt-long.txt` (64 tokens, greedy).
  2. Multi-turn prefix-reuse TTFT across 3 turns sharing `prompt-long.txt` as system prompt.
  3. 4-way concurrent streaming aggregate throughput (testing continuous batching).

Usage:
  cross_engine.py --model ~/Models/basalt/Ornith-1.5-9B-Q4_K_M.gguf --engines basalt,llama
  cross_engine.py --url http://127.0.0.1:8000 --label magnitude --model ornith-1.5-9b
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PROMPT_LONG = (HERE / "prompt-long.txt").read_text()


def env_snapshot(tag: str) -> str:
    out = subprocess.run(
        ["bash", "-c", f'source "{HERE}/env_state.sh" && env_snapshot "{tag}"'],
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    print(out, flush=True)
    return out


def wait_ready(base: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(base + path, timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
        time.sleep(0.4)
    raise TimeoutError(f"Server at {base} did not become ready within {timeout}s")


def stream_chat(base: str, payload: dict) -> dict:
    body = dict(payload)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first: float | None = None
    chunks = 0
    text_parts: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                    if delta.get("content"):
                        text_parts.append(delta["content"])
    end = time.perf_counter()
    ttft = (first - t0) if first is not None else (end - t0)
    decode_s = max(1e-6, end - (first if first is not None else t0))
    completion_tokens = usage.get("completion_tokens") or max(1, chunks)
    return {
        "ttft_ms": ttft * 1000.0,
        "total_s": end - t0,
        "decode_tok_s": max(0, completion_tokens - 1) / decode_s if completion_tokens > 1 else 0.0,
        "completion_tokens": completion_tokens,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "cached_tokens": usage.get("cached_prefix_tokens")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "text": "".join(text_parts),
    }


def launch_engine(
    engine: str, model: str, port: int, ctx: int, slots: int,
    dflash_model: str | None = None, kv_cache: str | None = None,
) -> subprocess.Popen | None:
    if engine in ("basalt", "basalt-dflash2", "basalt-tq4", "basalt-dflash2-tq4"):
        binary = REPO / "Serve/.build/release/basalt"
        if not binary.exists():
            raise FileNotFoundError(f"{binary} not built; run swift build -c release in Serve/")
        cmd = [
            "taskpolicy", "-c", "utility", str(binary),
            "--model", model, "--serve", "--port", str(port),
            "--ctx", str(ctx), "--slots", str(slots),
        ]
        if engine in ("basalt-dflash2", "basalt-dflash2-tq4"):
            if not dflash_model:
                return None
            cmd += ["--dflash-model", dflash_model]
        if engine in ("basalt-tq4", "basalt-dflash2-tq4"):
            cmd += ["--kv-cache", "tq4"]
        elif kv_cache:
            cmd += ["--kv-cache", kv_cache]
    elif engine == "llama":
        binary = shutil.which("llama-server")
        if not binary:
            return None
        cmd = [
            "taskpolicy", "-c", "utility", binary,
            "-m", model, "--port", str(port),
            "-c", str(ctx * slots), "-np", str(slots),
            "--reasoning-budget", "0",
        ]
    elif engine == "magnitude":
        binary = shutil.which("magnitude")
        if not binary:
            return None
        cmd = [binary, "serve", model, "--port", str(port)]
    elif engine == "mlx":
        binary = shutil.which("mlx_lm.server")
        if not binary:
            return None
        cmd = [binary, "--model", model, "--port", str(port)]
    elif engine == "ollama":
        return None  # Expects running Ollama daemon at --url / 11434
    else:
        raise ValueError(f"Unknown engine '{engine}'")

    log_path = Path(f"/tmp/cross-engine-{engine}.log")
    log_handle = log_path.open("w")
    proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT, start_new_session=True)
    proc._log_handle = log_handle  # type: ignore[attr-defined]
    return proc


def stop_engine(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=10)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    handle = getattr(proc, "_log_handle", None)
    if handle:
        handle.close()


def run_workloads(base: str, model_id: str, max_tokens: int, concurrency: int) -> dict:
    extra = {"model": model_id, "temperature": 0, "enable_thinking": False,
             "chat_template_kwargs": {"enable_thinking": False}}

    # Warm-up (1 short request so JIT/pipeline compilation does not pollute timed runs).
    stream_chat(base, {**extra, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4})

    # 1. Single-stream TTFT + decode speed (unique prefix so no prefix cache hit).
    single = stream_chat(base, {
        **extra,
        "messages": [
            {"role": "system", "content": f"[run {time.time_ns()}] " + PROMPT_LONG},
            {"role": "user", "content": "Summarise the text above in three crisp sentences."},
        ],
        "max_tokens": max_tokens,
    })

    # 2. Multi-turn prefix reuse (3 turns sharing the long system prompt).
    messages: list[dict] = [{"role": "system", "content": f"[chat {time.time_ns()}] " + PROMPT_LONG}]
    questions = [
        "Summarise the passage in one sentence.",
        "Name one specific detail mentioned.",
        "Restate that detail in five words.",
    ]
    turns = []
    for q in questions:
        messages.append({"role": "user", "content": q})
        res = stream_chat(base, {**extra, "messages": messages, "max_tokens": 32})
        turns.append({"ttft_ms": res["ttft_ms"], "cached_tokens": res["cached_tokens"],
                      "prompt_tokens": res["prompt_tokens"]})
        messages.append({"role": "assistant", "content": res["text"]})

    # 3. N-way concurrent streaming throughput.
    prompts = [
        "Write four short facts about the Pacific Ocean.",
        "Write four short facts about Mount Everest.",
        "Write four short facts about the Sahara Desert.",
        "Write four short facts about the Amazon River.",
    ][:concurrency]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                stream_chat, base,
                {**extra, "messages": [{"role": "user", "content": p}], "max_tokens": 48},
            )
            for p in prompts
        ]
        results = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    agg_tokens = sum(r["completion_tokens"] for r in results)
    return {
        "single_ttft_ms": round(single["ttft_ms"], 1),
        "single_decode_tok_s": round(single["decode_tok_s"], 2),
        "turn1_ttft_ms": round(turns[0]["ttft_ms"], 1),
        "turn2_ttft_ms": round(turns[1]["ttft_ms"], 1),
        "turn3_ttft_ms": round(turns[2]["ttft_ms"], 1),
        "turn2_cached": turns[1]["cached_tokens"],
        "concurrent_n": concurrency,
        "concurrent_agg_tok_s": round(agg_tokens / max(1e-6, wall_s), 2),
        "concurrent_med_ttft_ms": round(statistics.median(r["ttft_ms"] for r in results), 1),
        "concurrent_wall_s": round(wall_s, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Path to GGUF or model name (for --url / ollama)")
    parser.add_argument("--engines", default="basalt,llama",
                        help="Comma-separated engines to auto-launch (basalt,basalt-dflash2,basalt-tq4,llama,magnitude,ollama,mlx)")
    parser.add_argument("--dflash-model", help="Optional DFlash/DFlash2 draft GGUF path for basalt-dflash2")
    parser.add_argument("--kv-cache", help="Optional Basalt --kv-cache precision (f16,f32,kivi4,kivi2,tq4,tq2)")
    parser.add_argument("--url", help="Benchmark an already-running OpenAI-compatible server instead of auto-launching")
    parser.add_argument("--label", default="custom", help="Label for --url server")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--json-out", help="Optional path to write raw JSON results")
    args = parser.parse_args()

    model_path = str(Path(args.model).expanduser())
    model_id = Path(model_path).stem
    before = env_snapshot("before")
    summary: dict[str, dict] = {}

    if args.url:
        wait_ready(args.url)
        summary[args.label] = run_workloads(args.url, model_id, args.max_tokens, args.concurrency)
    else:
        for idx, engine in enumerate(e.strip() for e in args.engines.split(",") if e.strip()):
            port = args.port + idx
            if engine == "ollama":
                base = "http://127.0.0.1:11434"
                proc = None
                try:
                    wait_ready(base, timeout=3.0)
                except TimeoutError:
                    print(f"[skip] ollama daemon not reachable at {base}", flush=True)
                    continue
            else:
                dflash_path = str(Path(args.dflash_model).expanduser()) if args.dflash_model else None
                proc = launch_engine(
                    engine, model_path, port, args.ctx, args.slots,
                    dflash_model=dflash_path, kv_cache=args.kv_cache,
                )
                if proc is None:
                    print(f"[skip] {engine} binary not installed", flush=True)
                    continue
                base = f"http://127.0.0.1:{port}"
            try:
                wait_ready(base, timeout=180.0)
                print(f"[bench] running {engine} at {base} ...", flush=True)
                summary[engine] = run_workloads(base, model_id, args.max_tokens, args.concurrency)
            finally:
                stop_engine(proc)
                time.sleep(2.0)

    after = env_snapshot("after")
    print("\n| Engine | Single TTFT | Single Decode | Turn 1→2→3 TTFT | 4-way Conc. Agg | 4-way Med TTFT |")
    print("|---|---:|---:|---:|---:|---:|")
    for eng, m in summary.items():
        print(
            f"| {eng} | {m['single_ttft_ms']:.0f} ms | {m['single_decode_tok_s']:.1f} tok/s | "
            f"{m['turn1_ttft_ms']:.0f} → {m['turn2_ttft_ms']:.0f} → {m['turn3_ttft_ms']:.0f} ms | "
            f"{m['concurrent_agg_tok_s']:.1f} tok/s | {m['concurrent_med_ttft_ms']:.0f} ms |"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({"before": before, "after": after, "results": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
