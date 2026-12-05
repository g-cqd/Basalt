# Recipes

Copy-pasteable commands for common Basalt workflows. Every flag is documented in [CLI Options](cli-options.md).

## 1. Fastest Everyday Inference (Compiled Metal + Prefix Caching)

```bash
basalt --model model.gguf --serve \
  --port 8080 \
  --ctx 8192 \
  --slots 4 \
  --ssd-cache ~/.cache/basalt-kv
```

- `--slots 4` keeps 4 warm LRU GPU KV caches simultaneously so interleaved conversations or coding-agent sub-tasks skip re-prefilling shared prefixes.
- `--ssd-cache` persists content-addressed `BSKV` KV snapshots (and `RHT8` Hadamard+INT8 recurrent snapshots for Qwen 3.5 hybrid models) across server restarts.

## 2. The Killer Combo: Full Fused ANE Prefill → Compiled Metal Decode

Offload compute-heavy prompt prefill to the Apple Neural Engine (1–3 fused multi-layer procedures, zero per-layer CPU round-trips) and hand KV off directly in unified memory to compiled Metal decode:

```bash
basalt --model SmolLM2-135M-Instruct-Q8_0.gguf \
  --ane-hybrid --ane-chunk 256 \
  --prompt "Explain why unified memory changes LLM prefill vs decode tradeoffs."
```

Works in server mode too (`--ane-hybrid --serve`).

## 3. Pure ANE End-to-End (0% GPU Utilization)

Keep the GPU 100% free (for rendering, video encoding, training, or battery savings) while running both prefill and `S = 1` decode on the Neural Engine:

```bash
basalt --model Qwen3-0.6B-Q8_0.gguf --ane --ane-chunk 256 --prompt "Write a haiku about silicon."
```

## 4. Long-Context Memory Compression with KIVI-4 / KIVI-2

Cut KV-cache memory by **~3.2× (KIVI-4)** or **~5.3× (KIVI-2)** with compiled Metal kernels:

```bash
basalt --model Qwen3-0.6B-Q8_0.gguf --kv-cache kivi4 --ctx 16384 --serve
```

## 5. Multimodal Vision-Language (CLI & HTTP)

Pair any supported vision-language GGUF with its CLIP/SigLIP `mmproj` projector GGUF (verified live on `SmolVLM-256M-Instruct-Q8_0.gguf` + `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf`):

```bash
# CLI
basalt --model SmolVLM-256M-Instruct-Q8_0.gguf \
       --mmproj mmproj-SmolVLM-256M-Instruct-Q8_0.gguf \
       --image photo.png \
       --prompt "Describe the colors and objects in this image."

# HTTP server (accepts OpenAI image_url, Anthropic image blocks, and Ollama images)
basalt --model SmolVLM-256M-Instruct-Q8_0.gguf \
       --mmproj mmproj-SmolVLM-256M-Instruct-Q8_0.gguf \
       --serve --port 8080
```

## 6. Lossless Schema-Constrained JSON + Grammar-as-a-Drafter (GaaD)

Enforce an RFC 8259 JSON Schema (including optional properties, `anyOf`/`oneOf`, type arrays, and local `$defs`/`$ref`) while automatically accelerating deterministic structural tokens with canonical-BPE GaaD:

```bash
cat <<'EOF' > /tmp/tool-schema.json
{
  "type": "object",
  "properties": {
    "tool": { "enum": ["search", "read", "write"] },
    "query": { "type": "string", "minLength": 1, "maxLength": 64 },
    "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
  },
  "required": ["tool", "query", "limit"],
  "additionalProperties": false
}
EOF

basalt --model model.gguf --schema /tmp/tool-schema.json \
       --prompt "Search for Apple Metal threadgroup memory docs, limit 10."
```

## 7. Speculative Decoding Modes

- **Zero-bandwidth (default at `--temperature 0`):** Automatically combines `SuffixDrafter` (prompt/history n-gram matching) and `GrammarDrafter` (when `--schema` is set) with zero extra weight traffic. Disable with `--no-speculate`.
- **Cross-model draft GGUF:**
  ```bash
  basalt --model target-Q8_0.gguf --draft-model draft-Q4_0.gguf --serve
  ```
- **DFlash 2 block-parallel drafting:**
  ```bash
  basalt --model target.gguf --dflash-model dflash-draft.gguf --serve
  ```

## 8. Multi-Model Directory Serving with Profiles

Serve a whole directory of `.gguf` files and MLX directories with lazy loading and LRU eviction:

```bash
basalt --model-dir ~/Models --max-models 2 --slots 4 --serve --port 8080
```

Call any model by filename stem, or append a built-in profile (`:fast`, `:thinking`, `:concise`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "Qwen3-0.6B-Q8_0:thinking", "messages": [{"role": "user", "content": "Prove sqrt(2) is irrational."}]}'
```

## 9. Connect Basalt as an MCP Server

- **stdio mode** (for Claude Desktop / Codex / Cursor local MCP config):
  ```bash
  basalt --model model.gguf --mcp
  ```
- **Streamable HTTP mode** (exposed automatically alongside OpenAI/Anthropic/Ollama routes):
  ```bash
  basalt --model model.gguf --serve --port 8080
  # MCP endpoint: http://127.0.0.1:8080/mcp
  ```

## 10. Benchmark Against `llama.cpp`

```bash
# Build basalt-run (Release)
swift build --package-path Benchmarks -c release --product basalt-run

# Measure isolated prefill + 64-token greedy decode on Metal vs Killer Combo vs Pure ANE
Benchmarks/.build/release/basalt-run --model model.gguf --prompt-file Benchmarks/Comparison/prompt-long.txt --measure-prefill -n 64
Benchmarks/.build/release/basalt-run --model model.gguf --prompt-file Benchmarks/Comparison/prompt-long.txt --measure-prefill -n 64 --ane-hybrid
Benchmarks/.build/release/basalt-run --model model.gguf --prompt-file Benchmarks/Comparison/prompt-long.txt --measure-prefill -n 64 --ane
```
