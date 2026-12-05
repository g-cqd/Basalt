# Getting Started

This guide takes you from a fresh checkout to running local text, multimodal vision, embeddings, and an OpenAI/Anthropic/Ollama/MCP server on Apple Silicon.

## Requirements

| Requirement | Version | Notes |
| --- | --- | --- |
| Hardware | Apple Silicon (M1 / M2 / M3 / M4+) | Metal GPU required for compiled GPU acceleration; ANE required for `--ane-hybrid` / `--ane` |
| OS | **macOS 27+** | Verified on macOS 27.2.1 (`26B131`) on Apple M3 and macOS 27.2 (`26B5112a`) on M2 Pro |
| Toolchain | **Swift 6.4+** | Checked via `.swift-version` / Swiftly |
| Optional (dev gate) | Rust (`cargo`), Python 3, `swiftlint`, `deadwood`, `dolly`, `arcleak` | Required for `Scripts/quality.sh` |

> Always build and run Basalt in **release mode (`-c release`)**. Debug builds disable Metal/Swift optimizations and are not representative of shipping behavior or throughput.

## 1. Build the `basalt` CLI & Server

The unified CLI and HTTP/MCP server live in the companion `Serve/` package so library consumers never pull HTTP or MCP dependencies:

```bash
git clone https://github.com/g-cqd/Basalt.git
cd Basalt
swift build --package-path Serve -c release
```

Install the binary onto your `PATH` (optional):

```bash
cp Serve/.build/release/basalt /usr/local/bin/basalt
```

Verify it runs:

```bash
basalt --help
```

## 2. Pull a Model

Pull any GGUF checkpoint directly from Hugging Face Hub into `~/.cache/basalt/models` (override with `BASALT_MODEL_CACHE`):

```bash
# Explicit quantization filter
basalt pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0

# Auto-select preferred GGUF (prefers Q4_K_M -> Q8_0 -> Q4_0 -> f16)
basalt pull Qwen/Qwen3-0.6B-GGUF
```

`basalt pull` prints the resolved local file path to `stdout` and progress/cache status to `stderr`, so it composes cleanly in scripts:

```bash
MODEL=$(basalt pull bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0)
```

## 3. Run Your First Prompt

```bash
# Default compiled Metal path (streams via FoundationModels.LanguageModelSession)
basalt --model "$MODEL" --prompt "Explain unified memory in two sentences."

# Inspect model metadata and discovered hardware backends as JSON
basalt --model "$MODEL" --info

# Compute an L2-normalised dense embedding vector
basalt --model "$MODEL" --embed "Apple Silicon GPU and Neural Engine"
```

### Try The Killer Combo (ANE Prefill → Metal Decode) or Pure ANE

```bash
# Killer Combo: full fused ANE prefill + compiled Metal decode
basalt --model "$MODEL" --ane-hybrid --prompt "Summarize how RoPE works."

# Pure ANE: 0% GPU utilization end-to-end
basalt --model "$MODEL" --ane --prompt "Summarize how RoPE works."
```

## 4. Start the Local Server

```bash
basalt --model "$MODEL" --serve --port 8080 --slots 4 --ssd-cache ~/.cache/basalt-kv
```

Query it with any OpenAI, Anthropic, Ollama, or MCP client:

```bash
# Health check
curl http://127.0.0.1:8080/health

# OpenAI Chat Completions
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "SmolLM2-135M-Instruct-Q8_0",
    "messages": [{"role": "user", "content": "Say hello in three words."}],
    "max_tokens": 32,
    "temperature": 0
  }'
```

## 5. Run the Test Suite & Quality Gate

```bash
# Download & SHA-256-verify the core test checkpoints into /tmp/basalt-models
Scripts/fixtures.sh

# Run the full canonical quality gate (format, lint, analyzers, Rust Native/, Serve & root release tests)
Scripts/quality.sh --check
```

Without `Scripts/fixtures.sh`, checkpoint-backed tests report themselves as **cancelled** with the missing file path (never silently skipped).

## Next Steps

- Goal-oriented workflows: [Recipes](recipes.md)
- Full flag reference: [CLI Options](cli-options.md)
- HTTP/SSE & MCP endpoints: [HTTP & MCP Server](server-and-api.md)
- Swift embedding & `FoundationModels`: [Swift SDK & FoundationModels](swift-sdk.md)
