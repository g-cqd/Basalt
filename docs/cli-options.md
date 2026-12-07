# CLI Options

Reference for every subcommand, flag, default, and environment variable in `basalt` (`Serve/`) and `basalt-run` (`Benchmarks/`).

## `basalt` — Unified CLI, HTTP/SSE Server & MCP Server

### Subcommands & Primary Modes

| Invocation | Mode | Description |
| --- | --- | --- |
| `basalt pull <hf-repo>[:file.gguf]` | Download | Pulls a GGUF from Hugging Face Hub into `BASALT_MODEL_CACHE` (default `~/.cache/basalt/models`) and prints the local path to `stdout`. Supports `hf://owner/repo[:filter]`. |
| `basalt --model <path> --prompt <text>` | Generate | Streams tokens to `stdout`. Uses `FoundationModels.LanguageModelSession` for plain Metal runs and `BasaltEngineSession` when advanced flags (`--schema`, `--mmproj`, `--ane*`, `--kv-cache`, etc.) are active. |
| `basalt --model <path> --embed <text>` | Embed | Prints an L2-normalised dense embedding vector as a JSON array. |
| `basalt --model <path> --info` | Inspect | Prints model architecture, dimensions, KV precision, accelerator mode, and active backends as JSON. |
| `basalt --model <path> --serve` | HTTP/MCP Server | Starts the concurrent `AemiHTTP` server exposing OpenAI, Anthropic, Ollama, utility, and `/mcp` endpoints. (Default mode when `--model` or `--model-dir` is passed without `--prompt`, `--embed`, `--info`, or `--mcp`.) |
| `basalt --model <path> --mcp` | stdio MCP Server | Runs the `AemiMCP` JSON-RPC server over `stdin`/`stdout`. |

### Model, Registry & Multimodal Options

| Flag | Value | Default | Description |
| --- | --- | --- | --- |
| `-m`, `--model` | `<path>` | — | Path to a local GGUF file or MLX checkpoint directory (may also be passed as the first positional argument). |
| `--model-dir` | `<dir>` | `nil` | Directory of `.gguf` / MLX checkpoints for lazy multi-model LRU serving via `BasaltModelRegistry`. |
| `--max-models` | `<int>` | `2` | Maximum simultaneously resident models in `--model-dir` (minimum `1`). |
| `--mmproj` | `<path.gguf>` | `nil` | CLIP/SigLIP multimodal vision projector GGUF. |
| `--image` | `<path\|uri>` | `[]` | Image path, `file://` URL, `data:image/...;base64,...` URI, or raw base64 attached to `--prompt`. Repeatable; requires `--mmproj`. |

### Accelerator Options

| Flag | Value | Default | Description |
| --- | --- | --- | --- |
| *(default)* | — | Metal | Compiled Metal prefill and decode with `ReferenceBackend` fallback. |
| `--ane-hybrid` | flag | `false` | **The Killer Combo:** Full fused multi-layer ANE prefill (`ANEFullTransformer`) with direct unified-memory FP16 KV handoff into compiled Metal decode. |
| `--ane` | flag | `false` | **Pure ANE:** Full fused multi-layer ANE prefill and `S = 1` ANE decode (**0% GPU**). |
| `--ane-prefill` | flag | `false` | Per-layer whole-FFN ANE prefill offload with automatic greedy prompt chunking. |
| `--ane-split` | `<0.1..0.9>` | `nil` | Splash-style channel-split GPU + ANE FFN prefill (e.g. `0.625` sends 62.5% of intermediate FFN channels to ANE concurrently with Metal). Clamped to `[0.1, 0.9]`. |
| `--ane-chunk` | `<int>` | `256` | Fixed ANE prefill chunk width in tokens (minimum `8`). |

Precedence when multiple accelerator flags are given: `--ane-hybrid` > `--ane` > `--ane-split` > `--ane-prefill` > compiled Metal.

### KV Cache, Prefix Cache & Speculation Options

| Flag | Value | Default | Description |
| --- | --- | --- | --- |
| `--kv-cache` | `f16\|f32\|kivi4\|kivi2` | `f16` | KV-cache storage precision / quantization mode. |
| `--ctx` | `<int>` | `4096` | KV-cache context capacity in tokens. |
| `--slots` | `<int>` | `4` | Number of concurrent LRU GPU/host KV prefix-cache slots (minimum `1`). |
| `--ssd-cache` | `<dir>` | `nil` | Directory for content-addressed cold-SSD `BSKV` KV & `RHT8` hybrid boundary snapshots. |
| `--draft-model` | `<path>` | `nil` | Smaller draft GGUF for cross-model speculative decoding. |
| `--dflash-model` | `<path>` | `nil` | DFlash 2 block-parallel speculative draft model. |
| `--no-speculate` | flag | `false` | Disables speculative decoding (zero-bandwidth Suffix/GaaD and draft models). |

### Sampling, Prompting & Structured Output Options

| Flag | Value | Default | Description |
| --- | --- | --- | --- |
| `-s`, `--system` | `<text>` | `nil` | System prompt / instructions. |
| `--prompt` | `<text>` | `nil` | Single-shot user prompt. |
| `--schema` | `<file.json>` | `nil` | Path to a JSON Schema file enforcing grammar-constrained decoding (+ canonical-BPE GaaD). |
| `-n`, `--max-tokens` | `<int>` | `256`; `8192` when thinking | Maximum tokens to generate, reasoning included. |
| `-t`, `--temperature` | `<float>` | `0.0`; `0.6` when thinking | Sampling temperature (`0` = deterministic greedy). |
| `--think` / `--no-think` | flag | template default (on) | Makes a reasoning model think, or answer directly. Ignored by models that do not reason. |
| `--thinking-budget` | `<int>` | `nil` | Most reasoning tokens before the block is closed and the model must answer. |
| `--hide-thinking` | flag | `false` | Prints only the answer. Otherwise the reasoning streams to stderr (dimmed on a terminal) and the answer to stdout. |
| `--mlock` | flag | `false` | Reads the whole model file into memory at load and locks it there (`mlock`), so a busy machine cannot evict a weight. Costs no memory beyond what the GPU already wires for the weights it reads, but counts against `vm.user_wire_limit` (13.06 GB on a 16 GB M3): loading fails with the wired total and the limit if it does not fit. Applies to `--serve`, `--model-dir` models loaded on demand, and one-shot prompts. |
| `--top-p` | `<float>` | `nil` | Nucleus sampling probability cutoff. |
| `--top-k` | `<int>` | `nil` | Top-k token cutoff. |
| `--min-p` | `<float>` | `nil` | Min-p relative probability cutoff. |
| `--repeat-penalty` | `<float>` | `1.0` | Multiplicative repetition penalty. |
| `--seed` | `<uint64>` | `0` | PRNG seed for reproducible sampling. |
| `--stop` | `<string>` | `[]` | Stop sequence (repeatable). |

### Server & Network Options

| Flag | Value | Default | Description |
| --- | --- | --- | --- |
| `--serve` | flag | `false` | Start the HTTP/SSE + Streamable HTTP `/mcp` server. |
| `--host` | `<addr>` | `127.0.0.1` | Bind address (loopback by default; place behind a reverse proxy for remote access). |
| `-p`, `--port` | `<uint16>` | `8080` | Listening port. |
| `--mcp` | flag | `false` | Run MCP over `stdin`/`stdout` instead of HTTP. |
| `-h`, `--help` | flag | `false` | Print usage and exit `0`. |

### Environment Variables

| Variable | Default | Used by | Purpose |
| --- | --- | --- | --- |
| `BASALT_MODEL_CACHE` | `~/.cache/basalt/models` | `basalt pull` | Local directory for downloaded Hugging Face GGUFs. |
| `BASALT_MODELS` | `/tmp/basalt-models` | `Scripts/fixtures.sh`, test suites | Directory containing pinned test/benchmark checkpoints. |
| `BASALT_MEASURE` | unset | `swift test` | Set to `1` to run opt-in `.measurementOnly` profiling suites. |
| `BASALT_DEV` | unset | `Package.swift` | Resolves lint-only development dependencies. |

---

## `basalt-run` — Deterministic Benchmark Driver

Built from `Benchmarks/` (`swift build --package-path Benchmarks -c release --product basalt-run`). Sampling is permanently greedy so outputs can be verified token-for-token against `llama.cpp`.

| Flag | Default | Description |
| --- | --- | --- |
| `-m`, `--model <file>` | *(required)* | GGUF or MLX checkpoint path. |
| `-f`, `--prompt-file <file>` / `-p`, `--prompt <text>` | *(one required)* | Prompt source. |
| `-n`, `--tokens <int>` | `64` | Number of tokens to generate. |
| `-c`, `--ctx <int>` | `prompt + tokens` | KV-cache capacity. |
| `--prefill-chunk <int>` | whole prompt | Tokens per prefill forward pass. |
| `--measure-prefill` | `false` | Time an isolated prefill on a fresh cache before generating. |
| `--decode-batch <int>` | `8` | Chained GPU decode steps per Metal submission (`1` = unchained). |
| `--profile-host <int>` | `0` | Itemize per-step host overhead over `N` additional steps. |
| `--bos` / `--no-bos` | model default | Override BOS insertion. |
| `--ignore-eos` | `false` | Continue generating past EOS so token count is fixed. |
| `--backends <list>` | `metal,reference` | Comma-separated subset of `metal,reference,sme,bnns,amx`. |
| `--ane-hybrid` / `--ane` / `--ane-prefill` / `--ane-split <F>` / `--ane-chunk <N>` | Metal / `256` | ANE execution modes matching `basalt`. |
| `--cache-budget <bytes>` | `2 GiB` | KV-cache byte ceiling. |
| `--json <file>` | `nil` | Write machine-readable timing and token record. |
| `--label <text>` | `""` | Free-form tag copied into the JSON record. |
