# HTTP & MCP Server

`basalt --serve` exposes one concurrent `AemiHTTP` server (HTTP/1.1 + HTTP/2 + HTTP/3 transport via `TransportFactory`) with four API surfaces sharing the same GPU KV prefix-cache pool, cold-SSD cache, and multi-model registry.

## Middleware & Transport Guarantees

Every request passes through `BasaltHTTPRouter.makeResponder`'s middleware chain:

1. `RequestIDMiddleware` — attaches a unique request ID (reused in `chatcmpl-*` / `cmpl-*` response IDs).
2. `SecurityHeadersMiddleware` — standard defensive HTTP response headers.
3. `CORSMiddleware` — browser/local-client CORS support.
4. `BodyLimitMiddleware` — caps request payloads at **4 MiB** (`BasaltHTTPRouter.defaultMaxBodyBytes`) before decoding.

Errors are returned as RFC 9457 Problem Details JSON via `AemiHTTP`. Streaming endpoints emit SSE `: ping\n\n` keep-alive heartbeats while long prefills are in flight so clients and proxies never time out before the first token.

> **Access control:** The server binds to `127.0.0.1:8080` by default and has no built-in authentication. Keep it on loopback or terminate TLS and auth at a reverse proxy.

## Endpoint Map

Every generating endpoint reaches the engine through one mapping (`GenerationControls`), so a control means the same
thing on each and defaults are chosen in one place: the request's value, else the model profile's, else the session's
(a [thinking](#thinking-models) model raises them), else `max_tokens` 256 and greedy sampling. The OpenAI chat names
below are the reference; Anthropic and MCP accept the controls their own API has no field for under the same names.

Log-probabilities are the model's own (log-softmax of its logits, before any bias, penalty, temperature or schema mask),
for each answer token (the stop token excluded) with the requested number of likeliest alternatives, each with its
`bytes`. A request that asks for them decodes one step a submission, without speculation; streamed, they arrive in
chunks of their own with empty content.

| Control | `/v1/chat/completions` | `/v1/completions` | `/v1/messages` | `/api/generate`, `/api/chat` | MCP `basalt_generate` |
| --- | --- | --- | --- | --- | --- |
| length, temperature, `top_p`, `top_k` | `max_tokens` / `max_completion_tokens` | `max_tokens` | `max_tokens` | `options.num_predict` (≤ 0: default) | `max_tokens` |
| `min_p`, `seed`, `stop` | ✓ | ✓ | ✓ (`stop_sequences`) | `options` | ✓ |
| `presence_penalty`, `frequency_penalty`, `repetition_penalty` | ✓ | ✓ | ✓ | `options` (`repeat_penalty`) | ✓ |
| `typical_p` | ✓ | ✓ | ✓ | `options` | — |
| `top_n_sigma`, DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`), `logit_bias` | ✓ | ✓ | ✓ | — | — |
| JSON Schema output | `response_format` | `response_format` | `output_format` (`json_schema`) | `format` (`"json"` or a schema) | `json_schema` (text) |
| tools | `tools`, `tool_choice`, `tool_calls` | — | `tools`, `tool_choice`, `tool_use` / `tool_result` blocks | `tools`, `message.tool_calls` (`/api/chat`) | — |
| thinking | [OpenAI parameters](#thinking-models) | same, explicit only | `thinking` | `think` | `thinking` (`auto`/`on`/`off`) |
| log-probabilities | `logprobs`, `top_logprobs` (≤ 20) → `choice.logprobs.content` | `logprobs` (≤ 20) → `tokens`, `token_logprobs`, `top_logprobs`, `text_offset` | `logprobs`, `top_logprobs` (≤ 20) → `logprobs` | `logprobs`, `top_logprobs` (≤ 20) → `logprobs` | — |
| multiple choices | `n` (1–16; distinct seeds `seed + index`) | `n` (1–16) | — | — | — |

### OpenAI-Compatible (`/v1/*`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `GET /v1/models` | — | Lists loaded and discovered models with architecture, layer count, embedding width, vocab size, and active backends. |
| `POST /v1/chat/completions` | SSE (`stream: true`) | Supports `messages`, multimodal `content` parts (`type: "image_url"`), `response_format` JSON Schema (`json_schema`), `tools`, `logit_bias`, `stop`, `seed`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, the [thinking](#thinking-models) parameters, and reports `usage.cached_prefix_tokens`. |
| `POST /v1/completions` | SSE (`stream: true`) | Legacy raw-prompt text completions with full sampling controls, optional FIM `suffix` (models with FIM tokens), and `cached_prefix_tokens`. The prompt and the text stay raw unless the request sets [thinking](#thinking-models) explicitly. |
| `POST /v1/responses` | SSE (`stream: true`) | OpenAI Responses API (`input` string or items array with `message` / `function_call` / `function_call_output`, `instructions`, `max_output_tokens`, `tools`, `tool_choice`, `text.format`, `reasoning.effort`). |
| `POST /v1/score` | JSON | Basalt extension: how likely the model finds `continuation` as the reply to `messages` (rendered with the chat template and its generation prompt; `enable_thinking` or `chat_template_kwargs.enable_thinking` choose it) or after a raw `prompt`. Nothing is generated. Returns every continuation token with its natural-log probability (`token_logprobs`), whether it was the model's top choice (`greedy`), and their sum and mean. The continuation is read in compiled prefill batches (teacher forcing), deterministic across runs. |
| `POST /v1/embeddings` | — | Single string or array of strings → L2-normalised float vectors. |

### Anthropic-Compatible (`/v1/messages`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `POST /v1/messages/count_tokens` | JSON | Counts input tokens for Anthropic `system`, `messages`, `tools`, `tool_choice`, and `thinking` without requiring `max_tokens` (`{"input_tokens": N}`). |
| `POST /v1/messages` | SSE (`stream: true`) | Accepts `system`, `messages` (including base64 `type: "image"` content blocks, and `tool_use` / `tool_result` blocks sent back, which reach the model's template as its tool calls and tool turns), `max_tokens`, `temperature`, `top_p`, `top_k`, `stop_sequences`, `tools`, `output_format`, `thinking`, and the controls in the table above; returns `tool_use` blocks; emits Anthropic SSE events (`message_start`, `content_block_start`, `content_block_delta`, `message_delta`, `message_stop`), with a `thinking` block before the `text` block when the model reasons. |

### Ollama-Compatible (`/api/*`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `GET /api/tags` | — | Lists available models with file size and format details. |
| `GET /api/ps` | — | Lists currently loaded models and their memory footprints. |
| `GET /api/version` | — | Returns the Ollama-compatible server version object. |
| `POST /api/show` | — | Returns model metadata and architecture info. |
| `POST /api/generate` | NDJSON | Single-prompt completion, rendered through the model's chat template unless `raw: true` (as Ollama does); accepts `images` (base64/paths), `think`, `format`, and Ollama `options` (`num_predict`, `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`). |
| `POST /api/chat` | NDJSON | Multi-turn chat; accepts per-message `images`, `think`, `format`, `tools` and Ollama `options`; reasoning is returned in `message.thinking`, calls in `message.tool_calls` (`arguments` an object). |
| `POST /api/embed` | — | Single or batch dense embeddings. |

### Utility & Model Context Protocol (MCP)

| Method & Path | Notes |
| --- | --- |
| `GET /health` | Returns `{"status":"ok","model":...,"backend":...}` (always exempt from `--api-key`). |
| `GET /metrics` | Prometheus text exposition metrics (requests, prompt/cached/completion tokens, generation seconds, slots, macOS memory status). |
| `GET /slots` | JSON array of KV slot occupancy, cached token counts, capacity, and hybrid checkpoint flags. |
| `POST /infill` | llama.cpp-compatible code FIM infill (`input_prefix`, `input_suffix`, optional `spm_infill`, streaming SSE or JSON). |
| `POST /tokenize` | Encodes `{"text": "..."}` to token IDs. |
| `POST /detokenize` | Decodes `{"tokens": [...]}` to UTF-8 text. |
| `POST /mcp` | Streamable HTTP MCP endpoint (`AemiMCPHTTP`, with Origin validation). |

## MCP Tools (`--mcp` stdio & `POST /mcp`)

| Tool | Required arguments | Optional arguments | Returns |
| --- | --- | --- | --- |
| `basalt_model_info` | — | — | JSON metadata (`model`, `architecture`, `layers`, `embedding_dimension`, `vocabulary_size`, `backends`). |
| `basalt_generate` | `prompt` | `system`, `max_tokens` (default 256), `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `json_schema`, `thinking` | Generated text completion. |
| `basalt_embed` | `input` | — | JSON array of L2-normalised floats. |

## Multi-Model Registry & Built-in Profiles

When started with `--model-dir <dir>`, `BasaltModelRegistry` discovers every `.gguf` file and MLX directory, loads models lazily on first request, pins the primary `--model` (if given), and evicts least-recently-used unpinned models once `--max-models` is reached (or after idle TTL expiry).

Append a built-in profile suffix to any model ID in `"model": "<id>:<profile>"`:

| Profile | Default temperature | Default max tokens | System prefix | Thinking |
| --- | ---: | ---: | --- | --- |
| `:fast` | `0.0` | `512` | *(none)* | off |
| `:thinking` | `0.6` | `4096` | `"Think step by step carefully before answering."` | on |
| `:concise` | `0.0` | `256` | `"Be concise and direct."` | off |

A profile's thinking setting applies to reasoning models only, and only when the request does not set one itself.

## Prompts: The Model's Own Chat Template

Chat requests are rendered through the checkpoint's own Jinja chat template (`tokenizer.chat_template`), as `transformers`' `apply_chat_template` renders it, and encoded with every added token (GGUF token types *control* and *user-defined*: `<|im_start|>`, `<think>`, `<tool_call>`, …) mapped whole. So the model sees exactly the prompt it was trained on: its own tool section and tool-call syntax, past tool calls and responses in that syntax, past reasoning where the template puts it, and `enable_thinking` as the template's variable. At load the template must render a probe conversation; a checkpoint with no template, or one the Jinja engine refuses, is framed by Basalt's hand-written per-family formats instead, with Basalt's JSON tool instructions.

Tool calls are read back in either syntax: JSON inside `<tool_call>` (Hermes-style, and Basalt's own instructions) or the Qwen3-Coder form `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` that Qwen3.5, Qwen3-Coder and Ornith write. Values of the latter are raw text (code included) and are typed by the tool's JSON Schema: `integer`, `number`, `boolean`, `object` and `array` parameters become JSON values when they parse as one. Send a call back as `tool_calls` and its result as a `tool` message: the template renders both.

## Thinking Models

A model reasons when its chat template uses `<think>…</think>` — Qwen3, Qwen3.5, Ornith, the DeepSeek-R1 distills. Basalt learns the convention by rendering the template at load, with thinking on and off: whether the generation prompt opens the block (Qwen3.5, Ornith, R1: the model's output never contains `<think>`) and whether `enable_thinking` switches it off (Qwen3, Qwen3.5, Ornith). With thinking on the prompt ends as the template ends it; with thinking off it ends after the empty block `<think>\n\n</think>\n\n` the model was trained to read as "answer directly". Past assistant turns are rendered as the template renders them, with any reasoning the client sends back.

The reasoning is returned apart from the answer on every protocol; the answer never contains the tags.

| Protocol | Request | Response |
| --- | --- | --- |
| OpenAI | `reasoning_effort` (`none` off; `minimal` 256, `low` 1024, `medium` 4096 reasoning tokens; `high` unbounded), `thinking_budget`, `enable_thinking` or `chat_template_kwargs.enable_thinking`. An explicit switch overrides the effort's, an explicit budget the effort's budget. | `message.reasoning_content` (stream: `delta.reasoning_content`, before the `content` deltas); `usage.completion_tokens_details.reasoning_tokens`. Assistant history may carry `reasoning_content`. |
| Anthropic | `thinking: {"type": "enabled", "budget_tokens": N}` or `{"type": "disabled"}` | A `thinking` content block (empty `signature`) before the `text` block; streamed as `thinking_delta` at index 0, then the text block at index 1. History `thinking` blocks are read back. |
| Ollama | `think: true` / `false` | `message.thinking` (`/api/chat`) or `thinking` (`/api/generate`). History `thinking` is read back. |

- **Budget.** When the model has written the budgeted number of reasoning tokens, Basalt closes the block for it (`\n</think>\n\n`) and the model must answer. The budget counts within `max_tokens`, which still bounds the whole completion. Budgeted requests run the host-driven decode loop, since the close acts between tokens.
- **Schemas.** With `response_format` or a JSON Schema, the reasoning is unconstrained and the grammar applies from the first answer token.
- **Defaults.** When the request does not say, a reasoning model thinks, `max_tokens` defaults to 8192 and `temperature` to 0.6: greedy decoding loops while thinking, and a few hundred tokens end mid-thought. Every completion is cut to the room the context window leaves after the prompt, ending with `length`.
- **Stop strings** match the answer only, never the reasoning.
- **Raw prompts** (`/v1/completions`, `/api/generate` with `raw: true`) are left as written and their output returned raw, unless the request sets thinking explicitly (`enable_thinking`, `reasoning_effort`, `thinking_budget`, or `think`). Then Basalt appends what the template appends after the assistant header for that mode — on the understanding that a raw prompt ends at that header — and returns the reasoning apart (`reasoning_content` on `/v1/completions`, `thinking` on Ollama).

## Examples

### Multimodal Vision (OpenAI format)

```bash
B64=$(base64 -i photo.png | tr -d '\n')
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"SmolVLM-256M-Instruct-Q8_0\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,$B64\"}},
        {\"type\": \"text\", \"text\": \"What color is this image?\"}
      ]
    }],
    \"max_tokens\": 64,
    \"temperature\": 0
  }"
```

### Schema-Constrained JSON via `response_format`

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen3-0.6B-Q8_0",
    "messages": [{"role": "user", "content": "Extract name=Ada, year=1843 as JSON."}],
    "temperature": 0,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "person",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "year": {"type": "integer"}
          },
          "required": ["name", "year"],
          "additionalProperties": false
        }
      }
    }
  }'
```
