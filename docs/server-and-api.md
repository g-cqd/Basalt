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

### OpenAI-Compatible (`/v1/*`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `GET /v1/models` | — | Lists loaded and discovered models with architecture, layer count, embedding width, vocab size, and active backends. |
| `POST /v1/chat/completions` | SSE (`stream: true`) | Supports `messages`, multimodal `content` parts (`type: "image_url"`), `response_format` JSON Schema (`json_schema`), `tools`, `logit_bias`, `stop`, `seed`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, and reports `usage.cached_prefix_tokens`. |
| `POST /v1/completions` | SSE (`stream: true`) | Legacy raw-prompt text completions with full sampling controls and `cached_prefix_tokens`. |
| `POST /v1/embeddings` | — | Single string or array of strings → L2-normalised float vectors. |

### Anthropic-Compatible (`/v1/messages`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `POST /v1/messages` | SSE (`stream: true`) | Accepts `system`, `messages` (including base64 `type: "image"` content blocks), `max_tokens`, `temperature`, `top_p`, `top_k`, `stop_sequences`; emits Anthropic SSE events (`message_start`, `content_block_start`, `content_block_delta`, `message_delta`, `message_stop`). |

### Ollama-Compatible (`/api/*`)

| Method & Path | Streaming | Notes |
| --- | :---: | --- |
| `GET /api/tags` | — | Lists available models with file size and format details. |
| `POST /api/show` | — | Returns model metadata and architecture info. |
| `POST /api/generate` | NDJSON | Single-prompt completion; accepts `images` (base64/paths) and Ollama `options` (`num_predict`, `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`). |
| `POST /api/chat` | NDJSON | Multi-turn chat; accepts per-message `images` and Ollama `options`. |
| `POST /api/embed` | — | Single or batch dense embeddings. |

### Utility & Model Context Protocol (MCP)

| Method & Path | Notes |
| --- | --- |
| `GET /health` | Returns `{"status":"ok","model":...,"backend":...}`. |
| `POST /tokenize` | Encodes `{"text": "..."}` to token IDs. |
| `POST /detokenize` | Decodes `{"tokens": [...]}` to UTF-8 text. |
| `POST /mcp` | Streamable HTTP MCP endpoint (`AemiMCPHTTP`, with Origin validation). |

## MCP Tools (`--mcp` stdio & `POST /mcp`)

| Tool | Required arguments | Optional arguments | Returns |
| --- | --- | --- | --- |
| `basalt_model_info` | — | — | JSON metadata (`model`, `architecture`, `layers`, `embedding_dimension`, `vocabulary_size`, `backends`). |
| `basalt_generate` | `prompt` | `system`, `max_tokens` (1–2048, default 64), `temperature` | Generated text completion. |
| `basalt_embed` | `input` | — | JSON array of L2-normalised floats. |

## Multi-Model Registry & Built-in Profiles

When started with `--model-dir <dir>`, `BasaltModelRegistry` discovers every `.gguf` file and MLX directory, loads models lazily on first request, pins the primary `--model` (if given), and evicts least-recently-used unpinned models once `--max-models` is reached (or after idle TTL expiry).

Append a built-in profile suffix to any model ID in `"model": "<id>:<profile>"`:

| Profile | Default temperature | Default max tokens | System prefix |
| --- | ---: | ---: | --- |
| `:fast` | `0.0` | `512` | *(none)* |
| `:thinking` | `0.6` | `4096` | `"Think step by step carefully before answering."` |
| `:concise` | `0.0` | `256` | `"Be concise and direct."` |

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
