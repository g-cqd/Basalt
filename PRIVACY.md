# Privacy Policy

`Basalt` is an open-source local inference engine, CLI/server, and Apple Silicon GPU/ANE compiler research workspace.

## Data Collection and Telemetry

- **No telemetry or analytics:** `Basalt` collects, stores, and transmits **zero** telemetry, usage analytics, crash reports, prompts, images, model outputs, or personal data.
- **Offline inference:** The core Swift library (`BasaltCore`, `BasaltFormats`, `BasaltMetal`, `BasaltANE`, `BasaltFoundationModels`, etc.) performs **no outbound network requests** at runtime. Models, `mmproj` vision projectors, images, tokenizers, and calibration profiles are loaded strictly from local files or caller-provided bytes.
- **Explicit network operations in `Serve/`:**
  - `basalt pull <hf-repo>[:file.gguf]` downloads the explicitly requested GGUF checkpoint from Hugging Face Hub (`huggingface.co`) into `~/.cache/basalt/models` (or `BASALT_MODEL_CACHE`).
  - `basalt --serve` listens locally (default `127.0.0.1:8080`) to serve your own HTTP/SSE and MCP clients; it initiates no outbound connections.

## Data Processed Locally

`Basalt` processes only the local checkpoints, prompts, images, schemas, and SSD prefix-cache directories (`--ssd-cache`) explicitly provided by the user or host application.

## Contact

For privacy or security inquiries, see [`SECURITY.md`](SECURITY.md).
