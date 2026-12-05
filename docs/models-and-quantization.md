# Models, Quantization & Vision

Basalt loads **GGUF (v2/v3)** and **MLX Safetensors** checkpoints locally, validates every offset, block alignment, and architectural term up front, and **refuses by name** any feature it does not execute faithfully.

## Supported Model Architectures

| Architecture family | GGUF / MLX keys | Attention & RoPE | FFN / Routing | Host | Compiled Metal | Full ANE |
| --- | --- | --- | --- | :---: | :---: | :---: |
| **Llama 2 / 3 / 3.2 / TinyLlama / SmolLM2 / Mistral** | `llama`, `mistral` | GQA, interleaved/halved RoPE, linear / YaRN / Llama-3 RoPE scaling | SwiGLU | Yes | Yes | Yes |
| **Qwen 2.5 / Qwen 3 (dense)** | `qwen2`, `qwen3` | GQA, Q/K/V biases, per-head QK-norm, halved RoPE | SwiGLU | Yes | Yes | Yes |
| **Qwen 3.5 Dense Hybrid** (0.8B, 2B, 4B, 9B) | `qwen35`, `qwen3_5_text` | 3:1 Gated DeltaNet (causal Conv1d + L2 QK norm + delta rule) + full attention, partial RoPE | SwiGLU | Yes | Yes | — |
| **Qwen 3.5 / 3.8 MoE** (e.g. 35B-A3B, 2.4T-A95B) | `qwen35moe`, `qwen3_5_moe_text` | Hybrid GDN + full attention | Top-K routed stacked 3D experts + sigmoid-gated shared expert | Yes | Yes | — |
| **Gemma 2 / Gemma 3 (uniform)** | `gemma2`, `gemma3` | Attention logit softcap, pre/post norms, `sqrt(d)` embedding scaling | GeGLU (tanh) | Yes | Yes | — |
| **Gemma 4** (E2B, E4B, 12B, 31B, 26B-A4B) | `gemma4`, `gemma4_unified_text` | Per-layer SWA / global heterogeneous head dims, proportional partial RoPE, tied K=V, KV-shared prefill pruning, per-layer embeddings (PLE) | GeGLU + routed MoE (`per_expert_scale`, parallel dense FFN) | Yes | Yes | — |
| **Embedding Models** | Dense & bidirectional encoders | Causal last-token or bidirectional attention; mean / CLS / weighted-mean / last-token pooling, Matryoshka truncation, L2 norm | SwiGLU / GeGLU | Yes | Yes | — |
| **CLIP / SigLIP Vision Projectors** | GGUF `clip` (`mmproj`) | ViT / SigLIP patches + learned/2D position embeddings | MLP, linear, spatial-merge, and Idefics3 pixel-shuffle projectors | Yes | Yes | — |

> **Fail-closed contract:** Loading a checkpoint never implies silent approximation. Any unsupported architecture branch (such as `qwen4_exp_text` Flash-Next's `hc_*`/indexer/n-gram terms), unknown activation, or missing tensor throws a named `EngineError`. See [Roadmap 0027](roadmap/0027-qwen-and-gemma-architecture-coverage.md) for the exact per-slice acceptance ledger.

## Supported Quantization Schemes

Every scheme in `QuantisationScheme` declares its exact block element count, byte width, and auxiliary bytes, and is verified against GGUF / MLX byte boundaries at load time:

| Format | Schemes | Block size | Bits/weight | Host Oracle | Metal GEMV (Decode) | Metal GEMM (Prefill) | ANE |
| --- | --- | ---: | ---: | :---: | :---: | :---: | :---: |
| **Dense** | `f32`, `f16`, `bf16` | 1 | 32 / 16 / 16 | Yes | Yes (`f32`, `f16`) | Yes (`f32`, `f16`) | FP16 native |
| **GGUF Legacy** | `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0` | 32 | 4.5 – 8.5 | Yes | Yes | Packed MMA (`Q4_0`, `Q8_0`) / Dequant | Per-channel INT8 |
| **GGUF K-Quants** | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K` | 256 | 2.6 – 6.6 | Yes | Yes | Packed MMA (`Q4_K`, `Q5_K`, `Q6_K`) | Per-channel INT8 |
| **GGUF I-Quants** | `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` | 32 / 256 | 2.6 – 4.5 | Yes | Native (`IQ4_NL`, `IQ4_XS`) | Dequant | Per-channel INT8 |
| **MLX Affine** | `mlxAffine(bits: 4\|8, groupSize: 32\|64)` | 32 / 64 | 4.5 – 9.0 | Yes | Yes | Dequant | Per-channel INT8 |
| **KV Cache** | `f16`, `f32`, `q8_0` (host), `kivi4`, `kivi2` | 1 / 32 | 16 / 32 / 8.5 / 5.0 / 3.0 | Yes | Native GPU (`f16`, `f32`, `kivi4`, `kivi2`) | Native GPU | FP16 |

## Multimodal Vision-Language Pipeline

Basalt implements end-to-end local vision-language inference with zero third-party image libraries:

1. **Image Decoding (`ImageLoader` in `BasaltServer`):** Decodes PNG, JPEG, WebP, and HEIC from local paths, `file://` URLs, `data:image/...;base64,...` URIs, or raw base64 using Apple's native `ImageIO` + `CoreGraphics`, resizing and normalizing channels according to `VisionConfiguration` (`imageMean`, `imageStd`).
2. **Vision Encoding (`VisionEncoder` in `BasaltCore`):** Parses `clip` GGUF `mmproj` checkpoints (`VisionConfiguration`), runs patch embedding + ViT/SigLIP transformer blocks + projector (MLP, linear, spatial-merge, or Idefics3 column-major `(oy, ox, dx, dy, d)` pixel-shuffle with `mm.model.fc`).
3. **Token-Embedding Splicing (`LanguageModel+Multimodal`):** Interleaves text token segments and dense vision embeddings via `prefillMultimodalSegments`, framing Idefics3/SmolVLM prompts with `<fake_token_around_image><global-img>` and stopping cleanly on `<end_of_utterance>`.

Verified end-to-end on published `SmolVLM-256M-Instruct-Q8_0.gguf` + `mmproj-SmolVLM-256M-Instruct-Q8_0.gguf` (permanent hardware test in `BasaltServerAcceleratorTests`).
