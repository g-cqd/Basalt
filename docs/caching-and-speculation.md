# Caching, Speculation & Structured JSON

Basalt pairs high-utilization Metal/ANE compute with memory-hierarchy and algorithmic optimizations tailored to Apple Silicon's unified memory bandwidth.

## 1. Multi-Tier Prefix & KV Caching

### Tier 1 — Multi-Slot LRU GPU KV Cache Pool (`--slots N`)

`BasaltEngineSession` maintains `N` independent GPU-resident `MetalKeyValueCache` slots (default `4`), each tracking its cached token sequence:
- On every incoming request, Basalt finds the slot with the **longest matching token prefix**.
- If the prefix matches `P` tokens, the slot truncates to `P` and prefills **only the new suffix**, reporting `usage.cached_prefix_tokens` in API responses. At least the prompt's last token is always prefilled again: the next token's logits come from it.
- **Hybrid models (Qwen 3.5, Ornith):** a recurrent state cannot be truncated, so an idle slot offers two reusable positions, taking whichever matches longest:
  1. **The live end-of-turn state** (prompt plus generated answer): when the next turn extends the previous answer verbatim (e.g., Ornith with thinking off, or a raw-prompt continuation), resuming directly skips prefilling the previous answer too, with no checkpoint copy.
  2. **The prefix checkpoint** saved at the prompt boundary (at most `prompt.count - 1` so regenerating the exact same prompt also hits): when the next request diverges before the answer (stripped `<think>` reasoning, a branched edit, or regenerating the same prompt), restoring it recovers the shared prompt prefix.
- A reused prefix resumes the same token stream a fresh prompt runs (`LanguageModel.stream(..., resumingAt:)`), so it decodes through the compiled chained path too.
- Multiple concurrent chats or coding-agent sub-tasks stay hot in parallel without thrashing each other.

### Tier 2 — Cold-SSD Prefix & Hybrid Boundary Snapshots (`--ssd-cache <dir>`)

`SSDPrefixCacheStore` persists content-addressed binary snapshots (`BSKV` v1 format) to disk with LRU byte-budget eviction:
- **Dense Attention Models:** Serializes `MetalKeyValueCache` K/V planes so identical system prompts, large repository contexts, or tool schemas restore straight to GPU without re-running prefill after server restarts or slot eviction.
- **Hybrid Gated DeltaNet Models (Qwen 3.5):** `RHTStateCodec` (`RHT8`) applies a Randomized Hadamard Transform + INT8 quantization to heavy-tailed `128×128` GDN recurrent state matrices (~3.9× compression with near-zero outlier distortion), saving and restoring exact hybrid attention + recurrent boundaries (verified live on `Qwen3.5-4B-Q4_K_M`).

### Tier 3 — Quantized GPU KV Cache (`--kv-cache kivi4|kivi2`)

Implements KIVI asymmetric KV quantization (per-channel key groups with residual tail + per-token value groups) in `AttentionKIVI.metal`:
- `kivi4`: 20 bytes / 32 elements (~3.2× smaller than FP16).
- `kivi2`: 12 bytes / 32 elements (~5.3× smaller than FP16).

## 2. Speculative Decoding

On single-request Apple Silicon decode, memory bandwidth is the primary bottleneck. Basalt implements four speculative mechanisms, all verified for **exact greedy token parity** (bit-for-bit identical output to plain decode):

| Mechanism | Flag / API | Extra weight traffic | Best workload |
| --- | --- | :---: | --- |
| **SuffixDecoding (`SuffixDrafter`)** | On by default at `temperature == 0` | **Zero** | Code editing, agent loops, RAG, citations, repetitive prompts |
| **Grammar-as-a-Drafter (`GrammarDrafter`)** | Automatic with `--schema` / `response_format` | **Zero** | JSON / tool calling — canonical-BPE extraction of forced structural keys, colons, quotes, and enum prefixes |
| **Cross-Model Speculation (`SpeculativeDecoder`)** | `--draft-model <path.gguf>` | Draft model weights | Large targets paired with a small draft from the same tokenizer family |
| **DFlash 2 Block-Parallel (`DFlashSpeculativeDecoder`)** | `--dflash-model <path.gguf>` | Lightweight block head | Multi-token block drafting verified in one `SkinnyGEMV.metal` pass |

Additionally, Qwen 3.5 hybrid checkpoints with an embedded MTP draft head support zero-replay checkpoint verification (`HybridSpeculativeDecoding`, ADR-0006), and `BatchedDecodeScheduler` supports interleaved multi-sequence stepping plus single-sweep `SkinnyGEMV` (`BM=8`) shared-prefix batching.

## 3. Constrained Structured JSON (`BasaltStructured`)

Per [ADR-0004](adr/0004-constrained-decoding-reads-and-is-judged-by-aemijson.md), Basalt never re-invents JSON rules: **`AemiJSON` and `AemiKernel`** are the single source of truth for schema parsing, RFC 8259 validity, and UTF-8 scalar acceptance.

### Supported JSON Schema Surface

- Objects with `required` and **optional properties**, `additionalProperties: false`, deterministic property ordering, and bounded whitespace.
- Arrays with `minItems` / `maxItems`.
- Strings with RFC 8259 escapes, `minLength` / `maxLength` (character counts), `const`, `enum`, and `pattern` (backed by `RegexGrammar` / POPL 2025 RE# symbolic derivatives via `AemiRegex`).
- Numbers & integers with digit-by-digit `minimum` / `maximum` enforcement and non-overflowing exponents.
- Disjoint unions (`anyOf` / `oneOf`), JSON Schema type arrays (e.g. `["string", "null"]`), and local `$defs` / `$ref`.

### Fast Masking Over 128k Vocabularies

- **Trie mask walk (`TokenTrie`):** Cold structural masks (e.g. expecting an object key or enum) compute in **0.03–7 ms** vs 40–178 ms for a flat scan.
- **`StringBodyIndex`:** Unbounded string bodies (where ~99.9% of tokens are legal) compute a cold mask over a 128k vocabulary in **~1.0 ms** (down from 179 ms) and reuse a cached bitmask in **0.077 ms** across the entire string body.
