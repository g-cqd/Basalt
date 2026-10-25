---
status: pending
blocked-by:
date: 2026-10-24
---

# 0027 — Cover the Qwen and Gemma decoder architectures, independently of model size

The user expanded the implementation target from models that fit the development Mac to **all the
Qwen/Gemma architectures discussed**. The M2 Pro / 16 GiB limits local checkpoint validation, not
which decoder semantics Basalt should implement. This supersedes a small-model-only development
scope; it does not turn any currently refused model into supported execution.

## Scope

| Family / branch | Representative checkpoints | Coverage required |
|---|---|---|
| Qwen3.5 dense hybrid | 0.8B, 2B, 4B, 9B | Retain current Gated DeltaNet/full-attention implementation; accept official 4B/9B exports rather than generalise from one derivative. |
| Qwen3.5 routed/shared experts | 35B-A3B and larger exports | Hybrid attention plus actual routed and shared feed-forward experts, including routing weights and gates. |
| Qwen3.8 dense | 27B | Its inspected config uses `qwen3_5_text`; verify feature/tensor equivalence rather than add a marketing-name alias. Full checkpoint capacity remains a separate gate. |
| Qwen3.8 routed/shared experts | 2.4T-A95B | Its inspected config uses `qwen3_5_moe_text`; large layer/expert counts and checked storage/planning matter even when local full execution is impossible. |
| Qwen3.8 Flash-Next | Flash-Next | **Separate `qwen4_exp_text` branch**, not merely Qwen3.5 plus MoE. Recover all additional forward semantics before accepting it. |
| Gemma 4 efficient | E2B, E4B | Per-layer embeddings, shared-KV layers, local/global attention geometry and rotary behavior. “Effective” parameters must not be used as stored-weight size. |
| Gemma 4 dense | 31B | Local/global attention, different global KV geometry, tied global K/V and proportional RoPE; no invented efficient-model PLE term. |
| Gemma 4 unified | 12B | Text path of `gemma4_unified_text`, including its own global KV geometry and K/V tying. Text-only execution must not invoke vision-specific masks. |
| Gemma 4 routed experts | 26B-A4B | Gemma attention plus its actual expert-selection/weighting algorithm, not Qwen's router assumed interchangeable. |

Existing Qwen3 and older Gemma acceptance stays intact. This work does not retroactively claim all
older Gemma variants were validated. Image/video/audio encoders, projectors and multimodal serving
are separate extensions; “unified” text-decoder coverage is not a claim of full multimodal support.

## Evidence and gaps as of main 84f30ec

- Qwen3.5 0.8B Q8_0/Q4_0 and 2B Q4_K_M have existing checkpoint acceptance. The 9B derivative
  has short-prompt evidence and unresolved long-prompt divergence, not blanket official-9B support.
- `ArchitectureSupport+Refusals.swift` currently refuses per-layer geometry, real sliding-window
  attention, per-layer embeddings, cross-layer KV sharing and MoE. Preserve these named refusals
  until the corresponding execution is implemented and independently checked. Loading is not support.
- Gemma E2B/E4B configs declare local head width 256, global head width 512, per-layer input width
  256, and respectively 20/18 shared-KV layers. Local window is 512. Full attention uses proportional
  partial RoPE; local attention uses a different base. Existing uniform cache geometry cannot express this.
- Gemma 31B and 12B have no PLE or shared-KV-layer requirement in the inspected configs, but differ
  in global KV-head counts and declare `attention_k_eq_v`. Their local window is 1024.
- Gemma 26B-A4B declares 128 experts and top-k 8. Qwen35B-A3B declares 256 experts, top-k 8,
  and a shared expert. Those counts do not establish the respective forward algorithms.
- Flash-Next declares `hc_count`/`hc_lowrank`, `indexer_*`, `ngram_*`, `ple_*` and a distinct
  `qwen4_exp_text` model type. Config field names establish that a separate semantic audit is needed;
  they do not establish an implementation of hyper-connections, indexing or n-gram conditioning.

## Ordered, separately verifiable implementation slices

| Slice | Outcome | Dependencies / acceptance |
|---|---|---|
| A | Maintain a feature-based coverage manifest, with pinned configs/exports and honest status. | Separate architecture implementation, checkpoint acceptance, backend acceptance and capacity. Unknown/new terms fail closed; never infer support from a family name alone. |
| B1 | Represent per-layer attention head/KV/rotary geometry in core metadata and cache planning. | Preserve existing uniform/hybrid APIs by default. Synthetic mixed-head cases, checked byte counts and allocation refusal must pass before lifting any execution refusal. |
| B2 | Execute true local/global attention and proportional rotary behavior on the host path. | B1. Compare local masks, boundary eviction, rotary coordinates and logits against an independent implementation. A global “sliding cache” policy is not per-layer sliding-window attention. |
| C1 | Execute Gemma's per-layer embeddings and conditioning. | A; verify tensor naming, projection, scaling and gating from the pinned forward code. Perturb/remove each term in a regression to prove the test detects it. |
| C2 | Execute shared-KV layers and tied K/V projections with explicit ownership. | B1/B2. Reset, eviction, checkpoint, cancellation and rewind must not duplicate writes or restore incompatible layers. |
| D | Accept Gemma 4 E2B/E4B and the dense/unified text branches on the host path. | B/C as required per branch. Complete-token and selected-logit comparisons; no substitution of one branch's optional terms for another's. |
| E1 | Execute Qwen's routed/shared expert feed-forward path. | A. Synthetic independent router/FFN oracle for ranking/ties, weighting, renormalisation, shared gating, bias, quantized slices and tails. No full dense expert expansion. |
| E2 | Execute Gemma's routed expert feed-forward path. | B2/C2 as required; independent Gemma router/FFN oracle. Reuse primitive operations only after establishing identical semantics. |
| F | Execute Flash-Next's additional text-decoder terms. | A/E1. First pin and inspect the actual forward implementation and recover the `hc`/indexer/ngram/PLE contract. Do not alias it to the Qwen3.5 decoder. |
| G | Lower accepted host features into compiled Metal decode/prefill. | Each host slice independently accepted first. Preserve fp32 recurrent state, explicit precision policy and all frozen oracles; cover stop/reset/checkpoint behavior on the new state layouts. |
| H | Accept checkpoint/backend/context combinations and measure representative workloads. | Small models locally, large models on sufficiently provisioned hardware. Tokenizer/template/greedy/sample/constraint coverage is explicit; timings include memory, TTFT, prefill and decode. |

The first **B1 foundation** is recorded in diary 2026-10-24-10: typed geometry overrides and a checked
mixed-layer KV plan. Diary 2026-10-25-01 moves actual host float plane storage onto those spans, including
unequal K/V widths and capacities; the public cache/decoder API remains uniform and mixed Q8 is refused.
Diary 2026-10-25-02 imports GGUF KV arrays and explicit local/global geometry, validates scalar/array
FFN declarations and refuses unimplemented variation. Diary 2026-10-25-03 adds the generalized cache
contract and public mixed host lifecycle, preserving the old uniform specialization. Diary 2026-10-25-04
widens host forward/reference generation with whole-forward cache preflight; diary 2026-10-25-05 adds
streaming and an independently checked pure Qwen router. Compiled/speculative providers remain uniform;
nonuniform model attention, MoE execution and layer-aware MLX architecture import are not enabled.
Diary 2026-10-25-07 hardens scalar MLX configuration and packed placement boundaries, not those execution
features. The immediate continuation is **B1 remaining format migration, then B2 attention semantics**,
with speculative ownership migrated
separately before it can consume mixed caches. Existing Qwen
acceptance and metadata work in A can proceed independently. Large-variant support is not contingent
on downloading a multi-hundred-GB checkpoint to a 16 GiB machine.

## Acceptance levels and memory constraints

A coverage row must separately say:

1. **Config understood:** fields and tensor layout are recorded; no computation claimed.
2. **Feature implemented:** synthetic/oracle tests exercise the actual mathematical terms.
3. **Host checkpoint accepted:** a named model revision/export/hash and context has executed correctly.
4. **Compiled backend accepted:** the same workload and state transitions pass on Metal.
5. **Performance measured:** paired exact-output evidence exists for that workload.

A full checkpoint not exercised due to local RAM is **capacity-blocked / checkpoint-unvalidated**,
not silently counted as accepted by a tiny synthetic fixture. Bounds and budgeting still get tested
with scaled or metadata-only cases that do not attempt impossible allocations. Expert *active*
parameter counts never stand in for resident weight bytes. No automatic giant downloads, swap-heavy
“fit” claims, global memory/security changes or weakening of tests to make a model appear supported.

## Pinned official config references

Inspected through the official Hugging Face repositories on 2026-10-24. These pin configuration
evidence; implementation work must also pin the actual forward source and GGUF/export provenance.

- [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json)
- [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0/config.json)
- [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/207bd685a7e3696cfaff12ded7c6a7ea0f88c996/config.json)
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/config.json)
- [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/842da3794eaa0b77d5f08bae87a17459d91ff475/config.json)
- [Gemma 4 26B-A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json)
- [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json),
  [E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json),
  [12B unified](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json): inspected current
  configs motivate the geometry/PLE/sharing rows; pin immutable revisions before implementation fixtures.

The existing release-readiness checklist (0026), named refusals, fixture cancellation reporting,
release-only quality gate, 188-family duplication baseline and shared-load measurement rules remain
in force. API/ISA experiments are not prerequisites for this architecture work.
