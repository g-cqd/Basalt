# Qwen3.5 MoE router against the official implementation

`generate.py` extracts `Qwen3_5MoeTopKRouter` unedited from the pinned transformers file and runs it under torch on 205 seeded
logit rows (and on 7 rows at the Qwen3.8 width). `to_swift.py` wraps them as `Tests/BasaltCoreTests/QwenMoERouting{Oracle,Shape}Fixture.swift`,
which `QwenMoERoutingOracleTests` replays against `QwenMoERouting`; `attribute.py` explains the residual difference.

Pinned source: huggingface/transformers `a672eb5f474b8b30173e9f96eab66adf292da635`,
`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (sha256 `d7af4862…c6c2`), torch 2.14.1 on CPU.

    curl -sS -o modeling_qwen3_5_moe.py https://raw.githubusercontent.com/huggingface/transformers/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
    uv run --no-project --with torch python generate.py modeling_qwen3_5_moe.py > rows.txt 2> ties.txt
    python3 to_swift.py rows.txt | cmp - ../../../../Tests/BasaltCoreTests/QwenMoERoutingOracleFixture.swift
    python3 to_swift.py shape-rows.txt shapeRows | cmp - ../../../../Tests/BasaltCoreTests/QwenMoERoutingShapeFixture.swift
    uv run --no-project --with torch python attribute.py rows.txt

A second run produced byte-identical rows.

## What the official forward does (read from the pinned file)

1. `softmax(router_logits, dtype=float32)` over all experts;
2. `torch.topk(probs, num_experts_per_tok)`, sorted, largest first;
3. `top_values /= top_values.sum()`, **unconditionally**: the Qwen3.5 config has no `norm_topk_prob`;
4. the weights are cast back to the logits' dtype.

Other pinned configurations, so nobody assumes they are the same: `Qwen3MoeTopKRouter` renormalises only if `norm_topk_prob`
(default `False`); `Qwen3NextTopKRouter` likewise (default `True`). The text model type is `qwen3_5_moe_text`. The pinned tree
has no `qwen3_8` implementation; there is a `qwen4_exp` directory that was not read.

The block around the router (`Qwen3_5MoeSparseMoeBlock`) also runs a shared expert, `sigmoid(shared_expert_gate(x)) *
shared_expert(x)`, and adds it to the routed output. That is not part of this component; it is documented here so that
the router is not mistaken for the MoE layer.

llama.cpp (`c060ca9`, `qwen35moe.cpp` -> `build_moe_ffn`) selects with softmax gating and normalised weights, the same
semantics, plus a clamp of the weight sum at 2^-14 and a multiplication by `expert_weights_scale`. The clamp cannot act below
16384 experts (the sum is at least `1 / experts`); the scale is not in the official router. Read only; llama.cpp was not run.

## Arithmetic contract

Upstream's router runs in binary32 (`softmax(..., dtype=torch.float)`), and `QwenMoERouting` now does too, in the order torch's
CPU kernel performs it (pytorch v2.14.1 `aten/src/ATen/native/cpu/SoftMaxKernel.cpp`, `_vec_softmax_lastdim`, sha256 `8a49d0f0…`):
maximum; `exp(x - max)`; sum; **one reciprocal**; each probability `exp * reciprocal`. The selected probabilities are summed and
divided by that sum (a true division, `router_top_value /= router_top_value.sum(...)`). An earlier revision computed the
subtraction, exponential, sums and normalisation in double precision while documenting single precision; that was wrong and is
corrected (diary 2026-10-25-12).

## What the oracle shows

- All 205 rows select exactly the same experts in the same order; so do the 7 rows at 512 experts and k = 10 (below).
- 743 of the 1189 weights are bit-identical to torch's. The rest differ by at most 0.43 of an allowance derived from upstream's
  arithmetic: a weight whose logit is `z` below the maximum is sensitive to the rounding of the `exp` input by about
  `|z| * 2^-24`, so the allowance is `(6 + |z|/2) * 2^-23` (before the correction, with double-precision arithmetic, the worst row
  used 0.70 of the same allowance). The allowance was not changed. The earlier double-precision revision differed by 57
  binary32 steps near 1e-36; that historical observation is not a universal error proof for the corrected float32 pipeline.
  These fixtures establish agreement on the retained rows, not a worst-case bound for arbitrary expert counts/logits.
- What remains is two things that reading the source cannot remove, measured by `attribute.py` on the same rows: torch's
  vectorised `exp` differs from Float32-rounded Python `math.exp` (a binary64 libm reference) by 1 ulp on 313 of 4374 elements
  (7%), and `torch.sum` differs from
  an index-order float32 sum on 51 of 205 rows, by up to 5 ulp. This implementation uses the platform's `expf` (not measured
  against an exact exponential) and adds in index order, then in ranking order. Neither Python's libm reference nor this
  comparison certifies correctly rounded real exponentials; the numerical attribution is relative to that named reference.
- The allowance does not tell division from multiplication by a reciprocal (they differ by at most one step); the contract
  above is from the source, not from the test.
- 57 generated rows were excluded because two selected probabilities, or the k-th and (k+1)-th, are equal in binary32. On them
  torch's order is **not** lower-index-first: it agrees with that rule on 27 of 57 and differs on 30, including which expert is
  selected at the boundary (for example `n=64, k=3`). `QwenMoERouting` fixes lower index first as its own contract and
  documents that other runtimes may differ; nothing asserts equality on ties.

## The Qwen3.8 configuration

The pinned configs (roadmap 0027) were read, not inferred from a name:

| Config | model_type | Router-relevant keys |
|---|---|---|
| `Qwen/Qwen3.8-2.4T-A95B` @ `207bd685a7e3696cfaff12ded7c6a7ea0f88c996` (sha256 `4e381954…`) | `qwen3_5_moe_text`, architecture `Qwen3_5MoeForCausalLM` | `num_experts` 512, `num_experts_per_tok` 10, shared expert width 2048, **no** `norm_topk_prob`, bfloat16 |
| `Qwen/Qwen3.8-Flash-Next` @ `de4b8e4d43b917e7706784d8bb445c9af86a3540` (sha256 `889658f2…`) | `qwen4_exp_text`, architecture `Qwen4ExpForConditionalGeneration` | 512 experts, 10 per token: **a different model type, its forward was not read**, so nothing here claims it routes the same way |

The pinned transformers tree has no `qwen3_8` class: no such class was audited, and Qwen3.8's routed model runs through
`Qwen3_5MoeTopKRouter`. `generate.py ... --qwen38-shape` adds rows at 512 experts and k = 10 (separate seed, main rows untouched);
7 were kept, 2 excluded as ties.

## Not covered

Shared-expert execution, expert execution, bfloat16 weights, the router's linear projection (the oracle feeds logits
directly, the projection is not routing arithmetic), batches (the operation routes one token), and any checkpoint.
