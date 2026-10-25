# Qwen3.5 MoE router against the official implementation

`generate.py` extracts `Qwen3_5MoeTopKRouter` unedited from the pinned transformers file and runs it under torch on 205 seeded
logit rows. `to_swift.py` wraps the rows as `Tests/BasaltCoreTests/QwenMoERoutingOracleFixture.swift`, which
`QwenMoERoutingOracleTests` replays against `QwenMoERouting`.

Pinned source: huggingface/transformers `a672eb5f474b8b30173e9f96eab66adf292da635`,
`src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py` (sha256 `d7af4862…c6c2`), torch 2.14.1 on CPU.

    curl -sS -o modeling_qwen3_5_moe.py https://raw.githubusercontent.com/huggingface/transformers/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
    uv run --no-project --with torch python generate.py modeling_qwen3_5_moe.py > rows.txt 2> ties.txt
    python3 to_swift.py rows.txt | cmp - ../../../../Tests/BasaltCoreTests/QwenMoERoutingOracleFixture.swift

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

## What the oracle shows

- All 205 rows select exactly the same experts in the same order.
- Weights differ from the official ones by up to 0.70 of an allowance derived from upstream's arithmetic: upstream subtracts
  the row maximum in binary32, so a weight whose logit is `z` below the maximum has a relative error of about `|z| * 2^-24`
  (about 4e-6 at `z = -80`, 57 binary32 steps at a weight near 1e-36). This implementation takes the difference in double
  precision, so the gap is upstream's own error. A fixed ulp bound would have been wrong; the test asserts the derived bound
  and that the closest row uses at least a tenth of it.
- 57 generated rows were excluded because two selected probabilities, or the k-th and (k+1)-th, are equal in binary32. On them
  torch's order is **not** lower-index-first: it agrees with that rule on 27 of 57 and differs on 30, including which expert is
  selected at the boundary (for example `n=64, k=3`). `QwenMoERouting` fixes lower index first as its own contract and
  documents that other runtimes may differ; nothing asserts equality on ties.

## Not covered

Shared-expert execution, expert execution, bfloat16 weights, the router's linear projection (the oracle feeds logits
directly, the projection is not routing arithmetic), batches (the operation routes one token), and any checkpoint.
