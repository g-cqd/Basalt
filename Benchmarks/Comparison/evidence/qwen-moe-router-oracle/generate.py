#!/usr/bin/env python3
"""Runs the official Qwen3.5 MoE router on seeded logit rows and writes the rows the Swift tests replay.

    curl -sS -o modeling_qwen3_5_moe.py \
      https://raw.githubusercontent.com/huggingface/transformers/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
    uv run --no-project --with torch python generate.py modeling_qwen3_5_moe.py > rows.txt 2> tie-observations.txt
    uv run --no-project --with torch python generate.py modeling_qwen3_5_moe.py --qwen38-shape > shape-rows.txt

`Qwen3_5MoeTopKRouter` is extracted from the pinned file unedited and executed. Three names it uses are supplied here:
`nn` and `torch` are the real modules; `F.softmax` is the real `torch.nn.functional.softmax`; `F.linear` is replaced by the
identity, because the router's input row *is* the logit row under test (a real linear layer would have to multiply
-infinity by zero, which is NaN, and the projection is not part of the routing arithmetic); `use_kernel_forward_from_hub` is a
no-op decorator (the hub kernel replaces `forward` only when a kernel is installed and requested).

Row format, one case per line, every float as the hex of its IEEE binary32 bit pattern so that infinities and extreme values
round-trip exactly:

    <experts> <top-k> | <logits...> | <selected expert ids...> | <weights...>

Rows where the k-th and the (k+1)-th selected probability, or two selected probabilities, are equal in binary32 are NOT written
to rows.txt: which of the tied experts a backend picks is unspecified (torch.topk, ggml argsort), and these tests do not
invent cross-runtime equality. They are listed with torch's observed order on stderr, as information only.
"""
import random
import re
import struct
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as torch_functional

source = open(sys.argv[1]).read()
start = source.index("class Qwen3_5MoeTopKRouter(nn.Module):")
end = source.index("\n\nclass ", start)
router_source = source[start:end]

functional = types.SimpleNamespace(
    linear=lambda hidden_states, weight: hidden_states,
    softmax=torch_functional.softmax,
)
namespace = {
    "nn": nn, "torch": torch, "F": functional,
    "use_kernel_forward_from_hub": lambda name: (lambda cls: cls),
}
exec(router_source, namespace)  # noqa: S102 - the extracted upstream class, nothing else
Router = namespace["Qwen3_5MoeTopKRouter"]


def bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def as_f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def route(logits: list[float], top_k: int):
    config = types.SimpleNamespace(num_experts_per_tok=top_k, num_experts=len(logits), hidden_size=len(logits))
    router = Router(config)
    row = torch.tensor([logits], dtype=torch.float32)
    _, scores, indices = router(row)
    probabilities = torch.nn.functional.softmax(row, dtype=torch.float, dim=-1)[0]
    return indices[0].tolist(), scores[0].tolist(), probabilities.tolist()


def has_tie(probabilities: list[float], top_k: int) -> bool:
    ranked = sorted(probabilities, reverse=True)[: min(top_k + 1, len(probabilities))]
    return any(a == b for a, b in zip(ranked, ranked[1:]))


generator = random.Random(20261025)
extremes = [3.0e38, -3.0e38, 1.0e30, -1.0e30, 0.0, 1.0e-30, -1.0e-30, 1.1754944e-38, 1.0e-45, 80.0, -80.0, 88.0, -104.0]
cases: list[tuple[list[float], int]] = []

for experts in (2, 3, 4, 8, 16, 64, 256):
    for scale in (0.01, 1.0, 5.0, 30.0):
        ks = {1, min(2, experts), min(8, experts), experts, max(1, experts - 1)}
        for top_k in sorted(ks if experts <= 64 else {8}):  # 256-wide rows are large; one k covers them
            repeats = 2 if experts <= 16 else 1
            for _ in range(repeats):
                cases.append(([as_f32(generator.gauss(0, scale)) for _ in range(experts)], top_k))

for _ in range(30):  # extreme finite values mixed with ordinary ones
    experts = generator.choice([3, 8, 16, 64])
    row = [as_f32(generator.choice(extremes) if generator.random() < 0.5 else generator.gauss(0, 3)) for _ in range(experts)]
    cases.append((row, generator.randint(1, min(8, experts))))

for _ in range(20):  # a large common offset: softmax is shift-invariant, so is the selection
    experts = generator.choice([4, 8, 64])
    offset = generator.choice([1.0e4, -1.0e4, 1.0e20, -1.0e20])
    cases.append(([as_f32(offset + generator.gauss(0, 2)) for _ in range(experts)], generator.randint(1, min(8, experts))))

for _ in range(20):  # one expert far above the rest: the others' probabilities underflow
    experts = generator.choice([4, 8, 64])
    row = [as_f32(generator.gauss(0, 1)) for _ in range(experts)]
    row[generator.randrange(experts)] += generator.choice([60.0, 200.0, 1.0e6])
    cases.append(([as_f32(x) for x in row], generator.randint(1, min(8, experts))))

for _ in range(24):  # masked experts: -infinity in some positions, at least one finite
    experts = generator.choice([4, 8, 64])
    row = [as_f32(generator.gauss(0, 2)) for _ in range(experts)]
    for index in generator.sample(range(experts), generator.randint(1, experts - 1)):
        row[index] = float("-inf")
    cases.append((row, generator.randint(1, min(8, experts))))

if len(sys.argv) > 2 and sys.argv[2] == "--qwen38-shape":
    # Qwen3.8-2.4T-A95B's pinned config (huggingface.co/Qwen/Qwen3.8-2.4T-A95B @ 207bd685...) says qwen3_5_moe_text with
    # num_experts = 512 and num_experts_per_tok = 10: the same router class, at that width. Separate seed, so the main rows
    # above are not touched.
    shaper = random.Random(20261026)
    cases = []
    for scale in (1.0, 5.0, 30.0):
        for _ in range(2):
            cases.append(([as_f32(shaper.gauss(0, scale)) for _ in range(512)], 10))
    masked = [as_f32(shaper.gauss(0, 2)) for _ in range(512)]
    for index in shaper.sample(range(512), 480):
        masked[index] = float("-inf")
    cases.append((masked, 10))
    cases.append(([as_f32(shaper.choice(extremes) if shaper.random() < 0.5 else shaper.gauss(0, 3)) for _ in range(512)], 10))
    cases.append(([as_f32(1.0e20 + shaper.gauss(0, 2)) for _ in range(512)], 10))

written = 0
tied = 0
agrees = 0
for logits, top_k in cases:
    indices, weights, probabilities = route(logits, top_k)
    if has_tie(probabilities, top_k):
        tied += 1
        lower_first = sorted(range(len(logits)), key=lambda i: (-probabilities[i], i))[:top_k]
        agrees += lower_first == indices
        print(f"tie n={len(logits)} k={top_k} torch_order={indices} lower_index_first={lower_first}", file=sys.stderr)
        continue
    written += 1
    print(
        f"{len(logits)} {top_k} | " + " ".join(f"{bits(x):08x}" for x in logits)
        + " | " + " ".join(str(i) for i in indices)
        + " | " + " ".join(f"{bits(w):08x}" for w in weights)
    )
print(f"rows={written} ties_excluded={tied} torch_matches_lower_index_first={agrees} torch={torch.__version__}", file=sys.stderr)
