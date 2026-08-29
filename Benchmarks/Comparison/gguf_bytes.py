#!/usr/bin/env python3
"""List a GGUF's tensors, their packings and their byte counts.

Separates what a decode step *streams* (every projection, plus the output head)
from what it *gathers* (the token embedding table, one row per token). The
distinction is the difference between a bandwidth figure that means something
and one that does not.
"""
import struct, sys, collections

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1),
    25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}

class R:
    def __init__(self, f): self.f = f
    def u32(self): return struct.unpack("<I", self.f.read(4))[0]
    def u64(self): return struct.unpack("<Q", self.f.read(8))[0]
    def i32(self): return struct.unpack("<i", self.f.read(4))[0]
    def f32(self): return struct.unpack("<f", self.f.read(4))[0]
    def f64(self): return struct.unpack("<d", self.f.read(8))[0]
    def u8(self): return struct.unpack("<B", self.f.read(1))[0]
    def i8(self): return struct.unpack("<b", self.f.read(1))[0]
    def u16(self): return struct.unpack("<H", self.f.read(2))[0]
    def i16(self): return struct.unpack("<h", self.f.read(2))[0]
    def i64(self): return struct.unpack("<q", self.f.read(8))[0]
    def b(self): return self.u8() != 0
    def s(self):
        n = self.u64()
        return self.f.read(n).decode("utf-8", "replace")
    def value(self, t):
        if t == 0: return self.u8()
        if t == 1: return self.i8()
        if t == 2: return self.u16()
        if t == 3: return self.i16()
        if t == 4: return self.u32()
        if t == 5: return self.i32()
        if t == 6: return self.f32()
        if t == 7: return self.b()
        if t == 8: return self.s()
        if t == 9:
            et = self.u32(); n = self.u64()
            return [self.value(et) for _ in range(n)]
        if t == 10: return self.u64()
        if t == 11: return self.i64()
        if t == 12: return self.f64()
        raise ValueError(f"unknown kv type {t}")

def load(path):
    with open(path, "rb") as f:
        r = R(f)
        magic = f.read(4)
        assert magic == b"GGUF", magic
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kv = {}
        for _ in range(n_kv):
            k = r.s(); t = r.u32(); kv[k] = r.value(t)
        tensors = []
        for _ in range(n_tensors):
            name = r.s()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ttype = r.u32()
            offset = r.u64()
            tensors.append((name, dims, ttype, offset))
        return kv, tensors

def tensor_bytes(dims, ttype):
    name, blk, sz = GGML_TYPES[ttype]
    n = 1
    for d in dims: n *= d
    return n * sz // blk, name

for path in sys.argv[1:]:
    kv, tensors = load(path)
    arch = kv.get("general.architecture", "?")
    print(f"\n=== {path.split('/')[-1]} ===")
    for k in ("block_count", "embedding_length", "feed_forward_length",
              "attention.head_count", "attention.head_count_kv", "vocab_size"):
        full = f"{arch}.{k}"
        if full in kv: print(f"  {k:26s} {kv[full]}")
    if "tokenizer.ggml.tokens" in kv:
        print(f"  {'tokens':26s} {len(kv['tokenizer.ggml.tokens'])}")
    streamed = collections.Counter()
    gathered = collections.Counter()
    per_type = collections.Counter()
    # A model with no output.weight ties its head to token_embd, and a tied
    # embedding is BOTH gathered (as the embedding) and streamed (as the LM
    # head GEMV, every token). Counting it only as gathered undercounted
    # Qwen2.5-1.5B's streamed bytes by 191 MB -- a fifth of the model -- and
    # every effective-bandwidth number derived from this script with it.
    tied = not any(name.startswith("output.weight") for name, *_ in tensors)
    for name, dims, ttype, off in tensors:
        b, tname = tensor_bytes(dims, ttype)
        per_type[tname] += b
        if name.startswith("token_embd"):
            gathered[tname] += b
            if tied:
                streamed[tname] += b
        else:
            streamed[tname] += b
    tot = sum(per_type.values())
    print(f"  total tensor bytes         {tot/1e6:10.1f} MB")
    print(f"  streamed per decode step   {sum(streamed.values())/1e6:10.1f} MB")
    print(f"  gathered (token_embd)      {sum(gathered.values())/1e6:10.1f} MB")
    print("  by packing (streamed):", ", ".join(
        f"{k} {v/1e6:.1f}MB" for k, v in sorted(streamed.items(), key=lambda x: -x[1])))
    print("  by packing (gathered):", ", ".join(
        f"{k} {v/1e6:.1f}MB" for k, v in sorted(gathered.items(), key=lambda x: -x[1])))
    # Distinct projection shapes, for the kernel probe.
    shapes = collections.Counter()
    for name, dims, ttype, off in tensors:
        if len(dims) == 2 and not name.startswith("token_embd"):
            shapes[(int(dims[0]), int(dims[1]), GGML_TYPES[ttype][0])] += 1
    print("  shapes (k, n, packing) x count:")
    for (k, n, t), c in sorted(shapes.items(), key=lambda x: -x[1] * x[0][0] * x[0][1]):
        if k * n < 4096: continue
        print(f"    k={k:7d} n={n:7d} {t:6s} x{c:3d}  {c*k*n/1e6:8.1f} Mweights")
