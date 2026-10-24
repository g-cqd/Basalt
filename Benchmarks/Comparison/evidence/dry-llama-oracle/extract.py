#!/usr/bin/env python3
"""Extracts, unedited, the pieces of llama.cpp's DRY sampler that the driver compiles.

    extract.py /path/to/llama.cpp/src/llama-sampler.cpp > dry_verbatim.h

The pinned commit is c060ca974c773c7c3d17fd1b66dc9d312bc292c0 (the one Benchmarks/Comparison/build.sh pins). Nothing is rewritten: the
ring buffer template, `struct llama_sampler_dry` and `llama_sampler_dry_apply` are copied byte for byte.
"""
import sys

src = open(sys.argv[1]).read()
struct = src.index("struct ring_buffer {")
ring_start = src.rfind("template", 0, struct)
ring_end = src.index("\n};\n", struct) + 4
ctx_start = src.index("struct llama_sampler_dry {")
ctx_end = src.index("};\n", ctx_start) + 3
apply_start = src.index("static void llama_sampler_dry_apply(")
apply_end = src.index("static void llama_sampler_dry_reset(")
print("// Verbatim from ggml-org/llama.cpp c060ca974c773c7c3d17fd1b66dc9d312bc292c0, src/llama-sampler.cpp")
print(src[ring_start:ring_end])
print(src[ctx_start:ctx_end])
print(src[apply_start:apply_end])
