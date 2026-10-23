# Dense256 operand encoding: compiler controls, not edited execution

Captured on M2 Pro macOS27.2 (26B5112a), ANEC10.205.4, targeth14g. The original MIL programs also
execute correctly through ordinary ANE JIT; these HWX files are offline compiler products only.

matmul.hwx and conv.hwx have byte-identical408-byte executable sections, zero-filled16KiB constant
sections, and identical131072-byte __KERN_0 payloads. Here those kernel payloads contain FP16 weights:
16 banks, each8192 bytes, holding16 output rows transposed across256 input columns.

The two tagged controls identify all65536 logical positions uniquely using normal halfwords:
low stores0x3000+(index&1023), high stores0x3000+(index>>10). Combined output tags give a complete
bijection, not a guessed layout from repeated1/2 values.

The Rust encoder implements the index-bit permutation, not a copied compiler table:
physical [bank:4][column:8][row:4] maps to logical [output-row:8][input-column:8].
The real weight.bin contains a4096-byte header region followed by the row-major tensor.
model.mil is convolution; matmul.mil is its mathematically equivalent rank2 form.

Reproduce from Native, with an independently built Scripts/probes/ane-compile.m:

    python3 tools/capture-ane-dense.py /tmp/ane-compile /tmp/NEW_DENSE_CAPTURE

Full containers encode source paths, so compare executable/operand section bytes, not whole-file
hashes across output directories. The emitter is restricted to h14g dense256. No general instruction
decoder, other shape/target support, edited-HWX load or entitlement/security change is claimed.
