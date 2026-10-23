#!/usr/bin/env python3
"""Reference fixed-length field patches for six AGX2 floating-point forms.

usage: golden_agx2_edits.py PATH_TO_APPLEGPU_CHECKOUT > edits.tsv
Length-changing reference encodings are refused. Otherwise the original length bit is retained, since
this corpus tests fixed-length edits, not the reference's optional shortening of equivalent encodings.
"""
import pathlib
import subprocess
import sys

reference = pathlib.Path(sys.argv[1])
commit = subprocess.check_output(["git", "-C", str(reference), "rev-parse", "HEAD"], text=True).strip()
assert commit == "28dd80468d4a6c94fa4dac34ed488196f5fedc5f", commit
sys.path.insert(0, str(reference))
import applegpu  # noqa: E402

print(f"# reference {commit}; original_hex\tfield\tvalue\tfixed_length_hex_or_refused")
for name in ("fadd16", "fadd32", "fmul16", "fmul32", "fmadd16", "fmadd32"):
    descriptor = next(d for d in applegpu.instruction_descriptors if d.name == name)
    sizes = {field: size for _, size, field in descriptor.fields}
    fields = {field: 0 for field, _ in descriptor.merged_fields}
    fields["D"] = 0
    # A high register forces extension bytes on the baseline. Also test a short encoding.
    for register in (0, 128):
        fields["A"] = register
        fields["At"] = 1
        original = descriptor.encode_fields(fields)
        length = descriptor.decode_size(original)
        raw = descriptor.to_bytes(original).hex()
        for field, parts in descriptor.merged_fields:
            width = sum(sizes[subfield] for subfield, _ in parts)
            assert width <= 8
            for value in range(1 << width):
                patched = descriptor.patch_fields(original, {field: value})
                if descriptor.decode_size(patched) > length:
                    expected = "refused"
                else:
                    if descriptor.sizes[0] != descriptor.sizes[1]:
                        bit = 1 << descriptor.length_bit_pos
                        patched = (patched & ~bit) | (original & bit)
                    expected = patched.to_bytes(length, "little").hex()
                print(f"{raw}\t{field}\t{value}\t{expected}")
