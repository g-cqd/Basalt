# Offline resource-pressure captures

`compiler-32023-g14s` contains ten **offline-only** compiler captures, not GPU executions.
The sources deliberately read extended x spans. **Do not feed these pressure kernels to the x/y/a
live probe:** its resource contract does not allocate those spans.

The compiler is Apple metal 32023 / toolchain v27.1.266.1; the reference decoder is pinned to
applegpu `28dd80468d4a6c94fa4dac34ed488196f5fedc5f`. `registers.tsv` records the highest rendered
general-register word and resource-table field 0. In all ten cases the field equals the word count
rounded up to four. That correlation supports an **INFERRED**, not universal, register-budget role.
The table is reached structurally through the FlatBuffer root's field 0, then table field 0.

Reproduce with new output paths, from Native:

```sh
python3 tools/capture-agx2-resources.py /tmp/agx/applegpu /tmp/agx-resources-new
```

The live xy_a_v3 evidence is separate, under `tests/hardware/scratch`: its original x/y/a bindings remain
unchanged; only a known resource word changes from 4 to 8 and scratch r3...r7 is enabled. It does not
execute the pressure-source kernels and does not establish another metadata field's semantics.
