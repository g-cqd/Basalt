# Eight-word resource profile: guarded M1/M2 captures

76 fresh-process evaluations, 291884 exact outputs across M1 26B5101f and M2 Pro 26B5112a.
The main typed kernel uses r7; additional r3...r6 variants add distinct half-integer constants so stale
same-math results cannot satisfy all variants. Scalar cases are 0, 1.5, -1.5, 3; r7 covers the 19
boundary counts through 65536, the other words cover 65 elements. Inputs remain unchanged and output
guards remain intact in every retained complete allocation.

Only resource-table field 0 changes from 4 to 8 in the metadata payload, besides the container/span
relocations already owned by the emitter. Its register-budget role is **INFERRED** from controlled
compiler captures; accepted execution of this bounded profile is **HARDWARE-VERIFIED** here. No
under-declared-resource negative execution was attempted. No arbitrary allocation policy is inferred.

From Native, on the exact target/build, with a fresh output directory:

```sh
python3 tools/capture-agx2-sized.py target/release/agxasm target/release/agxdump \
  /tmp/agx-sized-probe g14s-26B5112a /tmp/agx-scratch-new scratch
```

For M1 select g13g-26B5101f. Compile the standalone probe as in `kernels/agx2/sized/README.md`.
The retained interface library still carries the original compiler IR. The caller loads files rather
than calling MSL source compilation or add-pipeline/serialize; framework internals were not traced.
No speed, residency, energy or production integration claim is made.
