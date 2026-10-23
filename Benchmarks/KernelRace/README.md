# KernelRace: the same exact kernel through CPU, Metal, direct AGX and ANE

A standalone, correctness-gated microbenchmark of execution routes. It is not a model benchmark and
not part of the engine. It answers: for one small elementwise operation, what does each way of
running code cost, and does hand-authored AGX already beat the Metal compiler?

Workload: y = 1.5x over 4096 elements. Inputs are normal binary16 values whose significands are
divisible by four, with alternating signs, so the product is exact in FP16 and FP32. An integer
oracle checks every output bit-for-bit, and its expected bytes are independently checked in
Python. A wrong output fails the sample before any timing is accepted.

| Route | What runs |
|---|---|
| cpu-f16, cpu-f32 | scalar host loops (compiler-vectorised), no fast-math or contraction |
| vdsp-f32 | Accelerate vDSP_vsmul |
| metal-f32, -f32x4, -f16, -f16x2 | MSL compiled offline to a metallib |
| agx-f32, agx-f16x2 | Rust-assembled AGX2 bodies in the pinned envelope (M1 26B5101f / M2 Pro 26B5112a only) |
| ane-jit-f16 | MIL compiled once by the ordinary ANE JIT, then evaluated resident |

Modes: resident-single (one call), resident-serial32 (32 calls, one submission each),
resident-batch32 (32 dependent dispatches in one command buffer; GPU only),
native-copy-single (copy native-format input in, run, copy output out). Worker setup is recorded
separately. Each route has its own persistent process, because AGX bodies share a pipeline identity
that a same-process cache can mask. All route/mode cells are interleaved in rotating, alternating
order inside one run, after a 90-second soak.

## Implemented next steps

Additional routes: agx-map-f32 / agx-map-f16x2 remove the y load; agx-wide-f32x4 /
agx-wide-f16x8 use one128-bit load/store per four words. metal-f16x8 is the compiler control.
agx-native-f32x4 / agx-native-f16x8 additionally use the load/store instruction's native index*16
addressing, eliminating the explicit index-multiply instruction. The address-mode validator rejects
mixing pre-scaled and native addressing. FP32/FP16 bodies shrink to48/72 bytes (from56/80).
The scalar declaration remains in the captured interface carrier; no independent interface schema is claimed.

Use --elements to select eight-aligned sizes through16777216 and --routes for an explicit subset.
Legacy AGX routes retain their old bounds. For large sizes, use a subset to avoid unnecessary resident
worker memory. Example: --elements 1048576 --routes cpu-f16,metal-f16x8,agx-wide-f16x8.

Use --workload dense for W[256,256] times X[256,S]. Inputs/weights are integers1...2, so every
partial sum is an exactly representable integer <=1024. CPU scalar, BLAS, Metal, MPS and ANE
ane-matmul-f16 / ane-conv-f16 implement this same work. Dense sizes are4096-aligned through1M.
agx-dense-f32 (scalar) and agx-dense4-f32 (four-channel blocked, X pre-packed outside the timed block) are
sealed generated C256/S16 plans (4096 elements only); other AGX dense shapes are explicitly unavailable.
`agx-dense-loop-f32` / `agx-dense4-loop-f32` run the channel loop in hardware (150/174 bytes).
Experimental `agx-dense-tiled2-f32` computes two adjacent sequence positions per thread, sharing
weights (250 bytes, 20 register words, 8x256 grid). The packed input is unchanged. `metal-dense4-f32`
and `metal-dense-tiled2-f32` are offline-compiled controls with the same packed buffers, fixed shape,
per-output FMA order, grids and full-SIMD threadgroup policy. These controls separate layout and
specialization from instruction-generation quality; the general `metal-f32` baseline does not.
No speedup is established for these dense routes; see domain/agx 0015 for scope and evidence.
A harness bug (an under-sized guard snapshot overflowing the heap on the packed route) once made these
routes crash intermittently; ASan now covers them and is the regression guard. KERNEL_RACE_EXPORT=NEW_DIRECTORY on
an ANE worker exports the actual MIL and weights for offline instruction-format investigation.

energy.py collects longer idle/active windows and refuses net-energy claims when counters or their
calibration cannot support them. One-second windows still read zero with the existing PMP mapping;
this is not evidence of zero consumption and is not explained merely by short kernel duration.
KERNEL_RACE_ASAN=1 builds a correctness-only sanitizer variant; calibrated measurement refuses it.

## Running

    bash build.sh /tmp/NEW_DIRECTORY
    KERNEL_RACE_ASSETS=/tmp/NEW_DIRECTORY python3 -m unittest -v
    python3 race.py smoke --assets /tmp/NEW_DIRECTORY --output /tmp/NEW_SMOKE.json
    python3 race.py calibrate --assets /tmp/NEW_DIRECTORY      # quiet machine only
    python3 race.py measure --assets /tmp/NEW_DIRECTORY --output /tmp/NEW_REPORT.json

measure refuses unless the Comparison harness's gates pass (load under 2.5, nominal thermals, AC,
no Low Power Mode, fixed-work probe within 1.15x of a calibration under four hours old and bound to
these exact artifacts). It holds the machine-measure lease and re-gates around every round.
smoke suppresses all timings and rankings. Reports are create-only. The optional --meter flag
records raw IOReport counters as diagnostics; no net energy is claimed, because no stable idle
subtraction exists for windows this short.

## First valid result: M1, macOS 27.2 (26B5101f), 11 samples, load 1.25-1.78

Median host time per evaluation (IQR) in microseconds; GPU device time from command-buffer clocks.

| Route | single | serial32 | batch32 (GPU device) | copy+run |
|---|---|---|---|---|
| cpu-f16 | **0.21** (0.12) | **0.12** | n/a | **0.54** |
| cpu-f32 | 0.38 | — | n/a | — |
| metal-f16 | 250 (23) | 248 | 11.0 (2.07) | 257 |
| metal-f32 | 513 (495) | — | **10.8** | — |
| agx-f32 | 268 (34) | 248 | 11.5 (2.41) | 267 |
| agx-f16x2 | 258 (24) | 245 | 11.0 (2.11) | 271 |
| ane-jit-f16 | 340 (182) | 180 | n/a | 184 |

Full distributions, p95, all 36 cells and provenance: results/m1-26B5101f-20261023T1229.json.

What it shows, scoped to this one 16 KiB operation:

- **The CPU wins by three orders of magnitude.** At this size, every accelerator is dominated by
  submission and completion latency, not arithmetic.
- **Batching is the GPU's lever.** Encoding 32 dispatches in one command buffer cuts the per-call
  cost about 23x (about 250 to 11 microseconds). Device time is about 2 microseconds.
- **Hand-authored AGX does not yet beat compiled Metal.** The AGX and Metal medians are within each
  other's spread. This is expected: the bootstrap xy_a ABI still loads an unused y element (8 or 16
  KiB extra) and carries an unused scalar binding. The fp16x2 packing removes half the threads and
  matches compiled half2.
- **The ANE works but loses at this size.** About 180 microseconds per resident evaluation; it
  would need a much larger operation to amortise that.

The M2 Pro attempt was refused at load 3.09 after its soak and published nothing
(results/m2pro-26B5112a-20261023T1221-refused.json). M3 (macOS 26.7.1) passes correctness for the
eight non-AGX routes; the AGX routes correctly refuse an unverified part/build.

Not established: anything about LLM inference speed, larger or bandwidth-bound kernels, energy, or
AGX advantages after the ABI drops the unused load. Those are the next measurements, not
conclusions from this one.
