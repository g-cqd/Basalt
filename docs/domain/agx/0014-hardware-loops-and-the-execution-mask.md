---
status: draft
verified-on: M2 Pro (g14s) macOS 27.2 (26B5112a); AGX2 only; M1 and M3 not run
---

# 0014 Hardware loops and the execution mask

A Metal-compiled counted loop (`for k < n`, n a buffer scalar) was captured and disassembled with the
pinned applegpu reference. The sealed dense plans of 0010 can run their channel loop in hardware instead
of unrolling it: the 256-step scalar plan shrinks from 10,782 bytes to 150, the 64-step blocked plan from
4,262 to 174.

The control-flow frame, in the order the compiler emits it:

```
mov_imm   r0l, 0                  ; clear the mask register
if_icmp   r0l, nseq, u6, 0, 1     ; enter when u6 != 0 (pushes one level)
jmp_exec_none  end                ; every lane left: skip the loop
if_fcmp   r0l, eq, 0.0, 0.0, 2    ; the disassembler's "push_exec r0l, 2"
 loop: ...body...
while_icmp r0l, cc, A, B, 2       ; lane stays active while cc(A,B)
jmp_exec_any   loop               ; any lane active: branch back
pop_exec  r0l.cache, 2
end: pop_exec r0l, 1
```

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| 1 | `push_exec` is `if_fcmp r0l, eq, 0.0, 0.0, n`, and exists in no separate table row. | The compiler's bytes `421000000000` assemble from that text in the pinned reference and from fields (Dt 0, cc 0, n 2) in the Rust table. | REFERENCE-CHECKED |
| 2 | Branch offsets are signed 32-bit byte distances from the start of the jump instruction, forward or backward. | Compiler loop: jump at 0x9c, offset 0xffffffcc, target 0x68. The pinned assembler takes `pc-N`/`pc+N` and agrees byte for byte with the generated bodies. | REFERENCE-CHECKED |
| 3 | Metal's `nseq` is signed not-equal (cc 4, ccn 1), not "less than". Its counted loop works only because the index steps by one from zero. A loop that starts at a per-thread offset or steps by more must use `ult` (cc 1, ccn 0). | First hardware run used `nseq` against a bound the index never equals: both kernels hung and the worker timed out. With `ult` both complete. | HARDWARE-VERIFIED |
| 4 | The loop bound can be the raw u6 word already bound for the offset. | The scalar index runs s, s+16, ... and first reaches 4096 after 256 steps; the blocked index reaches it after 64. No extra uniform is bound. | HARDWARE-VERIFIED |
| 5 | Both looped plans compute the same 4096 outputs as the unrolled plans and the integer oracle. | KernelRace dense, `agx-dense-loop-f32` and `agx-dense4-loop-f32`: 4096 verified outputs each on M2 Pro, input and output guards intact. | HARDWARE-VERIFIED |
| 6 | The accumulator must not be the register-cache form across the back edge. | The compiler's loop writes `r1` without `.cache`; the generator does the same and the output store re-reads the grid position after the loop, as the compiler does. Whether `.cache` is safe across a back edge was not tested. | INFERRED |
| 7 | The looped plans are faster than the unrolled ones. | One diagnostic run each, load above the 2.5 gate: scalar 0.53 ms and 0.16 ms against 1.7 ms unrolled, blocked 99 and 31 µs against 73 and 28 µs. Not a gated measurement. | UNKNOWN |
