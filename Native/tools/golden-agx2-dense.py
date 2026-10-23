#!/usr/bin/env python3
"""Independent pinned-reference assembly for sealed dense plans; writes new binary goldens."""
import pathlib,subprocess,sys
ref=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir()
pin="28dd80468d4a6c94fa4dac34ed488196f5fedc5f"
assert subprocess.check_output(["git","-C",ref,"rev-parse","HEAD"],text=True).strip()==pin
sys.path.insert(0,str(ref));import assemble
for vector in (False,True):
    lines=["get_sr r2, sr80","get_sr r6, sr81","iadd r1, r2, r6, lsl 4","iadd r7, 0, r6, lsl 4","iadd r3, u6, r7, lsl 4"]
    if vector:lines+=["iadd r2, 0, r2, lsl 2"]
    lines+=["fadd32 r0.cache, 0.0, 0.0"]
    groups=64 if vector else 256
    for group in range(groups):
        if vector:
            lines+=["device_load 0, i32, xyzw, r4_r5_r6_r7, u0_u1, r2, unsigned","device_load 0, i32, xyzw, r8_r9_r10_r11, u0_u1, r3, unsigned","wait 0"]
            lines += [f"fmadd32 r0.cache, r{4+j}.discard, r{8+j}.discard, r0.cache" for j in range(4)]
        else:
            lines+=["device_load 0, i32, x, r4, u0_u1, r2, unsigned","device_load 0, i32, x, r5, u0_u1, r3, unsigned","wait 0","fmadd32 r0.cache, r4.discard, r5.discard, r0.cache"]
        if group+1<groups:lines += [f"iadd r2, r2, {64 if vector else 16}","iadd r3, r3, 4" if vector else "iadd r3, r3, 1"]
    lines+=["device_store 0, i32, x, r0, u2_u3, r1, unsigned, , 0","stop"]
    name="blocked4" if vector else "scalar"
    (out/f"{name}.asm").write_text("\n".join(lines)+"\n")
    (out/f"{name}.bin").write_bytes(b"".join(assemble.assemble_line(line) for line in lines))
def asm(lines):return b"".join(assemble.assemble_line(line) for line in lines)
for vector in (False,True):
    head=["get_sr r2, sr80","get_sr r6, sr81"]
    if vector:head+=["iadd r7, 0, r6, lsl 4","iadd r3, u6, r7, lsl 4","iadd r2, 0, r2, lsl 2"]
    else:head+=["iadd r7, r2, r6, lsl 4","iadd r6, 0, r6, lsl 4","iadd r3, u6, r6, lsl 4"]
    head+=["fadd32 r1, 0.0, 0.0"]
    if vector:
        body=["device_load 0, i32, xyzw, r4_r5_r6_r7, u0_u1, r2, unsigned","device_load 0, i32, xyzw, r8_r9_r10_r11, u0_u1, r3, unsigned","wait 0"]
        body+=[f"fmadd32 r1, r{4+j}.discard, r{8+j}.discard, r1" for j in range(4)]
        body+=["iadd r2, r2, 64","iadd r3, r3, 4"]
    else:
        body=["device_load 0, i32, x, r4, u0_u1, r2, unsigned","device_load 0, i32, x, r5, u0_u1, r3, unsigned","wait 0","fmadd32 r1, r4.discard, r5.discard, r1","iadd r2, r2, 16","iadd r3, r3, 1"]
    tail=["get_sr r4, sr80","get_sr r5, sr81","iadd r4, r4, r5, lsl 4","device_store 0, i32, x, r1, u2_u3, r4, unsigned, , 0","stop"]
    before_jump=asm(body+["while_icmp r0l, ult, r2, u6, 2"])
    loop=asm(["if_fcmp r0l, eq, 0.0, 0.0, 2"])+before_jump+asm([f"jmp_exec_any pc-{len(before_jump)}"])+asm(["pop_exec r0l.cache, 2"])
    code=asm(head)+asm(["mov_imm r0l.cache, 0","if_icmp r0l, nseq, u6, 0, 1",f"jmp_exec_none pc+{len(loop)+6}"])+loop+asm(["pop_exec r0l, 1"])+asm(tail)
    name="blocked4-loop" if vector else "scalar-loop"
    (out/f"{name}.bin").write_bytes(code)

# 2-output tiled loop
head = [
    "get_sr r2, sr80",
    "get_sr r6, sr81",
    "iadd r7, 0, r6, lsl 4",
    "iadd r3, u6, r7, lsl 4",
    "iadd r2, 0, r2, lsl 3",
    "fadd32 r1, 0.0, 0.0",
    "fadd32 r16, 0.0, 0.0",
]
body = [
    "device_load 0, i32, xyzw, r4_r5_r6_r7, u0_u1, r2, unsigned",
    "iadd r17, r2, 4",
    "device_load 0, i32, xyzw, r12_r13_r14_r15, u0_u1, r17, unsigned",
    "device_load 0, i32, xyzw, r8_r9_r10_r11, u0_u1, r3, unsigned",
    "wait 0",
]
for j in range(4):
    body.append(f"fmadd32 r1, r{4+j}.discard, r{8+j}, r1")
for j in range(4):
    body.append(f"fmadd32 r16, r{12+j}.discard, r{8+j}.discard, r16")
body += [
    "iadd r2, r2, 64",
    "iadd r3, r3, 4",
]
before_jump = asm(body + ["while_icmp r0l, ult, r2, u6, 2"])
loop = asm(["if_fcmp r0l, eq, 0.0, 0.0, 2"]) + before_jump + asm([f"jmp_exec_any pc-{len(before_jump)}"]) + asm(["pop_exec r0l.cache, 2"])
tail = [
    "get_sr r4, sr80",
    "get_sr r5, sr81",
    "iadd r5, 0, r5, lsl 4",
    "iadd r4, r5, r4, lsl 1",
    "device_store 0, i32, x, r1, u2_u3, r4, unsigned, , 0",
    "iadd r4, r4, 1",
    "device_store 0, i32, x, r16, u2_u3, r4, unsigned, , 0",
    "stop",
]
code = asm(head) + asm(["mov_imm r0l.cache, 0", "if_icmp r0l, nseq, u6, 0, 1", f"jmp_exec_none pc+{len(loop)+6}"]) + loop + asm(["pop_exec r0l, 1"]) + asm(tail)
(out / "tiled2-loop.bin").write_bytes(code)

(out/"reference.txt").write_text(pin+"\n")
