#!/usr/bin/env python3
"""Offline-only compiler register-pressure captures; never launch these with the x/y/a live probe.
usage: capture-agx2-resources.py PINNED_APPLEGPU_CHECKOUT NEW_OUTPUT_DIRECTORY
The generated sources address extended x spans; no GPU execution is performed.
"""
import hashlib,json,pathlib,re,struct,subprocess,sys
reference=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve()
pin='28dd80468d4a6c94fa4dac34ed488196f5fedc5f'
assert subprocess.check_output(['git','-C',reference,'rev-parse','HEAD'],text=True).strip()==pin
sys.path.insert(0,str(reference));import applegpu
metal=pathlib.Path(subprocess.check_output(['xcrun','-f','metal'],text=True).strip());tt=metal.parent/'metal-tt'
version=subprocess.check_output([metal,'--version'],text=True)
assert '32023' in version,'this retained corpus pins compiler 32023'
out.mkdir()
def sections(data):
    assert struct.unpack_from('<I',data)[0]==0xfeedfacf
    result={};command=32
    for _ in range(struct.unpack_from('<I',data,16)[0]):
        kind,size=struct.unpack_from('<II',data,command);assert size>=8
        if kind==0x19:
            for k in range(struct.unpack_from('<I',data,command+64)[0]):
                pos=command+72+80*k
                name,segment,addr,length,offset=struct.unpack_from('<16s16sQQI',data,pos)
                assert offset+length<=len(data)
                result[(segment.rstrip(b'\0').decode(),name.rstrip(b'\0').decode())]=data[offset:offset+length]
        command+=size
    return result
def field(data,table,index):
    vtable=table-struct.unpack_from('<i',data,table)[0];length=struct.unpack_from('<H',data,vtable)[0]
    assert 4+index*2+2<=length
    offset=struct.unpack_from('<H',data,vtable+4+index*2)[0];assert offset
    return table+offset
with (out/'registers.tsv').open('x') as table:
    table.write('# loads\tmax_general_word\tresource_field0\n')
    for count in [1,2,4,8,12,16,24,32,48,64]:
        folder=out/str(count);folder.mkdir()
        code='#include <metal_stdlib>\nusing namespace metal;\nkernel void axpy(device const float *x [[buffer(0)]],device float *y [[buffer(1)]],constant float &a [[buffer(2)]],uint i [[thread_position_in_grid]]){\n'
        code+=''.join(f'float v{k}=x[i+{k*65536}u];\n' for k in range(count))
        code+='float z=y[i];\n'+''.join(f'z=fma(a,v{k},z);\n' for k in range(count))+'y[i]=z;\n}\n'
        (folder/'source.metal').write_text(code)
        subprocess.run([metal,'-std=metal3.2','-O3','-c',folder/'source.metal','-o',folder/'source.air'],check=True)
        subprocess.run(['xcrun','metallib',folder/'source.air','-o',folder/'source.metallib'],check=True)
        (folder/'pipeline.mtlp-json').write_text(json.dumps({'pipelines':{'compute_pipelines':[{'compute_function':'axpy'}]}}))
        subprocess.run([tt,'-arch','applegpu_g14s','-platform_version','macos','27.0','27.0','-o',folder/'image.metalar',folder/'pipeline.mtlp-json',folder/'source.metallib'],check=True,capture_output=True)
        outer=sections((folder/'image.metalar').read_bytes());nested=sections(outer[('__TEXT','__compute')])
        for (segment,name),payload in nested.items():(folder/f'{segment}-{name}.bin').write_bytes(payload)
        raw=nested[('__GPU_METADATA','__compute')];root=struct.unpack_from('<I',raw)[0];slot=field(raw,root,0)
        resource=slot+struct.unpack_from('<I',raw,slot)[0];budget=struct.unpack_from('<I',raw,field(raw,resource,0))[0]
        text=nested[('__TEXT','__text')];assert text[:64]==bytes(64);pos=64;general=[];lines=[]
        while pos<len(text):
            word=applegpu.opcode_to_number(text[pos:]);descriptor=next(d for d in applegpu.instruction_descriptors if d.matches(word))
            size=descriptor.decode_size(word);assert 2<=size<=len(text)-pos
            asm=str(descriptor.disassemble(word)).rstrip();lines.append(f'{pos:04x} {asm}')
            general += [int(n) for n in re.findall(r'\br(\d+)(?:[lh])?\b',asm)]
            pos+=size
        (folder/'assembly.txt').write_text('\n'.join(lines)+'\n');highest=max(general)
        assert budget==(highest+4)&~3
        table.write(f'{count}\t{highest}\t{budget}\n')
(out/'provenance.txt').write_text(f'OFFLINE ONLY; extended x spans; no GPU execution\narch=applegpu_g14s\ncompiler={version}\nreference={pin}\nresource field role remains inferred from these controlled variants\n')
with (out/'SHA256SUMS').open('x') as sums:
    for path in sorted(out.rglob('*')):
        if path.is_file() and path.name!='SHA256SUMS':sums.write(f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n')
