#!/usr/bin/env python3
"""Recompile 1x1-convolution shapes with ANEC (h14g) and write one text hex per shape. Never loads HWX.

usage: capture-ane-dense-shapes.py ANE_COMPILE NEW_OUTPUT.tsv CIN_LIST COUT_LIST SEQ_LIST [OUTPUT_NAME]
Input is named x; OUTPUT_NAME defaults to y (sorts after x). A name that sorts before x flips two words.
e.g.   ... /tmp/ane-compile /tmp/new.tsv 128,448,576 256,448,576,896 32,80,112,160
Compare columns 1-4 and the text with crates/ane/tests/descriptor/dense-shapes-h14g.tsv.
"""
import itertools,pathlib,struct,subprocess,sys,tempfile
compiler,output=sys.argv[1],pathlib.Path(sys.argv[2])
lists=[[int(v) for v in arg.split(",")] for arg in sys.argv[3:6]]
name=sys.argv[6] if len(sys.argv)>6 else "y"
def text_section(data):
    offset=32
    for _ in range(struct.unpack_from("<I",data,16)[0]):
        kind,size=struct.unpack_from("<II",data,offset)
        if kind==0x19:
            for i in range(struct.unpack_from("<I",data,offset+64)[0]):
                a=offset+72+80*i;name,_,_,length,start=struct.unpack_from("<16s16sQQI",data,a)
                if name.rstrip(b"\0")==b"__text":return data[start:start+length]
        offset+=size
    raise SystemExit("no __text")
with output.open("x") as out,tempfile.TemporaryDirectory() as scratch:
    out.write("# cin\tcout\tsequence\testimate_0x14\ttext_hex\n")
    for cin,cout,seq in itertools.product(*lists):
        d=pathlib.Path(scratch)/f"{cin}_{cout}_{seq}";(d/"weights").mkdir(parents=True)
        n=cout*cin;blob=bytearray(4096+2*n);struct.pack_into("<II",blob,0,1,2);struct.pack_into("<IIQQ",blob,64,0xdeadbeef,1,2*n,4096)
        for i in range(n):struct.pack_into("<H",blob,4096+2*i,0x3c00)
        (d/"weights/weight.bin").write_bytes(blob)
        mil=(f'program(1.3)\n[buildInfo = dict<string, string>({{{{"coremltools-version", "9.0"}}}})]\n{{\nfunc main<ios18>(tensor<fp16, [1, {cin}, 1, {seq}]> x) {{\n'
             f'tensor<fp16, [{cout}, {cin}, 1, 1]> w = const()[name=string("w"), val=tensor<fp16, [{cout}, {cin}, 1, 1]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];\n'
             'string pad_type = const()[name=string("pad_type"), val=string("valid")];\ntensor<int32, [2]> strides = const()[name=string("strides"), val=tensor<int32, [2]>([1,1])];\n'
             'tensor<int32, [4]> pad = const()[name=string("pad"), val=tensor<int32, [4]>([0,0,0,0])];\nint32 groups = const()[name=string("groups"), val=int32(1)];\n'
             f'tensor<fp16, [1, {cout}, 1, {seq}]> {name} = conv(dilations=strides,groups=groups,pad=pad,pad_type=pad_type,strides=strides,weight=w,x=x)[name=string("{name}")];\n}} -> ({name});\n}}\n')
        (d/"model.mil").write_text(mil)
        if subprocess.run([compiler,d/"model.mil",d/"out.hwx","h14g"],capture_output=True).returncode:continue
        text=text_section((d/"out.hwx").read_bytes())
        out.write(f"{cin}\t{cout}\t{seq}\t{struct.unpack_from('<I',text,0x14)[0]}\t{text.hex()}\n")
