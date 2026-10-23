#!/usr/bin/env python3
"""Recompile the four h14g dense256 controls into a new directory; never loads HWX."""
import hashlib,pathlib,shutil,struct,subprocess,sys
compiler=pathlib.Path(sys.argv[1]).resolve();out=pathlib.Path(sys.argv[2]).resolve();out.mkdir()
fixtures=pathlib.Path(__file__).resolve().parents[1]/"crates/ane/tests/dense256"
for name in ["conv","matmul","low","high"]:
    folder=out/name;(folder/"weights").mkdir(parents=True)
    source=fixtures/("matmul.mil" if name=="matmul" else "model.mil")
    shutil.copyfile(source,folder/"model.mil")
    weights=bytearray((fixtures/"weight.bin").read_bytes())
    if name in ("low","high"):
        shift=0 if name=="low" else 10
        for index in range(65536):struct.pack_into("<H",weights,4096+index*2,0x3000+((index>>shift)&1023))
    (folder/"weights/weight.bin").write_bytes(weights)
    subprocess.run([compiler,folder/"model.mil",out/f"{name}.hwx","h14g"],check=True)
with (out/"SHA256SUMS").open("x") as sums:
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name!="SHA256SUMS":sums.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}\n")
