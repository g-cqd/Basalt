#!/usr/bin/env python3
"""Capture AGX2 literal/modifier edits using agxword, each in a fresh GPU process.

usage: capture-agx2-edits.py AGXWORD AGX_WORD_PROBE NEW_OUTPUT_DIRECTORY
This is a correctness experiment, not a benchmark. No signature, entitlement or system settings change.
"""
import hashlib
import pathlib
import subprocess
import sys

word_tool = pathlib.Path(sys.argv[1]).resolve()
probe = pathlib.Path(sys.argv[2]).resolve()
output = pathlib.Path(sys.argv[3]).resolve()
output.mkdir()  # Refuse to overwrite a previous capture.
package = pathlib.Path(__file__).resolve().parents[2]
source = package / "Scripts/probes/agx-axpy.metal"
archive = output / "axpy.metalar"
subprocess.run([probe, "--capture", source, archive], check=True)
original = "2a81c0820300"
assert archive.read_bytes().count(bytes.fromhex(original)) == 1, "this compiler did not produce the known AGX2 edit site"
cases = [(f"literal-{value:02x}", [("B", value)]) for value in range(256)]
cases += [(f"mod-{a}-{b}-{sat}", [("Am", a), ("Bm", b), ("S", sat)])
          for a in range(4) for b in range(4) for sat in range(2)]
with (output / "results.tsv").open("x") as results:
    results.write("# case\tassignments\tword\tstatus\toutput0\toutput1\toutput2\toutput3 (binary32 hex)\n")
    for name, edits in cases:
        assignments = [f"{field}={value}" for field, value in edits]
        encoded = subprocess.check_output([word_tool, original, *assignments], text=True).strip()
        line = subprocess.check_output([probe, "--run", source, archive, original, encoded], text=True).strip()
        results.write(f"{name}\t{','.join(assignments)}\t{line}\n")
        results.flush()
platform = subprocess.check_output(["sw_vers"], text=True)
platform += subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True)
(output / "platform.txt").write_text(platform)
provenance = "Each variant loads in a fresh process with failOnBinaryArchiveMiss; no timings.\n"
for label, path in [("source", source), ("probe", probe), ("agxword", word_tool)]:
    provenance += f"{label}_sha256={hashlib.sha256(path.read_bytes()).hexdigest()}\n"
(output / "provenance.txt").write_text(provenance)
with (output / "SHA256SUMS").open("x") as sums:
    for path in sorted(output.iterdir()):
        if path.name != "SHA256SUMS":
            sums.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
print(f"captured {len(cases)} fresh-process evaluations (not a timing result)")
