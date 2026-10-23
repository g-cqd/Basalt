# Dense task text (h14g): fitted rules, held-out check, generator

ANEC 10.205.4, target h14g, macOS 27.2 (26B5112a), M2 Pro. 1x1 convolution (equivalently rank-2 matmul;
their text is byte-identical, see ../dense256/README.md). dense-shapes-h14g.tsv holds the 408-byte
__text section of all 202 compiled shapes; skeleton-h14g.bin is the constant part (the 45 words that
vary with shape are zeroed, 45 non-zero constant words remain, copied and not decoded).

How the rules were found, in order, so the strength of each claim is clear:
1. 99 power-of-two shapes (Cin,Cout in 64..1024, S in 16..256): fitted the addressing words.
2. 63 non-power-of-two shapes (Cin 192,320,384,768; Cout 192,384,640,768; S 16,48,96,192): showed the
   addressing words generalise but four tiling words were wrong; refitted those four.
3. 48 further shapes (Cin 128,448,576; Cout 256,448,576,896; S 32,80,112,160) compiled AFTER the rules
   were frozen: 48/48 predicted exactly on every word except 0x14.
Only set 3 is a true hold-out; sets 1-2 informed the rules. All 202 are in the goldens.

Names: two words (0x180, 0x18c) depend on whether the output tensor's name sorts before the input's.
The sweeps used input x and output y; dense-shapes-h14g-output-first.tsv (64 shapes, output a) covers
the other ordering. This was found because the JIT-exported program (output race_export) differed
from the generator at exactly those two words, so the variable was named in the generator's API.

Excluded (compiler emits a different structure; refused, not extrapolated): Cout=128 (404 bytes),
Cin*Cout above 524288 (768x768 and 1024x1024 change several words; 1024x1024x256 is 772 bytes).

Word 0x14 is a compiler cost estimate, roughly (weight bytes + activation bytes)/64KiB with per-tile
rounding; the best affine-floor fit still misses 34 of 202. Its rule is not recovered and the generator
takes it as an input. Whether the hardware depends on it is unknown, since nothing here is executed.

Reproduce a set (new output file), then compare with the TSV rows:

    python3 tools/capture-ane-dense-shapes.py /tmp/ane-compile /tmp/NEW.tsv 128,448,576 256,448,576,896 32,80,112,160
