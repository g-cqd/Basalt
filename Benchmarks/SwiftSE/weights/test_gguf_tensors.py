"""The numpy decoders against Basalt's own dequantiser, on a real checkpoint (skipped without one).

Needs a reference dump from a small Swift tool that calls `ModelWeights.view(of:).materialisedFloat32()`:
    refdump MODEL.gguf 4096 blk.16.ffn_down.weight blk.15.ffn_down.weight blk.16.attn_gate.weight > ref.json
    SWIFTSE_MODEL=MODEL.gguf SWIFTSE_REFDUMP=ref.json python -m unittest test_gguf_tensors
Measured on Ornith-1.5-9B-Q5_K_M: Q5_K, Q6_K and F32 all match to the bit.
"""
import json
import os
import unittest

import numpy as np

from gguf_tensors import GGUF


@unittest.skipUnless(os.environ.get("SWIFTSE_MODEL") and os.environ.get("SWIFTSE_REFDUMP"), "no model or reference dump")
class DecoderTests(unittest.TestCase):
    def test_decoders_match_basalt_bit_for_bit(self):
        model = GGUF(os.environ["SWIFTSE_MODEL"])
        reference = json.load(open(os.environ["SWIFTSE_REFDUMP"]))
        for name, values in reference.items():
            tensor = model.tensors[name]
            rows = -(-len(values) // tensor.shape[0])
            mine = model.rows(name, 0, rows).reshape(-1)[:len(values)]
            np.testing.assert_array_equal(mine, np.array(values, dtype=np.float32), err_msg=name)


if __name__ == "__main__":
    unittest.main()
