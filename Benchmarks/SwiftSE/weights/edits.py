"""Weight edits in the shape WSP-Scope (arXiv 2611.09382) found useful on Qwen3.5, written as a GGUF copy Basalt serves.

An edit is a list of operations on named tensors. Each touched tensor is decoded to float32, edited, and written back as
F16 (the engine has no k-quant encoder; GGUF allows a type per tensor), through `applyedit`, which calls Basalt's
`GGUFWriter`. Untouched tensors are copied byte for byte.

Orientation: a GGUF 2-D tensor of shape (ne0, ne1) holds ne1 rows of ne0 values, and the layer computes
`y[r] = sum_c W[r, c] x[c]` with r over ne1, c over ne0. So for `ffn_down` (12288, 4096), FFN unit u writes column u of
every one of the 4096 rows: "scale FFN unit u" scales `W[:, u]`. For `attn_output` (4096, 4096) or the linear-attention
`ssm_out`, head h of width 256 owns columns `h*256 ..< (h+1)*256`.

    edits.py apply --model M.gguf --out E.gguf --op 'scale_unit blk.16.ffn_down.weight 5032 -32'
    edits.py random-control --model M.gguf --out R.gguf --like 'scale_unit blk.16.ffn_down.weight 5032 -32' --seed 1
"""
from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gguf_tensors import GGUF

#: Built with `swift build -c release --package-path tools`; override with $SWIFTSE_APPLYEDIT.
APPLY = os.environ.get("SWIFTSE_APPLYEDIT", str(Path(__file__).resolve().parent / "tools/.build/release/applyedit"))


def parse(op: str) -> tuple[str, list[str]]:
    words = op.split()
    return words[0], words[1:]


def apply_op(matrix: np.ndarray, kind: str, args: list[str], head_width: int = 256) -> np.ndarray:
    """`matrix` (rows, columns) edited in place by one operation; returns it."""
    if kind == "scale_unit":  # scale one input unit's column: an FFN unit's write into the residual stream
        unit, factor = int(args[0]), float(args[1])
        matrix[:, unit] *= factor
    elif kind == "scale_head":  # scale one attention head's slice of an output projection
        head, factor = int(args[0]), float(args[1])
        matrix[:, head * head_width:(head + 1) * head_width] *= factor
    elif kind == "scale_row":  # scale one output row
        row, factor = int(args[0]), float(args[1])
        matrix[row, :] *= factor
    elif kind == "rank_one":  # W += alpha * u v^T, u and v given as .npy files of the right lengths
        u, v, alpha = np.load(args[0]), np.load(args[1]), float(args[2])
        matrix += alpha * np.outer(u, v).astype(np.float32)
    else:
        raise ValueError(f"unknown operation {kind}")
    return matrix


def random_like(matrix: np.ndarray, kind: str, args: list[str], seed: int, head_width: int = 256) -> list[str]:
    """Arguments for an operation of the same kind and magnitude on a random unit/head/row: the matched control."""
    rng = np.random.default_rng(seed)
    if kind == "scale_unit":
        return [str(int(rng.integers(matrix.shape[1]))), args[1]]
    if kind == "scale_head":
        return [str(int(rng.integers(matrix.shape[1] // head_width))), args[1]]
    if kind == "scale_row":
        return [str(int(rng.integers(matrix.shape[0]))), args[1]]
    raise ValueError(f"no random control for {kind}")


def write(model: str, out: str, ops: list[str], control_seed: int | None = None) -> list[str]:
    """Writes the edited copy; returns the operations actually applied (the control's, when `control_seed` is set)."""
    source = GGUF(model)
    by_tensor: dict[str, list[tuple[str, list[str]]]] = {}
    applied = []
    for op in ops:
        kind, words = parse(op)
        name, args = words[0], words[1:]
        by_tensor.setdefault(name, []).append((kind, args))
    pairs = []
    with tempfile.TemporaryDirectory() as scratch:
        for name, operations in by_tensor.items():
            matrix = source.matrix(name)
            for kind, args in operations:
                if control_seed is not None:
                    args = random_like(matrix, kind, args, control_seed)
                apply_op(matrix, kind, args)
                applied.append(" ".join([kind, name, *args]))
            path = Path(scratch) / f"{name}.f16"
            matrix.astype("<f2").tofile(path)
            pairs.append(f"{name}={path}")
        subprocess.run([APPLY, model, out, *pairs], check=True)
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    a = commands.add_parser("apply")
    a.add_argument("--model", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--op", action="append", required=True)
    r = commands.add_parser("random-control")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--like", action="append", required=True)
    r.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if args.command == "apply":
        print("\n".join(write(args.model, args.out, args.op)))
    else:
        print("\n".join(write(args.model, args.out, args.like, control_seed=args.seed)))


if __name__ == "__main__":
    main()
