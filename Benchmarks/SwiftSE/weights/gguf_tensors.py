"""Reads a GGUF file's tensor table and decodes tensors to float32 with numpy: the weight-editing tools' view of a model.

Decoders follow ggml's block layouts (`ggml-quants.c`) for the types an edit reads: F32, F16, BF16, Q8_0, Q4_K, Q5_K,
Q6_K. Each is checked against ggml's reference values in `test_gguf_tensors.py`.
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

QK_K = 256
# (name, elements per block, bytes per block)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 30: ("BF16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
         7: ("Q5_1", 32, 24), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110)}


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple[int, ...]  # GGUF order: innermost first (ne0 = row length)
    type: int
    offset: int  # absolute byte offset in the file

    @property
    def type_name(self) -> str:
        return TYPES.get(self.type, (f"type{self.type}", 0, 0))[0]

    @property
    def nbytes(self) -> int:
        _, elements, size = TYPES[self.type]
        count = 1
        for extent in self.shape:
            count *= extent
        return count // elements * size


class GGUF:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.file = open(self.path, "rb")
        self.map = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: dict[str, object] = {}
        self.tensors: dict[str, Tensor] = {}
        self._parse()

    def _read(self, fmt: str):
        values = struct.unpack_from("<" + fmt, self.map, self.position)
        self.position += struct.calcsize("<" + fmt)
        return values[0] if len(values) == 1 else values

    def _string(self) -> str:
        length = self._read("Q")
        text = self.map[self.position:self.position + length].decode("utf-8", "replace")
        self.position += length
        return text

    def _value(self, kind: int):
        scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if kind in scalar:
            return self._read(scalar[kind])
        if kind == 8:
            return self._string()
        if kind == 9:
            inner, count = self._read("I"), self._read("Q")
            if inner in scalar and count > 64:  # skip long arrays (vocabularies): not needed here
                self.position += count * struct.calcsize(scalar[inner])
                return f"<array of {count}>"
            return [self._value(inner) for _ in range(count)]
        raise ValueError(f"unknown metadata type {kind}")

    def _parse(self) -> None:
        self.position = 0
        if self.map[:4] != b"GGUF":
            raise ValueError("not a GGUF file")
        self.position = 4
        _version, tensor_count, kv_count = self._read("I"), self._read("Q"), self._read("Q")
        for _ in range(kv_count):
            key = self._string()
            self.metadata[key] = self._value(self._read("I"))
        entries = []
        for _ in range(tensor_count):
            name = self._string()
            rank = self._read("I")
            shape = tuple(self._read("Q") for _ in range(rank))
            kind, offset = self._read("I"), self._read("Q")
            entries.append((name, shape, kind, offset))
        alignment = int(self.metadata.get("general.alignment", 32))
        data = (self.position + alignment - 1) // alignment * alignment
        for name, shape, kind, offset in entries:
            self.tensors[name] = Tensor(name, shape, kind, data + offset)

    def raw(self, name: str) -> memoryview:
        tensor = self.tensors[name]
        return memoryview(self.map)[tensor.offset:tensor.offset + tensor.nbytes]

    def rows(self, name: str, start: int = 0, count: int | None = None) -> np.ndarray:
        """Rows `start ..< start + count` of a 2-D tensor (each `shape[0]` long) as float32, shape (count, shape[0])."""
        tensor = self.tensors[name]
        width = tensor.shape[0]
        height = 1
        for extent in tensor.shape[1:]:
            height *= extent
        count = height - start if count is None else count
        _, elements, size = TYPES[tensor.type]
        row_bytes = width // elements * size
        begin = tensor.offset + start * row_bytes
        raw = np.frombuffer(self.map, dtype=np.uint8, count=count * row_bytes, offset=begin)
        return decode(tensor.type, raw, count * width).reshape(count, width)

    def matrix(self, name: str) -> np.ndarray:
        return self.rows(name)


def decode(kind: int, raw: np.ndarray, count: int) -> np.ndarray:
    if kind == 0:
        return raw.view("<f4")[:count].astype(np.float32)
    if kind == 1:
        return raw.view("<f2")[:count].astype(np.float32)
    if kind == 30:
        return (raw.view("<u2")[:count].astype(np.uint32) << 16).view(np.float32)
    if kind == 8:
        blocks = raw.reshape(-1, 34)
        scale = blocks[:, :2].copy().view("<f2").astype(np.float32)
        quants = blocks[:, 2:].view(np.int8).astype(np.float32)
        return (quants * scale).reshape(-1)[:count]
    if kind in (12, 13):
        return _decode_q45k(raw, kind == 13).reshape(-1)[:count]
    if kind == 14:
        return _decode_q6k(raw).reshape(-1)[:count]
    raise NotImplementedError(f"decoding {TYPES.get(kind, (kind,))[0]}")


def _scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ggml's get_scale_min_k4 for all 8 sub-blocks: 12 packed bytes -> 8 six-bit scales and mins."""
    q = scales.astype(np.uint8)
    sc = np.empty((q.shape[0], 8), dtype=np.uint8)
    mn = np.empty((q.shape[0], 8), dtype=np.uint8)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0x0F) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def _decode_q45k(raw: np.ndarray, five: bool) -> np.ndarray:
    size = 176 if five else 144
    blocks = raw.reshape(-1, size)
    d = blocks[:, 0:2].copy().view("<f2").astype(np.float32)
    dmin = blocks[:, 2:4].copy().view("<f2").astype(np.float32)
    sc, mn = _scale_min_k4(blocks[:, 4:16])
    if five:
        qh = blocks[:, 16:48]
        qs = blocks[:, 48:176]
    else:
        qs = blocks[:, 16:144]
    out = np.empty((blocks.shape[0], QK_K), dtype=np.float32)
    for chunk in range(4):  # 64 values per chunk: low nibbles then high nibbles of 32 bytes
        q = qs[:, chunk * 32:(chunk + 1) * 32]
        low = (q & 0x0F).astype(np.float32)
        high = (q >> 4).astype(np.float32)
        if five:
            low += ((qh >> (2 * chunk)) & 1).astype(np.float32) * 16
            high += ((qh >> (2 * chunk + 1)) & 1).astype(np.float32) * 16
        j = 2 * chunk
        out[:, chunk * 64:chunk * 64 + 32] = d * sc[:, j:j + 1] * low - dmin * mn[:, j:j + 1]
        out[:, chunk * 64 + 32:chunk * 64 + 64] = d * sc[:, j + 1:j + 2] * high - dmin * mn[:, j + 1:j + 2]
    return out


def _decode_q6k(raw: np.ndarray) -> np.ndarray:
    blocks = raw.reshape(-1, 210)
    ql = blocks[:, 0:128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].view(np.int8).astype(np.float32)
    d = blocks[:, 208:210].copy().view("<f2").astype(np.float32)
    out = np.empty((blocks.shape[0], QK_K), dtype=np.float32)
    for half in range(2):  # 128 values per half
        lo = ql[:, half * 64:(half + 1) * 64]
        hi = qh[:, half * 32:(half + 1) * 32]
        sc = scales[:, half * 8:(half + 1) * 8]
        for part in range(4):  # 32 values each
            src = lo[:, (part & 1) * 32:(part & 1) * 32 + 32]
            nibble = (src >> 4) if part >= 2 else (src & 0x0F)
            q = (nibble | (((hi >> (2 * part)) & 3) << 4)).astype(np.int16) - 32
            l = np.arange(32)
            scale = sc[:, (l // 16) + 2 * part]
            out[:, half * 128 + part * 32:half * 128 + part * 32 + 32] = d * scale * q
    return out
