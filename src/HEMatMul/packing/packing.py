"""Python access to HE im2col packages written by the C++ packer.

The packer itself is C++ (``he_packer.hpp``) because OpenFHE's Python
bindings do not expose the RNS limbs of a ciphertext. This module reads and
writes the binary package files so Python code (scripts, notebooks, a GPU or
FPGA host model) can work on the coefficients directly.

Layout (see ``include/he_package.hpp``): ``data`` has shape ``(L, T, C, N)``,
limb-major; for each RNS limb, every object's ``(c0, c1)`` polynomial pair is
stored back to back. A tile is ``axis_width_bits // 64`` consecutive words of
one polynomial; tiles are not interleaved.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

import numpy as np

MAGIC = b"HEPACKLM"
VERSION = 1
HEADER = struct.Struct("<8s15Q")  # 128 bytes
FLAG_NTT = 1
FLAG_COPY_PACKED = 2


class PackageKind(IntEnum):
    INPUT_CIPHERTEXTS = 1   # X' (m x n), object = column * chunks + chunk
    WEIGHT_PLAINTEXTS = 2   # W' (n x k), object = output_group * n + kernel
    RESULT_CIPHERTEXTS = 3  # Y (m x k),  object = output_group * chunks + chunk


@dataclass
class HEPackage:
    kind: PackageKind
    ring_dim: int
    num_limbs: int
    num_objects: int
    num_components: int
    axis_width_bits: int
    matrix_rows: int
    matrix_cols: int
    chunks_per_column: int
    copies: int
    plain_modulus: int
    moduli: np.ndarray                       # (L,) uint64
    data: np.ndarray = field(repr=False)     # (L, T, C, N) uint64

    @property
    def words_per_tile(self) -> int:
        return self.axis_width_bits // 64

    @property
    def tiles_per_poly(self) -> int:
        return self.ring_dim // self.words_per_tile

    @property
    def output_groups(self) -> int:
        return -(-self.matrix_cols // self.copies)

    def offset(self, limb: int, obj: int, comp: int, coeff: int = 0) -> int:
        """Word index into the flat payload."""
        T, C, N = self.num_objects, self.num_components, self.ring_dim
        return ((limb * T + obj) * C + comp) * N + coeff

    def poly(self, limb: int, obj: int, comp: int = 0) -> np.ndarray:
        return self.data[limb, obj, comp]

    def tile(self, limb: int, obj: int, comp: int, index: int) -> np.ndarray:
        w = self.words_per_tile
        return self.data[limb, obj, comp, index * w:(index + 1) * w]

    def flat(self) -> np.ndarray:
        """The contiguous payload as one uint64 vector (no copy)."""
        return self.data.reshape(-1)


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise ValueError(what)


def load_package(path, mmap: bool = True) -> HEPackage:
    """Read a package file. With ``mmap`` the payload is a read-only memmap."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
    _check(len(raw) == HEADER.size, "file too short for a package header")
    (magic, version, header_bytes, kind, flags, N, L, T, C, axis, rows, cols,
     chunks, copies, t, payload_offset) = HEADER.unpack(raw)
    _check(magic == MAGIC, "not an HEPACKLM package")
    _check(version == VERSION and header_bytes == HEADER.size, "unsupported package version")
    _check(kind in (1, 2, 3), "unknown package kind")
    _check(flags & FLAG_NTT and not flags & ~(FLAG_NTT | FLAG_COPY_PACKED), "unsupported flags")
    _check(bool(flags & FLAG_COPY_PACKED) == (copies > 1), "copy flag does not match copies")
    _check(min(N, L, T, C) > 0 and C == (1 if kind == 2 else 2), "invalid counts")
    _check(axis % 64 == 0 and axis > 0 and N % (axis // 64) == 0, "invalid axis width")
    _check(payload_offset == HEADER.size + 8 * L, "unexpected payload offset")
    words = L * T * C * N
    _check(path.stat().st_size == payload_offset + 8 * words, "file size does not match header")

    moduli = np.fromfile(path, dtype="<u8", count=L, offset=HEADER.size).astype(np.uint64)
    shape = (L, T, C, N)
    if mmap:
        data = np.memmap(path, mode="r", dtype="<u8", offset=payload_offset, shape=shape)
    else:
        data = np.fromfile(path, dtype="<u8", count=words, offset=payload_offset).reshape(shape)
    return HEPackage(PackageKind(kind), N, L, T, C, axis, rows, cols, chunks, copies, t,
                     moduli, data)


def save_package(package: HEPackage, path) -> None:
    p = package
    _check(p.data.shape == (p.num_limbs, p.num_objects, p.num_components, p.ring_dim),
           "data shape does not match the package counts")
    flags = FLAG_NTT | (FLAG_COPY_PACKED if p.copies > 1 else 0)
    header = HEADER.pack(MAGIC, VERSION, HEADER.size, int(p.kind), flags, p.ring_dim,
                         p.num_limbs, p.num_objects, p.num_components, p.axis_width_bits,
                         p.matrix_rows, p.matrix_cols, p.chunks_per_column, p.copies,
                         p.plain_modulus, HEADER.size + 8 * p.num_limbs)
    with Path(path).open("wb") as f:
        f.write(header)
        f.write(np.asarray(p.moduli, dtype="<u8").tobytes())
        f.write(np.ascontiguousarray(p.data, dtype="<u8").tobytes())


def reference_matmul(inputs: HEPackage, weights: HEPackage) -> np.ndarray:
    """Server kernel on raw packages, like ``hemm::reference_matmul``.

    Returns the result payload with shape ``(L, groups * chunks, 2, N)``. Uses
    Python integers for the 120-bit products, so it is meant for small checks.
    """
    _check(inputs.kind == PackageKind.INPUT_CIPHERTEXTS, "first argument must be inputs")
    _check(weights.kind == PackageKind.WEIGHT_PLAINTEXTS, "second argument must be weights")
    _check(inputs.matrix_cols == weights.matrix_rows, "inner dimensions differ")
    _check(np.array_equal(inputs.moduli, weights.moduli), "different RNS moduli")
    n, chunks, groups = inputs.matrix_cols, inputs.chunks_per_column, weights.output_groups
    L, N = inputs.num_limbs, inputs.ring_dim
    out = np.zeros((L, groups * chunks, 2, N), dtype=np.uint64)
    for l in range(L):
        q = int(inputs.moduli[l])
        x = inputs.data[l].astype(object).reshape(n, chunks, 2, N)
        w = weights.data[l, :, 0].astype(object).reshape(groups, n, N)
        for g in range(groups):
            acc = (x * w[g][:, None, None, :]).sum(axis=0) % q   # (chunks, 2, N)
            out[l, g * chunks:(g + 1) * chunks] = acc.astype(np.uint64)
    return out
