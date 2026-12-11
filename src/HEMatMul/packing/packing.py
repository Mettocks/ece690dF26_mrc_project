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


def _parse_header(raw: bytes) -> tuple:
    """Validate a 128-byte header. Returns its fields and the total size in bytes."""
    _check(len(raw) >= HEADER.size, "too short for a package header")
    fields = HEADER.unpack(bytes(raw[:HEADER.size]))
    (magic, version, header_bytes, kind, flags, N, L, T, C, axis, rows, cols,
     chunks, copies, t, payload_offset) = fields
    _check(magic == MAGIC, "not an HEPACKLM package")
    _check(version == VERSION and header_bytes == HEADER.size, "unsupported package version")
    _check(kind in (1, 2, 3), "unknown package kind")
    _check(flags & FLAG_NTT and not flags & ~(FLAG_NTT | FLAG_COPY_PACKED), "unsupported flags")
    _check(bool(flags & FLAG_COPY_PACKED) == (copies > 1), "copy flag does not match copies")
    _check(min(N, L, T, C) > 0 and C == (1 if kind == 2 else 2), "invalid counts")
    _check(axis % 64 == 0 and axis > 0 and N % (axis // 64) == 0, "invalid axis width")
    _check(payload_offset == HEADER.size + 8 * L, "unexpected payload offset")
    return fields, payload_offset + 8 * L * T * C * N


def _from_fields(fields: tuple, moduli: np.ndarray, data: np.ndarray) -> HEPackage:
    (_, _, _, kind, _, N, L, T, C, axis, rows, cols, chunks, copies, t, _) = fields
    return HEPackage(PackageKind(kind), N, L, T, C, axis, rows, cols, chunks, copies, t,
                     moduli, data.reshape(L, T, C, N))


def load_package(path, mmap: bool = True) -> HEPackage:
    """Read a package file. With ``mmap`` the payload is a read-only memmap."""
    path = Path(path)
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
    fields, size = _parse_header(raw)
    _check(path.stat().st_size == size, "file size does not match header")
    N, L, T, C, payload_offset = fields[5], fields[6], fields[7], fields[8], fields[15]

    moduli = np.fromfile(path, dtype="<u8", count=L, offset=HEADER.size).astype(np.uint64)
    shape = (L, T, C, N)
    if mmap:
        data = np.memmap(path, mode="r", dtype="<u8", offset=payload_offset, shape=shape)
    else:
        data = np.fromfile(path, dtype="<u8", count=L * T * C * N, offset=payload_offset)
    return _from_fields(fields, moduli, data)


def package_buffers(package: HEPackage) -> list:
    """The package in file format as a list of buffers: header, moduli, payload.

    Concatenated, they are byte-for-byte what ``save_package`` writes. The
    payload buffer is a view of ``package.data`` when it is already contiguous
    little-endian uint64, so large packages are not copied before sending.
    """
    p = package
    _check(p.data.shape == (p.num_limbs, p.num_objects, p.num_components, p.ring_dim),
           "data shape does not match the package counts")
    flags = FLAG_NTT | (FLAG_COPY_PACKED if p.copies > 1 else 0)
    header = HEADER.pack(MAGIC, VERSION, HEADER.size, int(p.kind), flags, p.ring_dim,
                         p.num_limbs, p.num_objects, p.num_components, p.axis_width_bits,
                         p.matrix_rows, p.matrix_cols, p.chunks_per_column, p.copies,
                         p.plain_modulus, HEADER.size + 8 * p.num_limbs)
    moduli = np.asarray(p.moduli, dtype="<u8").tobytes()
    payload = np.ascontiguousarray(p.data, dtype="<u8")
    return [header, moduli, memoryview(payload).cast("B")]


def package_nbytes(package: HEPackage) -> int:
    """Size of the package in file format."""
    p = package
    return HEADER.size + 8 * p.num_limbs * (1 + p.num_objects * p.num_components * p.ring_dim)


def package_from_bytes(buffer) -> HEPackage:
    """Parse a package from bytes in file format (no copy of the payload).

    The returned ``data`` is a view of ``buffer``; it is writable only when the
    buffer is (for example a ``bytearray``).
    """
    view = memoryview(buffer).cast("B")
    fields, size = _parse_header(view)
    _check(len(view) == size, "buffer size does not match header")
    L, payload_offset = fields[6], fields[15]
    moduli = np.frombuffer(view, dtype="<u8", count=L, offset=HEADER.size).astype(np.uint64)
    data = np.frombuffer(view, dtype="<u8", offset=payload_offset)
    return _from_fields(fields, moduli, data)


def save_package(package: HEPackage, path) -> None:
    with Path(path).open("wb") as f:
        for part in package_buffers(package):
            f.write(part)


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
