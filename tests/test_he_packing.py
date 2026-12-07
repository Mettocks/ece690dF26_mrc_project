"""Python reader for the C++ HE packer's limb-major package files.

The cross-check against real OpenFHE packages runs when HE_PACKAGE_DIR points
at the folder written by `test_he_packer <dir>` (see src/HEMatMul/packing/README.md).
"""

import os
from pathlib import Path

import numpy as np
import pytest

from src.HEMatMul.packing.packing import (HEPackage, PackageKind, load_package,
                                          reference_matmul, save_package)


def synthetic(kind=PackageKind.INPUT_CIPHERTEXTS, L=3, T=9, N=64, rows=40, cols=9):
    C = 1 if kind == PackageKind.WEIGHT_PLAINTEXTS else 2
    moduli = np.array([97, 193, 257][:L], dtype=np.uint64)
    rng = np.random.default_rng(0)
    data = np.stack([rng.integers(0, int(q), size=(T, C, N), dtype=np.uint64) for q in moduli])
    return HEPackage(kind, N, L, T, C, 512, rows, cols, 1, 1, 65537, moduli, data)


def test_round_trip_and_layout(tmp_path):
    pkg = synthetic()
    path = tmp_path / "x.pkg"
    save_package(pkg, path)
    back = load_package(path)
    assert back.data.shape == (3, 9, 2, 64)
    assert np.array_equal(back.data, pkg.data) and np.array_equal(back.moduli, pkg.moduli)
    assert (back.matrix_rows, back.matrix_cols, back.copies) == (40, 9, 1)

    # Limb-major: limb 0 holds (c0, c1) of every column, then limb 1, ...
    flat = back.flat()
    assert back.offset(0, 1, 0) == 2 * 64
    assert back.offset(1, 0, 0) == 9 * 2 * 64
    assert np.array_equal(flat[back.offset(2, 4, 1):back.offset(2, 4, 1) + 64], pkg.data[2, 4, 1])
    # 512-bit tiles are 8 consecutive words of one polynomial.
    assert back.words_per_tile == 8 and back.tiles_per_poly == 8
    assert np.array_equal(back.tile(1, 3, 0, 2), pkg.data[1, 3, 0, 16:24])


def test_rejects_bad_files(tmp_path):
    path = tmp_path / "x.pkg"
    save_package(synthetic(), path)
    raw = path.read_bytes()
    path.write_bytes(raw[:-8])
    with pytest.raises(ValueError, match="file size"):
        load_package(path)
    path.write_bytes(b"NOTAPACK" + raw[8:])
    with pytest.raises(ValueError, match="HEPACKLM"):
        load_package(path)


def test_reference_matmul_small():
    x = synthetic(T=4, cols=4)
    w = synthetic(PackageKind.WEIGHT_PLAINTEXTS, T=8, rows=4, cols=2)
    out = reference_matmul(x, w)
    assert out.shape == (3, 2, 2, 64)
    for l, q in enumerate(int(m) for m in x.moduli):
        expect = sum(x.data[l, j, 1].astype(object) * w.data[l, 4 + j, 0].astype(object)
                     for j in range(4)) % q
        assert np.array_equal(out[l, 1, 1], expect.astype(np.uint64))


PKG_DIR = os.environ.get("HE_PACKAGE_DIR")


@pytest.mark.skipif(not PKG_DIR, reason="set HE_PACKAGE_DIR to the C++ test's output folder")
@pytest.mark.parametrize("tag", ["small", "copy"])
def test_cpp_packages(tag):
    d = Path(PKG_DIR)
    x = load_package(d / f"{tag}.inputs.pkg")
    w = load_package(d / f"{tag}.weights.pkg")
    y = load_package(d / f"{tag}.result.pkg")
    assert x.kind == PackageKind.INPUT_CIPHERTEXTS and w.kind == PackageKind.WEIGHT_PLAINTEXTS
    assert x.num_objects == x.matrix_cols * x.chunks_per_column
    assert all(int(x.data[l].max()) < int(q) for l, q in enumerate(x.moduli))
    assert np.array_equal(reference_matmul(x, w), np.asarray(y.data))
