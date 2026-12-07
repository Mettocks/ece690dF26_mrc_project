"""HEMMServer: stored weight plaintexts times client ciphertexts, with OpenFHE EvalMult/EvalAdd.

The expected answers come from NumPy (X @ W) after the client decrypts, and
from the independent C++ reference_matmul kernel, which must agree with
OpenFHE's result word for word. Skipped unless _hemm is built.
"""

import numpy as np
import pytest

from src.HEMatMul import he_common
from src.HEMatMul.client.hemm_client import HEMMClient, HEParams
from src.HEMatMul.he_common import package_from_native, require_native
from src.HEMatMul.packing.packing import PackageKind, load_package
from src.HEMatMul.server.hemm_server import HEMMServer

pytestmark = pytest.mark.skipif(he_common._hemm is None, reason="_hemm not built")

SMALL = HEParams(ring_dim=1024, plain_modulus=65537, security="none")


@pytest.fixture(scope="module")
def client():
    return HEMMClient(SMALL)


@pytest.fixture
def server(client):
    return HEMMServer.from_client(client)


def random_pair(m, n, k, seed, bound=50):
    rng = np.random.default_rng(seed)
    return rng.integers(-bound, bound + 1, size=(m, n)), rng.integers(-bound, bound + 1, size=(n, k))


@pytest.mark.parametrize("m,n,k,copy_pack", [
    (1, 1, 1, False), (50, 7, 4, False), (1024, 3, 2, False),
    (2000, 6, 3, False),                     # 2 row chunks
    (50, 7, 45, True), (300, 4, 5, True),    # copy packing, partial last group
])
def test_multiply_matches_numpy(client, server, m, n, k, copy_pack):
    X, W = random_pair(m, n, k, seed=m * 31 + k)
    server.store_weights("w", W, copy_rows=m if copy_pack else 0)
    y_pkg = server.multiply("w", client.encrypt(X, copy_pack=copy_pack))
    assert y_pkg.kind == PackageKind.RESULT_CIPHERTEXTS
    assert y_pkg.num_objects == client.plan(m, n, k, copy_pack=copy_pack).result_ciphertexts
    np.testing.assert_array_equal(client.decrypt(y_pkg), X @ W)


def test_openfhe_result_equals_reference_kernel(client, server):
    """OpenFHE EvalMult/EvalAdd and the raw-package reference kernel give identical words."""
    X, W = random_pair(700, 5, 6, seed=1)
    x_pkg = client.encrypt(X)
    server.store_weights("w", W)
    y_openfhe = server.multiply("w", x_pkg)
    y_reference = package_from_native(require_native().reference_matmul(x_pkg, server.weight_package("w")))
    np.testing.assert_array_equal(np.asarray(y_openfhe.data), np.asarray(y_reference.data))


def test_stored_weights_are_reused(client, server):
    X1, W = random_pair(40, 3, 4, seed=2)
    X2, _ = random_pair(40, 3, 4, seed=3)
    server.store_weights("layer", W)
    for X in (X1, X2):
        np.testing.assert_array_equal(client.decrypt(server.multiply("layer", client.encrypt(X))), X @ W)


def test_several_named_weight_sets(client, server):
    X, W1 = random_pair(20, 4, 3, seed=4)
    _, W2 = random_pair(20, 4, 6, seed=5)
    server.store_weights("a", W1)
    info = server.store_weights("b", W2)
    assert server.names == ["a", "b"]
    assert (info.n, info.k, info.plaintexts, info.copies) == (4, 6, 24, 1)
    assert info.bytes == server.plaintext_bytes(4, 6)
    x_pkg = client.encrypt(X)
    np.testing.assert_array_equal(client.decrypt(server.multiply("a", x_pkg)), X @ W1)
    np.testing.assert_array_equal(client.decrypt(server.multiply("b", x_pkg)), X @ W2)
    server.remove_weights("a")
    with pytest.raises(KeyError):
        server.multiply("a", x_pkg)


def test_rejects_mismatched_operands(client, server):
    X, W = random_pair(30, 4, 3, seed=6)
    server.store_weights("w", W)
    with pytest.raises(ValueError, match="inner dimensions"):
        server.multiply("w", client.encrypt(X[:, :3]))
    with pytest.raises(ValueError, match="copy packed"):
        server.multiply("w", client.encrypt(X, copy_pack=True))
    server.store_weights("wc", W, copy_rows=30)
    with pytest.raises(ValueError, match="copy packed"):
        server.multiply("wc", client.encrypt(X))                    # input not copy packed
    with pytest.raises(ValueError, match="copy packed"):
        server.multiply("wc", client.encrypt(X[:20], copy_pack=True))  # different m
    with pytest.raises(ValueError):
        server.multiply("w", server.weight_package("w"))             # not an input package
    with pytest.raises(TypeError):
        server.store_weights("f", W.astype(float))
    with pytest.raises(ValueError):
        server.store_weights("big", np.array([[client.max_abs + 1]]))


def test_files_and_public_only_server(client, tmp_path):
    """Server built only from the exported public context, talking through package files."""
    X, W = random_pair(64, 5, 7, seed=7)
    client.export_public(tmp_path / "public")
    server = HEMMServer.from_public(tmp_path / "public")
    assert server.moduli == client.moduli and server.plain_modulus == client.plain_modulus
    server.store_weights("w", W)
    client.encrypt(X, path=tmp_path / "x.pkg")
    server.multiply("w", tmp_path / "x.pkg", path=tmp_path / "y.pkg")
    np.testing.assert_array_equal(client.decrypt(tmp_path / "y.pkg"), X @ W)
    server.weight_package("w", path=tmp_path / "w.pkg")
    assert load_package(tmp_path / "w.pkg").kind == PackageKind.WEIGHT_PLAINTEXTS


def test_save_and_load_weights(client, server, tmp_path):
    X, W = random_pair(30, 4, 40, seed=8)
    server.store_weights("plain", W)
    server.store_weights("copied", W, copy_rows=30)
    server.save_weights(tmp_path / "weights")

    fresh = HEMMServer.from_client(client)
    infos = fresh.load_weights(tmp_path / "weights")
    assert [i.name for i in infos] == ["plain", "copied"] and infos[1].copy_rows == 30
    np.testing.assert_array_equal(client.decrypt(fresh.multiply("plain", client.encrypt(X))), X @ W)
    np.testing.assert_array_equal(
        client.decrypt(fresh.multiply("copied", client.encrypt(X, copy_pack=True))), X @ W)

    other = HEMMServer.from_client(HEMMClient(HEParams(ring_dim=2048, security="none")))
    with pytest.raises(ValueError, match="different HE parameters"):
        other.load_weights(tmp_path / "weights")


def test_default_secure_parameters():
    client = HEMMClient()
    server = HEMMServer.from_client(client)
    X, W = random_pair(196, 8, 3, seed=9)
    server.store_weights("w", W, copy_rows=196)
    y = server.multiply("w", client.encrypt(X, copy_pack=True))
    np.testing.assert_array_equal(client.decrypt(y), X @ W)
