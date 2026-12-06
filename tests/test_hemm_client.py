"""HEMMClient: encrypt/decrypt round trips and a full X W product on packages.

Skipped unless the native module is built (see src/HEMatMul/README.md).
Most tests use N = 1024 with no security level, for speed.
"""

import numpy as np
import pytest

from src.HEMatMul.client import hemm_client
from src.HEMatMul.client.hemm_client import HEMMClient, HEParams, package_from_native
from src.HEMatMul.packing.packing import PackageKind, load_package

pytestmark = pytest.mark.skipif(hemm_client._hemm is None, reason="_hemm not built")

SMALL = HEParams(ring_dim=1024, plain_modulus=65537, security="none")


@pytest.fixture(scope="module")
def client():
    return HEMMClient(SMALL)


def server_product(client, x_pkg, W, copy_rows=0):
    """What a server does: encode W with the client's public context, multiply."""
    native = hemm_client.require_native()
    packer = native.Packer(client.context, client.public_key, SMALL.axis_width_bits)
    w_pkg = package_from_native(packer.pack_weights(np.asarray(W, dtype=np.int64), copy_rows))
    return package_from_native(native.reference_matmul(x_pkg, w_pkg))


def centered(Y, t):
    return (Y + t // 2) % t - t // 2


def test_parameters(client):
    assert client.ring_dim == 1024 and client.plain_modulus == 65537
    assert client.max_abs == 32768 and len(client.moduli) >= 1


@pytest.mark.parametrize("m,n", [(1, 1), (37, 5), (1024, 3), (2500, 2)])  # 2500 rows -> 3 chunks
def test_encrypt_decrypt_round_trip(client, m, n):
    X = np.random.default_rng(m).integers(-client.max_abs, client.max_abs + 1, size=(m, n))
    pkg = client.encrypt(X)
    assert pkg.kind == PackageKind.INPUT_CIPHERTEXTS
    assert pkg.data.shape == (len(client.moduli), n * -(-m // 1024), 2, 1024)
    np.testing.assert_array_equal(client.decrypt(pkg), X)


@pytest.mark.parametrize("m,n,k,copy_pack", [(50, 7, 4, False), (2000, 6, 3, False),
                                             (50, 7, 45, True), (300, 4, 5, True)])
def test_matmul_through_packages(client, m, n, k, copy_pack):
    rng = np.random.default_rng(m + k)
    X = rng.integers(-50, 51, size=(m, n))
    W = rng.integers(-50, 51, size=(n, k))
    x_pkg = client.encrypt(X, copy_pack=copy_pack)
    plan = client.plan(m, n, k, copy_pack=copy_pack)
    assert x_pkg.num_objects == plan.input_ciphertexts and x_pkg.copies == plan.copies
    y_pkg = server_product(client, x_pkg, W, copy_rows=m if copy_pack else 0)
    assert y_pkg.kind == PackageKind.RESULT_CIPHERTEXTS and y_pkg.num_objects == plan.result_ciphertexts
    np.testing.assert_array_equal(client.decrypt(y_pkg), X @ W)


def test_product_wraps_mod_t(client):
    X = np.full((4, 2), 30000)
    W = np.full((2, 1), 3)
    Y = client.decrypt(server_product(client, client.encrypt(X), W))
    np.testing.assert_array_equal(Y, centered(X @ W, client.plain_modulus))


def test_plan_auto_copy_packing(client):
    assert client.plan(1000, 3, 8).copies == 1          # m > N / 2
    p = client.plan(100, 3, 25)
    assert p.copy_pack and p.copies == 10 and p.result_ciphertexts == 3


def test_rejects_bad_inputs(client):
    with pytest.raises(ValueError):
        client.encrypt(np.array([[client.max_abs + 1]]))
    with pytest.raises(TypeError):
        client.encrypt(np.ones((2, 2)))                 # floats must be quantized first
    with pytest.raises(ValueError):
        client.encrypt(np.ones(4, dtype=np.int64))      # not 2-D


def test_save_load_and_files(client, tmp_path):
    X = np.arange(-30, 30).reshape(20, 3)
    path = tmp_path / "x.pkg"
    client.encrypt(X, path=path)
    client.save(tmp_path / "keys")
    assert (tmp_path / "keys" / "secret_key.bin").stat().st_mode & 0o077 == 0

    restored = HEMMClient.load(tmp_path / "keys")
    np.testing.assert_array_equal(restored.decrypt(path), X)
    np.testing.assert_array_equal(restored.decrypt(load_package(path)), X)


def test_export_public_has_no_secret(client, tmp_path):
    client.export_public(tmp_path / "pub")
    assert not (tmp_path / "pub" / "secret_key.bin").exists()
    assert (tmp_path / "pub" / "public_key.bin").exists()


def test_other_context_is_rejected(client):
    other = HEMMClient(HEParams(ring_dim=2048, plain_modulus=65537, security="none"))
    with pytest.raises(ValueError):
        other.decrypt(client.encrypt(np.ones((3, 2), dtype=np.int64)))


def test_default_secure_parameters():
    secure = HEMMClient()
    assert secure.ring_dim == 16384 and len(secure.moduli) == 2
    X = np.random.default_rng(0).integers(-100, 101, size=(300, 2))
    np.testing.assert_array_equal(secure.decrypt(secure.encrypt(X)), X)
