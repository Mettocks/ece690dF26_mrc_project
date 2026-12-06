"""Client side of the HE matrix multiplication: keys, encryption, decryption.

The client owns the BFV-RNS secret key. It encrypts the left operand X
(m x n) of Y = X W, ships the packed ciphertexts to the server, and decrypts
the packed result Y (m x k) that comes back.

This module only deals in integer matrices and HE packages. It knows nothing
about neural networks: turning a layer into a matrix (im2col), quantizing
activations to integers, and putting the decrypted result back into a
feature map are the caller's job. The only requirement on matrices is that
every entry, including every entry of the true product X W, satisfies
|v| < t/2 (``client.max_abs``); results are returned as centered residues
mod t, so a product outside that range wraps around silently.

Typical flow::

    client = HEMMClient()                    # new context + keys (or HEMMClient.load(dir))
    client.export_public("keys/")            # context + public key for the server
    x_pkg = client.encrypt(X)                # HEPackage (see packing/packing.py)
    ... server computes y_pkg = X W on packages ...
    Y = client.decrypt(y_pkg)                # int64 m x k

Requires the compiled ``_hemm`` module; see src/HEMatMul/README.md for the build.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.HEMatMul.packing.packing import HEPackage, PackageKind, load_package, save_package

try:
    from src.HEMatMul import _hemm
except ImportError as error:  # Not built yet.
    _hemm = None
    _IMPORT_ERROR = error

CONTEXT_FILE = "context.bin"
PUBLIC_KEY_FILE = "public_key.bin"
SECRET_KEY_FILE = "secret_key.bin"
PARAMS_FILE = "params.json"


def require_native():
    """Return the compiled _hemm module, or explain how to build it."""
    if _hemm is None:
        raise ImportError("src.HEMatMul._hemm is not built; see src/HEMatMul/README.md "
                          f"(Building). Original error: {_IMPORT_ERROR}")
    return _hemm


def package_from_native(fields: dict) -> HEPackage:
    """Build a packing.HEPackage from the dict the native module returns."""
    return HEPackage(**{**fields, "kind": PackageKind(fields["kind"])})


@dataclass(frozen=True)
class HEParams:
    """BFV-RNS parameters shared by client and server.

    plain_modulus must be prime and = 1 mod 2 * ring_dim (batching).
    security "none" is for tests with small ring_dim only.
    """
    ring_dim: int = 16384
    plain_modulus: int = 65537
    multiplicative_depth: int = 1
    scaling_mod_size: int = 60
    security: str = "128_classic"
    axis_width_bits: int = 512

    def make_context(self):
        return require_native().Context.create(
            self.ring_dim, self.plain_modulus, self.multiplicative_depth,
            self.scaling_mod_size, self.security)


@dataclass(frozen=True)
class PackingPlan:
    """How an m x n by n x k product maps onto ciphertexts."""
    m: int
    n: int
    k: int | None
    copy_pack: bool
    copies: int               # output columns computed per result ciphertext
    chunks_per_column: int    # ciphertexts per column of X (ceil(m / N))
    input_ciphertexts: int    # n * chunks
    result_ciphertexts: int | None  # ceil(k / copies) * chunks


class HEMMClient:
    """Holds the crypto context and key pair; encrypts X and decrypts packages."""

    def __init__(self, params: HEParams = HEParams(), *, _context=None, _keys=None):
        native = require_native()
        self.params = params
        self.context = _context if _context is not None else params.make_context()
        self.public_key, self.secret_key = _keys if _keys is not None else self.context.keygen()
        self._packer = native.Packer(self.context, self.public_key, params.axis_width_bits)

    # ---- Parameters ----------------------------------------------------------

    @property
    def ring_dim(self) -> int:
        return self._packer.ring_dim

    @property
    def plain_modulus(self) -> int:
        return self._packer.plain_modulus

    @property
    def moduli(self) -> list[int]:
        return list(self._packer.moduli)

    @property
    def max_abs(self) -> int:
        """Largest |value| an input entry or a product entry may have."""
        return (self.plain_modulus - 1) // 2

    def plan(self, m: int, n: int, k: int | None = None, copy_pack: bool | None = None) -> PackingPlan:
        """Ciphertext counts for X (m x n) times W (n x k).

        copy_pack=None picks copy packing whenever it helps (m <= N / 2).
        """
        copies = require_native().copy_count(m, self.ring_dim)
        if copy_pack is None:
            copy_pack = copies > 1
        if not copy_pack:
            copies = 1
        chunks = -(-m // self.ring_dim)
        results = None if k is None else -(-k // copies) * chunks
        return PackingPlan(m, n, k, copy_pack, copies, chunks, n * chunks, results)

    # ---- Encrypt / decrypt ---------------------------------------------------

    def _as_matrix(self, X) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f"expected a 2-D matrix, got shape {X.shape}")
        if not np.issubdtype(X.dtype, np.integer):
            raise TypeError("HE matrices must be integers; quantize before encrypting")
        if X.size and np.abs(X.astype(np.int64)).max() > self.max_abs:
            raise ValueError(f"entries must satisfy |x| <= {self.max_abs} (t = {self.plain_modulus})")
        return np.ascontiguousarray(X, dtype=np.int64)

    def encrypt(self, X, copy_pack: bool = False, path=None) -> HEPackage:
        """Encrypt the columns of X (m x n integers) into an input package.

        With copy_pack (only useful when m <= N/2) each ciphertext holds
        floor(N/m) copies of a column; the server must then pack its weights
        with copy_rows = m. Optionally also writes the package to ``path``.
        """
        package = package_from_native(self._packer.pack_inputs(self._as_matrix(X), copy_pack))
        if path is not None:
            save_package(package, path)
        return package

    def decrypt(self, package) -> np.ndarray:
        """Decrypt an input or result package (or a path to one) to an int64 matrix.

        Results come back as Y = X W mod t with entries in (-t/2, t/2).
        """
        if isinstance(package, (str, Path)):
            package = load_package(package)
        if package.kind == PackageKind.WEIGHT_PLAINTEXTS:
            raise ValueError("weight packages are not encrypted")
        if package.plain_modulus != self.plain_modulus or \
                list(map(int, package.moduli)) != self.moduli:
            raise ValueError("package was made with a different crypto context")
        return self._packer.decrypt(package, self.secret_key)

    # ---- Persistence ---------------------------------------------------------

    def export_public(self, directory) -> Path:
        """Write what the server needs (context, public key, params); no secret key."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.context.save(str(directory / CONTEXT_FILE))
        self.public_key.save(str(directory / PUBLIC_KEY_FILE))
        (directory / PARAMS_FILE).write_text(json.dumps(asdict(self.params), indent=2) + "\n")
        return directory

    def save(self, directory) -> Path:
        """export_public plus the secret key. Keep this directory private."""
        directory = self.export_public(directory)
        path = directory / SECRET_KEY_FILE
        self.secret_key.save(str(path))
        path.chmod(0o600)
        return directory

    @classmethod
    def load(cls, directory) -> "HEMMClient":
        """Restore a client written by save()."""
        native = require_native()
        directory = Path(directory)
        params = HEParams(**json.loads((directory / PARAMS_FILE).read_text()))
        context = native.Context.load(str(directory / CONTEXT_FILE))
        keys = (native.PublicKey.load(str(directory / PUBLIC_KEY_FILE)),
                native.SecretKey.load(str(directory / SECRET_KEY_FILE)))
        return cls(params, _context=context, _keys=keys)
