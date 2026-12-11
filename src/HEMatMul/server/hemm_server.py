"""Server side of the HE matrix multiplication: stored weights times encrypted inputs.

The server never sees the secret key. It loads the client's public context
(``HEMMClient.export_public``), encodes each weight matrix W (n x k) once as
BFV plaintexts and keeps them in memory, then answers requests: given the
client's packed ciphertexts of X (m x n) it returns the packed ciphertexts of
Y = X W (m x k), computed with OpenFHE ``EvalMult(ciphertext, plaintext)`` and
``EvalAdd`` (no acceleration; see packing/src/he_server.cpp).

Like the client, it only knows integer matrices and packages. Weight sets are
stored under any string key the caller picks (a layer name, for example); what
the matrices mean and how they were quantized is the caller's business.

    server = HEMMServer.from_public("keys_public/")
    server.store_weights("layer3", W)                   # n x k integers, |w| < t/2
    y_pkg = server.multiply("layer3", x_pkg)            # HEPackage (or path) in, HEPackage out

Memory: each plaintext is N * L * 8 bytes (256 KiB at N = 16384, L = 2) and a
weight set holds n * ceil(k / copies) of them, because every weight is
broadcast across a whole plaintext. Check ``plaintext_bytes(...)`` before
storing large layers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.HEMatMul.he_common import (
    CONTEXT_FILE, PARAMS_FILE, PUBLIC_KEY_FILE, HEParams, package_from_native, require_native,
)
from src.HEMatMul.packing.packing import HEPackage, PackageKind, load_package, save_package

WEIGHTS_INDEX = "weights.json"


@dataclass(frozen=True)
class WeightInfo:
    name: str
    n: int
    k: int
    copy_rows: int      # m of the copy-packed input these plaintexts expect (0 = none)
    copies: int         # output columns per plaintext
    plaintexts: int
    bytes: int          # in-memory size of the encoded plaintexts (approximate)


class HEMMServer:
    """Holds encoded weight plaintexts and multiplies them into client ciphertexts."""

    def __init__(self, params: HEParams, context, public_key):
        native = require_native()
        self.params = params
        self.context = context
        self._packer = native.Packer(context, public_key, params.axis_width_bits)
        self._weights: dict[str, tuple[object, np.ndarray]] = {}  # name -> (WeightPlaintexts, W)

    @classmethod
    def from_public(cls, directory) -> "HEMMServer":
        """Load the context and public key written by HEMMClient.export_public."""
        native = require_native()
        directory = Path(directory)
        params = HEParams(**json.loads((directory / PARAMS_FILE).read_text()))
        context = native.Context.load(str(directory / CONTEXT_FILE))
        public_key = native.PublicKey.load(str(directory / PUBLIC_KEY_FILE))
        return cls(params, context, public_key)

    @classmethod
    def from_client(cls, client) -> "HEMMServer":
        """Share a client's context in the same process (tests, single-machine runs)."""
        return cls(client.params, client.context, client.public_key)

    # ---- Parameters -------------------------------------------------------------

    @property
    def ring_dim(self) -> int:
        return self._packer.ring_dim

    @property
    def plain_modulus(self) -> int:
        return self._packer.plain_modulus

    @property
    def moduli(self) -> list[int]:
        return list(self._packer.moduli)

    def plaintext_bytes(self, n: int, k: int, copy_rows: int = 0) -> int:
        """Approximate memory for encoding an n x k weight matrix."""
        copies = require_native().copy_count(copy_rows, self.ring_dim) if copy_rows else 1
        return n * -(-k // copies) * self.ring_dim * len(self.moduli) * 8

    # ---- Weights ------------------------------------------------------------------

    def store_weights(self, name: str, W, copy_rows: int = 0) -> WeightInfo:
        """Encode W (n x k integers, |w| < t/2) and keep the plaintexts under ``name``.

        copy_rows: m of the inputs this weight set will multiply, when the client
        encrypts them with copy packing (m <= N/2); 0 for ordinary inputs.
        Replaces any weight set already stored under ``name``.
        """
        W = np.asarray(W)
        if W.ndim != 2 or not np.issubdtype(W.dtype, np.integer):
            raise TypeError("W must be a 2-D integer matrix; quantize before encoding")
        W = np.ascontiguousarray(W, dtype=np.int64)
        encoded = require_native().WeightPlaintexts(self._packer, W, copy_rows)
        self._weights[name] = (encoded, W)
        return self.info(name)

    def remove_weights(self, name: str):
        del self._weights[name]

    @property
    def names(self) -> list[str]:
        return list(self._weights)

    def info(self, name: str) -> WeightInfo:
        encoded, _ = self._get(name)
        return WeightInfo(name, encoded.n, encoded.k, encoded.copy_rows, encoded.copies,
                          encoded.num_plaintexts,
                          encoded.num_plaintexts * self.ring_dim * len(self.moduli) * 8)

    def weight_package(self, name: str, path=None) -> HEPackage:
        """The stored plaintexts in the limb-major package layout (e.g. for an accelerator)."""
        package = package_from_native(self._get(name)[0].package(self._packer))
        if path is not None:
            save_package(package, path)
        return package

    def _get(self, name: str):
        try:
            return self._weights[name]
        except KeyError:
            raise KeyError(f"no weights stored under {name!r}; have {self.names}") from None

    # ---- Multiply -----------------------------------------------------------------

    def multiply(self, name: str, inputs, path=None) -> HEPackage:
        """Y = X W for the client's input package (or a path to one) and stored weights ``name``.

        Returns a result package (m x k, encrypted under the client's key) and
        optionally writes it to ``path``.
        """
        if isinstance(inputs, (str, Path)):
            inputs = load_package(inputs)
        if inputs.kind != PackageKind.INPUT_CIPHERTEXTS:
            raise ValueError("expected an input ciphertext package from the client")
        encoded, _ = self._get(name)
        result = package_from_native(
            require_native().evaluate_matmul(self.context, self._packer, inputs, encoded))
        if path is not None:
            save_package(result, path)
        return result

    # ---- Persistence ----------------------------------------------------------------

    def save_weights(self, directory) -> Path:
        """Write every stored W (int64 .npy) and its copy_rows; plaintexts are re-encoded on load.

        Encoding is cheap and deterministic, and the raw matrices are far smaller
        than the plaintexts, so the integer matrices are what gets stored.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        index = {}
        for i, (name, (encoded, W)) in enumerate(self._weights.items()):
            file = f"w{i:04d}.npy"
            np.save(directory / file, W)
            index[name] = {"file": file, "copy_rows": encoded.copy_rows}
        (directory / WEIGHTS_INDEX).write_text(json.dumps(
            {"params": asdict(self.params), "weights": index}, indent=2) + "\n")
        return directory

    def load_weights(self, directory) -> list[WeightInfo]:
        """Encode and store every weight set written by save_weights."""
        directory = Path(directory)
        saved = json.loads((directory / WEIGHTS_INDEX).read_text())
        if HEParams(**saved["params"]) != self.params:
            raise ValueError("weights were saved for different HE parameters")
        return [self.store_weights(name, np.load(directory / entry["file"]), entry["copy_rows"])
                for name, entry in saved["weights"].items()]
