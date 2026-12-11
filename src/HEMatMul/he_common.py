"""Pieces shared by the HE matmul client and server.

BFV-RNS parameters, the file names of an exported context, and access to the
compiled ``_hemm`` module (built from src/HEMatMul/bindings; see the README).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.HEMatMul.packing.packing import HEPackage, PackageKind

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
