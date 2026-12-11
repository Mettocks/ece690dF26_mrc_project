"""Ciphertext and HE-operation counts for the im2col packing in src/HEMatMul.

The packer (Ye et al.'s rotation-free packing, ``he_packer.cpp``) works on one
conv layer as Y = X' W' with X' of shape [M, K] and W' of shape [K, C]:

* the client encrypts every column k of X' into ``chunks = ceil(M / N)``
  ciphertexts; with copy packing (M <= N/2) each ciphertext holds
  ``copies = floor(N / M)`` copies of that column;
* the server encodes, for every row k of W' and every output group g of
  ``copies`` filters, one plaintext W'[k, g*copies:(g+1)*copies] and does one
  ciphertext x plaintext multiplication per (k, g) and chunk;
* the result has one ciphertext per output group and chunk.

So the unit the client pays for is a *row* k of W' (one kernel tap of one input
channel, across all filters), and the unit the server pays for is a *tile*
(row k, output group g). Zero rows need no client ciphertext, zero tiles need
no multiplication, and an output group whose tiles are all zero needs no
result ciphertext. These are the counts this module reports; they match
``HEMMClient.plan`` for dense layers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from src.model.im2col import matrix_shape
from src.model.model import INPUT_SHAPE, conv_layers

RING_DIM = 16384


def copy_count(m: int, ring_dim: int = RING_DIM) -> int:
    """Copies of a column per ciphertext; same rule as hemm::copy_count."""
    return ring_dim // m if 0 < m <= ring_dim // 2 else 1


@dataclass(frozen=True)
class LayerPacking:
    """How one conv layer's im2col product maps onto ciphertexts."""
    name: str
    m: int          # rows of X' (output pixels)
    k: int          # columns of X' = rows of W' (C_in * kh * kw)
    c: int          # columns of W' (output channels)
    copies: int     # output channels per plaintext / result ciphertext
    chunks: int     # ciphertexts per column of X'

    @property
    def groups(self) -> int:
        return -(-self.c // self.copies)


def conv_packings(model: nn.Module, input_shape=INPUT_SHAPE, ring_dim: int = RING_DIM,
                  copy_pack: bool = True) -> list[LayerPacking]:
    """LayerPacking of every Conv2d, in forward order, for one input of input_shape."""
    input_shape = (1, *tuple(input_shape)[1:])
    packings = []
    for name, conv, in_shape, _ in conv_layers(model, input_shape):
        m, k, c = matrix_shape(conv, in_shape)
        copies = copy_count(m, ring_dim) if copy_pack else 1
        packings.append(LayerPacking(name, m, k, c, copies, -(-m // ring_dim)))
    return packings


def tile_nonzero(nonzero: torch.Tensor, copies: int) -> torch.Tensor:
    """(G, K) bool: is tile (output group g, row k) nonzero?

    ``nonzero`` is (C, K): output channel x im2col row, i.e. the transpose of W'.
    """
    c, k = nonzero.shape
    groups = -(-c // copies)
    padded = nonzero.new_zeros((groups * copies, k))
    padded[:c] = nonzero
    return padded.view(groups, copies, k).any(dim=1)


def layer_cost(nonzero: torch.Tensor, packing: LayerPacking) -> dict:
    """Counts for one layer from its (C, K) nonzero pattern."""
    nonzero = nonzero.bool()
    if tuple(nonzero.shape) != (packing.c, packing.k):
        raise ValueError(f"{packing.name}: pattern {tuple(nonzero.shape)} does not match "
                         f"(C, K) = ({packing.c}, {packing.k})")
    tiles = tile_nonzero(nonzero, packing.copies)
    rows_kept = int(nonzero.any(dim=0).sum())
    tiles_kept = int(tiles.sum())
    groups_kept = int(tiles.any(dim=1).sum())
    ch = packing.chunks
    return {
        "name": packing.name, "M": packing.m, "K": packing.k, "C": packing.c,
        "copies": packing.copies, "chunks": ch,
        "weights": nonzero.numel(), "weights_kept": int(nonzero.sum()),
        "rows_kept": rows_kept, "tiles": tiles.numel(), "tiles_kept": tiles_kept,
        "dense_input_cts": packing.k * ch, "input_cts": rows_kept * ch,
        "dense_ct_pt_mults": tiles.numel() * ch, "ct_pt_mults": tiles_kept * ch,
        "dense_result_cts": packing.groups * ch, "result_cts": groups_kept * ch,
    }


def conv_nonzero(conv: nn.Conv2d) -> torch.Tensor:
    """(C_out, C_in*kh*kw) nonzero pattern of a conv's weights (= W'.T != 0)."""
    return conv.weight.detach().reshape(conv.out_channels, -1) != 0


def model_cost(model: nn.Module, input_shape=INPUT_SHAPE, ring_dim: int = RING_DIM,
               copy_pack: bool = True, skip_zeros: bool = True) -> list[dict]:
    """layer_cost of every conv. skip_zeros=False counts every weight as nonzero.

    Works for masked models (zeros skipped) and for channel-pruned, compacted
    models (smaller K and C), so both kinds of pruning compare directly.
    """
    convs = dict(model.named_modules())
    costs = []
    for packing in conv_packings(model, input_shape, ring_dim, copy_pack):
        nonzero = conv_nonzero(convs[packing.name])
        if not skip_zeros:
            nonzero = torch.ones_like(nonzero)
        costs.append(layer_cost(nonzero, packing))
    return costs


COUNT_KEYS = ("weights", "weights_kept", "dense_input_cts", "input_cts", "dense_ct_pt_mults",
              "ct_pt_mults", "dense_result_cts", "result_cts")


def totals(costs: list[dict]) -> dict:
    """Sum the count columns of a list of layer costs."""
    return {key: sum(c[key] for c in costs) for key in COUNT_KEYS}
