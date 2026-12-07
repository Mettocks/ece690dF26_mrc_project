# packing: im2col matrices to OpenFHE BFV-RNS packages

The packer turns an im2col input matrix $X'$ ($m \times n$) into encrypted column ciphertexts and the weight matrix $W'$ ($n \times k$) into encoded plaintexts (the rotation-free packing of Ye et al.). It then copies their RNS limbs into one contiguous, limb-major buffer that an accelerator can stream.

It is C++ on OpenFHE because OpenFHE's Python bindings do not expose a ciphertext's RNS limbs (`DCRTPoly` has no methods in `openfhe-python`). `packing.py` reads and writes the package files from Python.

| File | What it is |
|---|---|
| `include/he_package.hpp`, `src/he_package.cpp` | Layout, `HEPackage`, file I/O, `reference_matmul`. Standard library only, so an FPGA host can use it without OpenFHE. |
| `include/he_packer.hpp`, `src/he_packer.cpp` | `HEIm2colPacker`: encode/encrypt with OpenFHE, pack, unpack, decrypt. |
| `tests/test_he_packer.cpp` | Functional tests (see below). |
| `packing.py` | NumPy reader/writer and a Python `reference_matmul`. `package_buffers` / `package_from_bytes` give the same file format in memory, for sending over the network. Tested by `tests/test_he_packing.py` and `tests/test_protocol.py`. |

## Building

Install OpenFHE (tested with v1.6.1):

```sh
git clone --depth 1 --branch v1.6.1 https://github.com/openfheorg/openfhe-development.git
cd openfhe-development && mkdir build && cd build
cmake .. -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF
make -j && sudo make install            # or -DCMAKE_INSTALL_PREFIX=<prefix>
```

Then, from the repository root:

```sh
cmake -S src/HEMatMul/packing -B build/packing     # add -DOpenFHE_DIR=<prefix>/lib/OpenFHE if needed
cmake --build build/packing -j
build/packing/test_he_packer build/packing         # second argument: also write example packages
HE_PACKAGE_DIR=build/packing python -m pytest tests/test_he_packing.py
```

`-DHE_PACKING_IO_ONLY=ON` builds only `he_package` (no OpenFHE), for a host program that just reads packages and runs the kernel.

## Usage

```cpp
#include "he_packer.hpp"
using namespace hemm;

auto cc = make_bfv_context();                 // N = 16384, t = 65537, 128-bit, depth 1
auto keys = cc->KeyGen();
HEIm2colPacker packer(cc, keys.publicKey);    // axis_width_bits = 512 by default

HEPackage x = packer.pack_inputs(X, m, n);    // client: X row-major m x n, |x| < t/2
HEPackage w = packer.pack_weights(W, n, k);   // server: W row-major n x k
HEPackage y = reference_matmul(x, w);         // what the accelerator computes
auto Y = packer.decrypt_matrix(y, keys.secretKey);   // m x k, centered mod t
write_package(x, "conv.inputs.pkg");
```

`ContextConfig` sets the ring dimension, $t$, depth, scaling-modulus size and security level. With the defaults, OpenFHE chooses **two 60-bit limbs** ($L = 2$). That is fewer than the six limbs assumed in `misc/BFVRNS_ESTIMATION.md`, because ciphertext-plaintext products need only depth 1.

For small feature maps ($m \le N/2$), copy packing puts $\lfloor N/m \rfloor$ copies of each column in one ciphertext, so each product computes that many output channels:

```cpp
HEPackage x = packer.pack_inputs(X, m, n, /*copy_pack=*/true);
HEPackage w = packer.pack_weights(W, n, k, /*copy_rows=*/m);
```

The steps are also available separately: `encrypt_inputs` / `encode_weights` return OpenFHE objects, `pack_ciphertexts` / `pack_plaintexts` copy them into a package, and `unpack_ciphertexts` rebuilds `Ciphertext<DCRTPoly>` objects from an input or result package.

## Memory layout (v1)

A package holds $T$ objects with $C$ polynomials each ($C = 2$ for ciphertexts $(c_0, c_1)$, $C = 1$ for plaintexts), each with $L$ RNS limbs of $N$ coefficients. Words are stored limb-major:

```text
data[((limb * T + object) * C + component) * N + coeff]
```

```text
| limb 0                                  | limb 1                                  | ... L limbs
| c0 ct0 | c1 ct0 | c0 ct1 | c1 ct1 | ... | c0 ct0 | c1 ct0 | c0 ct1 | c1 ct1 | ... |
           (T objects per limb)
```

- Every coefficient is a residue modulo that limb's $q_l$, in OpenFHE's EVALUATION (NTT) order. Inputs, weights and results all stay in this form, so the server's work is a limbwise multiply-accumulate.
- A **tile** is `axis_width_bits / 64` consecutive words of one polynomial (512 bits = 8 words by default). `PackageLayout::tile_offset(limb, object, component, tile)` gives its first word. Tiles are not interleaved.
- Object order:

| Package | Matrix | Object index |
|---|---|---|
| inputs | $X'$, $m \times n$ | `column * chunks_per_column + chunk` |
| weights | $W'$, $n \times k$ | `output_group * n + kernel_index` |
| results | $Y$, $m \times k$ | `output_group * chunks_per_column + chunk` |

A chunk is up to $N$ consecutive rows ($\lceil m/N \rceil$ chunks per column, zero padded). Without copy packing, an output group is one output column. Each weight plaintext has its weight in every slot (or, with copy packing, the weight of output column `group * copies + s` in slots $[s m, (s+1) m)$).

The server computes, for every limb $l$, output group $g$, chunk $b$ and component $c$:

$$
\text{result}[l, g\cdot\text{chunks} + b, c] = \sum_{j=0}^{n-1} \text{input}[l, j\cdot\text{chunks} + b, c] \odot \text{weight}[l, g\cdot n + j] \pmod{q_l}
$$

`reference_matmul` (C++ and Python) is this loop on raw buffers. The products need up to 120 bits, so a wrapping 64-bit multiply is not enough.

## File format

All fields are little-endian `uint64` after an 8-byte magic, `HEPACKLM` (128-byte header, `struct.Struct("<8s15Q")` in Python):

| Offset | Field |
|---|---|
| 0 | magic `HEPACKLM` |
| 8 | version (1) |
| 16 | header bytes (128) |
| 24 | kind: 1 inputs, 2 weights, 3 results |
| 32 | flags: bit 0 NTT form (always set), bit 1 copy packed |
| 40 | $N$ |
| 48 | $L$ |
| 56 | $T$, objects |
| 64 | $C$, components |
| 72 | axis width in bits |
| 80 | matrix rows ($m$, or $n$ for weights) |
| 88 | matrix cols ($n$ for inputs, $k$ for weights and results) |
| 96 | chunks per column |
| 104 | copies |
| 112 | plaintext modulus $t$ |
| 120 | payload offset ($128 + 8L$) |

Then the $L$ moduli $q_0 \dots q_{L-1}$, then the payload in the layout above. The file is exactly `payload_offset + 8 * L * T * C * N` bytes. `load_package` in `packing.py` returns the payload as a `(L, T, C, N)` array.

## Tests

`test_he_packer` uses $N = 1024$ (not secure, for speed) plus one run at the default 128-bit parameters. It checks:

- layout offsets and tile offsets against the diagram above;
- every packed word equals the matching OpenFHE limb coefficient, and unpacking reproduces the ciphertexts exactly;
- inputs decrypt back to $X'$;
- for one-chunk, two-chunk ($m > N$), copy-packed and dense ($m = 1$) shapes, `reference_matmul` decrypts to $X'W' \bmod t$ and is word-for-word identical to OpenFHE's own `EvalMult` + `EvalAdd`;
- file round trips, truncated files, unreduced residues, mismatched pairs and out-of-range inputs are rejected.

## Differences from the PIPO-RECON (SEAL) packager

- OpenFHE instead of SEAL, and limb-major `[limb][object][component][coeff]` instead of object-major `[object][component][limb][coeff]`.
- Inputs are signed integers with $|x| < t/2$ (OpenFHE's packed encoding) instead of residues in $[0, t)$.
- Not ported yet: the scalar-weight package (one residue per weight per limb instead of $N$).
