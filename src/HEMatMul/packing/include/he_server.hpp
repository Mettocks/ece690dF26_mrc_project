/***
 * he_matmul server: Y = X' W' on packages with plain OpenFHE calls.
 *
 * The server keeps W' (n x k) as encoded BFV plaintexts (WeightPlaintexts)
 * and multiplies them into the client's packed input ciphertexts with
 * EvalMult(ciphertext, plaintext) and EvalAdd, one output group and row
 * chunk at a time:
 *
 *   result[g, b] = sum_j  input[j, b] * weight[g, j]
 *
 * No acceleration: this is the OpenFHE baseline that reference_matmul (and
 * an accelerator) must match word for word.
 */
#ifndef HE_SERVER_HPP
#define HE_SERVER_HPP

#include "he_packer.hpp"

#include <cstdint>
#include <vector>

namespace hemm {

// Encoded W' (n x k), ready to multiply. With copy packing (copy_rows = m of
// the input, m <= N/2) each plaintext carries `copies` output columns.
struct WeightPlaintexts {
    std::uint64_t n = 0;          // rows of W' (= columns of X')
    std::uint64_t k = 0;          // columns of W' (output columns)
    std::uint64_t copy_rows = 0;  // 0 = no copy packing
    std::uint64_t copies = 1;
    std::vector<Plaintext> plaintexts;  // object order: output_group * n + j

    std::uint64_t output_groups() const { return (k + copies - 1) / copies; }
};

// Encode W (row-major n x k) with the packer's context.
WeightPlaintexts encode_weight_plaintexts(const HEIm2colPacker &packer, const std::vector<std::int64_t> &W,
                                          std::uint64_t n, std::uint64_t k, std::uint64_t copy_rows = 0);

// Copy the plaintexts into a weight package (for an accelerator or a file).
HEPackage pack_weight_plaintexts(const HEIm2colPacker &packer, const WeightPlaintexts &weights);

// Throws std::invalid_argument if an input package cannot be multiplied by weights.
void check_matmul_operands(const HEPackage &inputs, const WeightPlaintexts &weights);

// Ciphertext-level product. cts are the unpacked input ciphertexts (object
// order column * chunks + chunk); returns result ciphertexts in object order
// output_group * chunks + chunk.
std::vector<Ciphertext<DCRTPoly>> evaluate_matmul(const CryptoContext<DCRTPoly> &cc,
                                                  const std::vector<Ciphertext<DCRTPoly>> &cts,
                                                  std::uint64_t chunks, const WeightPlaintexts &weights);

// Package-level product: unpack the inputs, evaluate_matmul, pack the results.
HEPackage evaluate_matmul(const CryptoContext<DCRTPoly> &cc, const HEIm2colPacker &packer,
                          const HEPackage &inputs, const WeightPlaintexts &weights);

} // namespace hemm

#endif // HE_SERVER_HPP
