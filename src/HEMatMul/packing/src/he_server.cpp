#include "he_server.hpp"

#include <stdexcept>
#include <string>

namespace hemm {
namespace {

void require(bool ok, const std::string &what)
{
    if (!ok) throw std::invalid_argument(what);
}

} // namespace

WeightPlaintexts encode_weight_plaintexts(const HEIm2colPacker &packer, const std::vector<std::int64_t> &W,
                                          std::uint64_t n, std::uint64_t k, std::uint64_t copy_rows)
{
    WeightPlaintexts w;
    w.n = n;
    w.k = k;
    w.copy_rows = copy_rows;
    w.copies = copy_rows ? copy_count(copy_rows, packer.ring_dim()) : 1;
    w.plaintexts = packer.encode_weights(W, n, k, copy_rows);  // validates W and copy_rows
    return w;
}

HEPackage pack_weight_plaintexts(const HEIm2colPacker &packer, const WeightPlaintexts &weights)
{
    return packer.pack_plaintexts(weights.plaintexts, weights.n, weights.k, weights.copies);
}

void check_matmul_operands(const HEPackage &inputs, const WeightPlaintexts &weights)
{
    require(inputs.kind == PackageKind::InputCiphertexts, "expected an input ciphertext package");
    require(inputs.matrix_cols == weights.n,
            "inner dimensions differ: X has " + std::to_string(inputs.matrix_cols) +
                " columns, W has " + std::to_string(weights.n) + " rows");
    if (weights.copies > 1) {
        require(inputs.copies == weights.copies && inputs.matrix_rows == weights.copy_rows,
                "weights are copy packed for m = " + std::to_string(weights.copy_rows) +
                    "; the input must be copy packed with the same number of rows");
    } else {
        require(inputs.copies == 1, "the input is copy packed but the weights are not");
    }
    require(weights.plaintexts.size() == weights.output_groups() * weights.n,
            "weight plaintext count does not match n and k");
}

std::vector<Ciphertext<DCRTPoly>> evaluate_matmul(const CryptoContext<DCRTPoly> &cc,
                                                  const std::vector<Ciphertext<DCRTPoly>> &cts,
                                                  std::uint64_t chunks, const WeightPlaintexts &weights)
{
    const auto n = weights.n;
    require(chunks > 0 && cts.size() == n * chunks, "input ciphertext count does not match n * chunks");
    std::vector<Ciphertext<DCRTPoly>> out;
    out.reserve(weights.output_groups() * chunks);
    for (std::uint64_t g = 0; g < weights.output_groups(); ++g) {
        for (std::uint64_t b = 0; b < chunks; ++b) {
            Ciphertext<DCRTPoly> acc;
            for (std::uint64_t j = 0; j < n; ++j) {
                auto prod = cc->EvalMult(cts[j * chunks + b], weights.plaintexts[g * n + j]);
                acc = j == 0 ? prod : cc->EvalAdd(acc, prod);
            }
            out.push_back(acc);
        }
    }
    return out;
}

HEPackage evaluate_matmul(const CryptoContext<DCRTPoly> &cc, const HEIm2colPacker &packer,
                          const HEPackage &inputs, const WeightPlaintexts &weights)
{
    check_matmul_operands(inputs, weights);
    const auto cts = packer.unpack_ciphertexts(inputs);  // also checks the context matches
    const auto results = evaluate_matmul(cc, cts, inputs.chunks_per_column, weights);
    return packer.pack_ciphertexts(results, PackageKind::ResultCiphertexts, inputs.matrix_rows, weights.k,
                                   weights.copies);
}

} // namespace hemm
