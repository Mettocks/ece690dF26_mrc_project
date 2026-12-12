/***
 * he_matmul v1: im2col packer on top of OpenFHE BFV-RNS.
 *
 * Turns an im2col input matrix X' (m x n) into encrypted column ciphertexts
 * and the weight matrix W' (n x k) into encoded plaintexts, following the
 * rotation-free packing of Ye et al. (FPL 2021), and copies their RNS limbs
 * into the limb-major HEPackage layout described in he_package.hpp.
 *
 *   inputs : one ciphertext per (column, chunk); a chunk is up to N
 *            consecutive rows in batch slots. With copy packing (m <= N/2),
 *            floor(N/m) copies of the column share one ciphertext.
 *   weights: one plaintext per (output group, kernel index) with the weight
 *            broadcast to every slot (or to its copy segment).
 *
 * All operands are in EVALUATION (NTT) form at the full modulus Q, so the
 * server work is limbwise multiply-accumulate (see reference_matmul).
 */
#ifndef HE_PACKER_HPP
#define HE_PACKER_HPP

#include "he_package.hpp"

#include "openfhe.h"

#include <cstdint>
#include <vector>

namespace hemm {

using lbcrypto::Ciphertext;
using lbcrypto::CryptoContext;
using lbcrypto::DCRTPoly;
using lbcrypto::Plaintext;
using lbcrypto::PrivateKey;
using lbcrypto::PublicKey;

// BFV-RNS parameters. Defaults follow misc/BFVRNS_ESTIMATION.md
// (N = 16384, t = 65537, 128-bit classical security). Only ciphertext-
// plaintext products are needed, so a multiplicative depth of 1 suffices.
struct ContextConfig {
    std::uint32_t ring_dim = 16384;
    std::uint64_t plain_modulus = 65537; // must be prime and = 1 mod 2N for batching
    std::uint32_t multiplicative_depth = 1;
    std::uint32_t scaling_mod_size = 60;
    lbcrypto::SecurityLevel security_level = lbcrypto::HEStd_128_classic;
};

// BFV-RNS context with PKE and LEVELEDSHE enabled.
CryptoContext<DCRTPoly> make_bfv_context(const ContextConfig &config = ContextConfig());

// Seconds spent in each step of pack_inputs: building the slot vectors and
// batch-encoding them (MakePackedPlaintext), encrypting them, and copying the
// ciphertext limbs into the package.
struct InputTimings {
    double encode_s = 0;
    double encrypt_s = 0;
    double pack_s = 0;
};

class HEIm2colPacker {
public:
    // cc must be a BFV-RNS context with batching; pk is the client's public key.
    HEIm2colPacker(CryptoContext<DCRTPoly> cc, PublicKey<DCRTPoly> pk,
                   std::uint64_t axis_width_bits = 512);

    std::uint64_t ring_dim() const { return ring_dim_; }
    std::uint64_t num_limbs() const { return moduli_.size(); }
    std::uint64_t plain_modulus() const { return plain_modulus_; }
    const std::vector<std::uint64_t> &moduli() const { return moduli_; }

    // ---- Client: encode/encrypt the im2col input, then pack. ----
    // X is row-major m x n with signed entries, |x| < t/2.
    // pack_inputs makes the same ciphertexts but copies each into the package as soon as
    // it is encrypted, so the ciphertexts and the package are never all in memory at once.
    // timings, if given, receives the wall time of each step (for benchmarks).
    std::vector<Ciphertext<DCRTPoly>> encrypt_inputs(const std::vector<std::int64_t> &X,
                                                    std::uint64_t m, std::uint64_t n,
                                                    bool copy_pack = false) const;
    HEPackage pack_inputs(const std::vector<std::int64_t> &X, std::uint64_t m, std::uint64_t n,
                          bool copy_pack = false, InputTimings *timings = nullptr) const;

    // ---- Server side weights. ----
    // W is row-major n x k. copy_rows = m of the matching input when that input is
    // copy-packed (0 = no copy packing).
    std::vector<Plaintext> encode_weights(const std::vector<std::int64_t> &W, std::uint64_t n,
                                          std::uint64_t k, std::uint64_t copy_rows = 0) const;
    HEPackage pack_weights(const std::vector<std::int64_t> &W, std::uint64_t n, std::uint64_t k,
                           std::uint64_t copy_rows = 0) const;

    // ---- Layout only: copy OpenFHE objects into / out of a package. ----
    // cts must be in package object order; matrix metadata describes them.
    HEPackage pack_ciphertexts(const std::vector<Ciphertext<DCRTPoly>> &cts, PackageKind kind,
                               std::uint64_t matrix_rows, std::uint64_t matrix_cols,
                               std::uint64_t copies = 1) const;
    HEPackage pack_plaintexts(const std::vector<Plaintext> &pts, std::uint64_t n, std::uint64_t k,
                              std::uint64_t copies = 1) const;
    // Rebuild OpenFHE ciphertexts (EVALUATION form) from an input or result package.
    std::vector<Ciphertext<DCRTPoly>> unpack_ciphertexts(const HEPackage &package) const;

    // ---- Client: decrypt a package back to a row-major matrix. ----
    // Inputs give X (m x n); results give Y = X'W' (m x k) as centered residues mod t.
    std::vector<std::int64_t> decrypt_matrix(const HEPackage &package,
                                             const PrivateKey<DCRTPoly> &sk) const;

private:
    void check_values(const std::vector<std::int64_t> &v, std::uint64_t rows,
                      std::uint64_t cols) const;
    HEPackage empty_package(PackageKind kind, std::uint64_t objects) const;

    CryptoContext<DCRTPoly> cc_;
    PublicKey<DCRTPoly> pk_;
    std::uint64_t axis_width_bits_;
    std::uint64_t ring_dim_ = 0;
    std::uint64_t plain_modulus_ = 0;
    std::vector<std::uint64_t> moduli_;
    Ciphertext<DCRTPoly> template_ct_; // fresh encryption of zero, cloned by unpack
};

} // namespace hemm

#endif // HE_PACKER_HPP
