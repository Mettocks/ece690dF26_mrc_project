/***
 * he_matmul v1: package memory layout (no OpenFHE dependency).
 *
 * A package is one contiguous buffer of 64-bit RNS residues holding T
 * ciphertexts (C = 2 polynomials each) or T plaintexts (C = 1), stored
 * limb-major:
 *
 *   data[((limb * T + object) * C + component) * N + coeff]
 *
 * That is, for limb 0 (modulus q_0) all objects are stored back to back as
 * (c0, c1) pairs: (c0, c1)_ct0, (c0, c1)_ct1, ..., then limb 1, and so on.
 * Each "poly" is N consecutive coefficients in OpenFHE's EVALUATION (NTT)
 * order. Each limb's (c0, c1) pair can be treated as its own ciphertext by
 * an accelerator, although only the full set of limbs decrypts.
 *
 * A tile is the run of coefficients that one AXI-stream beat carries:
 * axis_width_bits / 64 words (512 bits = 8 words by default). Tiles are not
 * interleaved: tile j of a polynomial starts at that polynomial's first word
 * plus j * words_per_tile.
 *
 * Object order (im2col, Ye et al.):
 *   inputs  (m x n):  object = column * chunks_per_column + chunk
 *   weights (n x k):  object = output_group * n + kernel_index
 *   results (m x k):  object = output_group * chunks_per_column + chunk
 * Without copy packing output_group is the output column.
 */
#ifndef HE_PACKAGE_HPP
#define HE_PACKAGE_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace hemm {

enum class PackageKind : std::uint64_t {
    InputCiphertexts = 1,  // encrypted columns of X' (m x n)
    WeightPlaintexts = 2,  // encoded entries of W' (n x k)
    ResultCiphertexts = 3  // encrypted columns of Y = X' W' (m x k)
};

struct PackageLayout {
    std::uint64_t ring_dim = 0;         // N, coefficients per polynomial
    std::uint64_t num_limbs = 0;        // L, RNS limbs (towers)
    std::uint64_t num_objects = 0;      // T, ciphertexts or plaintexts
    std::uint64_t num_components = 0;   // C, 2 for ciphertexts, 1 for plaintexts
    std::uint64_t axis_width_bits = 512;

    std::uint64_t words_per_tile() const { return axis_width_bits / 64; }
    std::uint64_t tiles_per_poly() const { return ring_dim / words_per_tile(); }
    std::uint64_t num_polys() const { return num_limbs * num_objects * num_components; }
    std::uint64_t total_words() const { return num_polys() * ring_dim; }
    std::uint64_t total_bytes() const { return total_words() * 8; }

    std::uint64_t limb_stride() const { return num_objects * num_components * ring_dim; }
    std::uint64_t object_stride() const { return num_components * ring_dim; }

    // Word index of one coefficient.
    std::uint64_t offset(std::uint64_t limb, std::uint64_t object, std::uint64_t component,
                         std::uint64_t coeff = 0) const
    {
        return ((limb * num_objects + object) * num_components + component) * ring_dim + coeff;
    }
    // Word index of the first word of a tile.
    std::uint64_t tile_offset(std::uint64_t limb, std::uint64_t object, std::uint64_t component,
                              std::uint64_t tile) const
    {
        return offset(limb, object, component, tile * words_per_tile());
    }

    // Throws std::invalid_argument if the layout is unusable.
    void validate() const;
};

struct HEPackage {
    PackageKind kind = PackageKind::InputCiphertexts;
    PackageLayout layout;

    std::uint64_t matrix_rows = 0;       // m (inputs, results) or n (weights)
    std::uint64_t matrix_cols = 0;       // n (inputs) or k (weights, results)
    std::uint64_t chunks_per_column = 1; // ceil(m / N) for inputs and results; 1 for weights
    std::uint64_t copies = 1;            // copy packing: output columns per object, else 1
    std::uint64_t plain_modulus = 0;     // t
    std::vector<std::uint64_t> moduli;   // q_0 .. q_{L-1}, limb order

    std::vector<std::uint64_t> data;     // layout.total_words() residues, limb-major

    std::uint64_t *poly(std::uint64_t limb, std::uint64_t object, std::uint64_t component)
    {
        return data.data() + layout.offset(limb, object, component);
    }
    const std::uint64_t *poly(std::uint64_t limb, std::uint64_t object,
                              std::uint64_t component) const
    {
        return data.data() + layout.offset(limb, object, component);
    }
    // Number of output groups (result ciphertexts per chunk) for weights/results.
    std::uint64_t output_groups() const { return (matrix_cols + copies - 1) / copies; }

    // Throws std::invalid_argument if counts, sizes or residues are inconsistent.
    void validate() const;
};

// Copies of an m-row column that fit in N slots, or 1 when m > N/2.
std::uint64_t copy_count(std::uint64_t m, std::uint64_t ring_dim);

// Empty result package (data zeroed) for an input/weight pair.
// Throws std::invalid_argument if the pair does not match.
HEPackage make_result_package(const HEPackage &inputs, const HEPackage &weights);

// CPU model of the server kernel working only on raw packages: for each limb,
// result[g, chunk] = sum_j input[j, chunk] * weight[g, j]  (mod q_limb),
// on both ciphertext components, in NTT form. This is exactly what OpenFHE's
// EvalMult(ct, pt) + EvalAdd compute, so it is the reference for an accelerator.
HEPackage reference_matmul(const HEPackage &inputs, const HEPackage &weights);

// Binary file I/O. Little-endian uint64 header (see README), the moduli, then
// the payload in the in-memory layout. read_package validates everything.
void write_package(const HEPackage &package, const std::string &path);
HEPackage read_package(const std::string &path);

} // namespace hemm

#endif // HE_PACKAGE_HPP
