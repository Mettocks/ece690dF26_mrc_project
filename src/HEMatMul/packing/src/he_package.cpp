#include "he_package.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace hemm {
namespace {

constexpr char kMagic[8] = {'H', 'E', 'P', 'A', 'C', 'K', 'L', 'M'};
constexpr std::uint64_t kVersion = 1;
constexpr std::uint64_t kHeaderFields = 15;                  // uint64 fields after the magic
constexpr std::uint64_t kHeaderBytes = 8 + 8 * kHeaderFields; // 128
constexpr std::uint64_t kFlagNTT = 1;
constexpr std::uint64_t kFlagCopyPacked = 2;

void require(bool ok, const char *what)
{
    if (!ok) throw std::invalid_argument(what);
}

std::uint64_t mul_checked(std::uint64_t a, std::uint64_t b)
{
    require(b == 0 || a <= std::numeric_limits<std::uint64_t>::max() / b, "package size overflows");
    return a * b;
}

void put_u64(std::ostream &out, std::uint64_t v)
{
    unsigned char b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<unsigned char>(v >> (8 * i));
    out.write(reinterpret_cast<const char *>(b), 8);
}

std::uint64_t get_u64(std::istream &in)
{
    unsigned char b[8];
    in.read(reinterpret_cast<char *>(b), 8);
    if (!in) throw std::invalid_argument("package file is truncated");
    std::uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(b[i]) << (8 * i);
    return v;
}

bool is_ciphertext_kind(PackageKind kind)
{
    return kind == PackageKind::InputCiphertexts || kind == PackageKind::ResultCiphertexts;
}

std::uint64_t mulmod(std::uint64_t a, std::uint64_t b, std::uint64_t q)
{
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % q);
}

} // namespace

void PackageLayout::validate() const
{
    require(ring_dim > 0 && (ring_dim & (ring_dim - 1)) == 0, "ring_dim must be a power of two");
    require(num_limbs > 0, "num_limbs must be positive");
    require(num_objects > 0, "num_objects must be positive");
    require(num_components == 1 || num_components == 2, "num_components must be 1 or 2");
    require(axis_width_bits >= 64 && axis_width_bits % 64 == 0,
            "axis_width_bits must be a positive multiple of 64");
    require(ring_dim % words_per_tile() == 0, "ring_dim must be a whole number of tiles");
    mul_checked(mul_checked(mul_checked(mul_checked(num_limbs, num_objects), num_components),
                            ring_dim), 8);
}

void HEPackage::validate() const
{
    layout.validate();
    const auto N = layout.ring_dim;
    require(layout.num_components == (is_ciphertext_kind(kind) ? 2u : 1u),
            "component count does not match the package kind");
    require(matrix_rows > 0 && matrix_cols > 0, "matrix dimensions must be positive");
    require(copies >= 1, "copies must be at least 1");
    require(plain_modulus > 1, "plain_modulus must be set");
    require(moduli.size() == layout.num_limbs, "one modulus per limb is required");
    for (auto q : moduli) require(q > 1, "invalid RNS modulus");
    require(data.size() == layout.total_words(), "data size does not match the layout");

    switch (kind) {
    case PackageKind::InputCiphertexts:
    case PackageKind::ResultCiphertexts: {
        require(chunks_per_column == (matrix_rows + N - 1) / N, "chunks_per_column != ceil(m / N)");
        if (copies > 1) {
            require(chunks_per_column == 1 && copies == copy_count(matrix_rows, N),
                    "copy-packed ciphertexts need copies == floor(N / m) and m <= N / 2");
        }
        const auto cols = kind == PackageKind::InputCiphertexts
                              ? matrix_cols
                              : (matrix_cols + copies - 1) / copies;
        require(layout.num_objects == cols * chunks_per_column, "object count does not match the matrix");
        break;
    }
    case PackageKind::WeightPlaintexts:
        require(chunks_per_column == 1, "weights have chunks_per_column == 1");
        require(layout.num_objects == matrix_rows * output_groups(), "object count does not match the matrix");
        break;
    default:
        throw std::invalid_argument("unknown package kind");
    }

    for (std::uint64_t l = 0; l < layout.num_limbs; ++l) {
        const auto *p = data.data() + l * layout.limb_stride();
        for (std::uint64_t i = 0; i < layout.limb_stride(); ++i) {
            require(p[i] < moduli[l], "residue is not reduced modulo its limb modulus");
        }
    }
}

std::uint64_t copy_count(std::uint64_t m, std::uint64_t ring_dim)
{
    return (m > 0 && m <= ring_dim / 2) ? ring_dim / m : 1;
}

HEPackage make_result_package(const HEPackage &inputs, const HEPackage &weights)
{
    require(inputs.kind == PackageKind::InputCiphertexts, "first argument must be an input package");
    require(weights.kind == PackageKind::WeightPlaintexts, "second argument must be a weight package");
    require(inputs.layout.ring_dim == weights.layout.ring_dim &&
                inputs.layout.num_limbs == weights.layout.num_limbs &&
                inputs.moduli == weights.moduli && inputs.plain_modulus == weights.plain_modulus,
            "input and weight packages use different parameters");
    require(inputs.matrix_cols == weights.matrix_rows, "inner dimensions differ (X' cols != W' rows)");
    require(inputs.copies == weights.copies, "input and weight copy packing differ");

    HEPackage r;
    r.kind = PackageKind::ResultCiphertexts;
    r.matrix_rows = inputs.matrix_rows;
    r.matrix_cols = weights.matrix_cols;
    r.chunks_per_column = inputs.chunks_per_column;
    r.copies = inputs.copies;
    r.plain_modulus = inputs.plain_modulus;
    r.moduli = inputs.moduli;
    r.layout = inputs.layout;
    r.layout.num_objects = weights.output_groups() * inputs.chunks_per_column;
    r.data.assign(r.layout.total_words(), 0);
    return r;
}

HEPackage reference_matmul(const HEPackage &inputs, const HEPackage &weights)
{
    HEPackage r = make_result_package(inputs, weights);
    const auto N = r.layout.ring_dim;
    const auto L = r.layout.num_limbs;
    const auto n = inputs.matrix_cols;
    const auto chunks = inputs.chunks_per_column;
    const auto groups = weights.output_groups();

    for (std::uint64_t l = 0; l < L; ++l) {
        const auto q = r.moduli[l];
        for (std::uint64_t g = 0; g < groups; ++g) {
            for (std::uint64_t b = 0; b < chunks; ++b) {
                for (std::uint64_t c = 0; c < 2; ++c) {
                    auto *acc = r.poly(l, g * chunks + b, c);
                    for (std::uint64_t j = 0; j < n; ++j) {
                        const auto *x = inputs.poly(l, j * chunks + b, c);
                        const auto *w = weights.poly(l, g * n + j, 0);
                        for (std::uint64_t i = 0; i < N; ++i) {
                            const auto prod = mulmod(x[i], w[i], q);
                            const auto s = acc[i] + prod; // both < q < 2^63
                            acc[i] = s >= q ? s - q : s;
                        }
                    }
                }
            }
        }
    }
    return r;
}

void write_package(const HEPackage &package, const std::string &path)
{
    package.validate();
    const auto L = package.layout.num_limbs;
    const auto payload_offset = kHeaderBytes + 8 * L;

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::ios_base::failure("cannot open " + path + " for writing");
    out.write(kMagic, 8);
    put_u64(out, kVersion);
    put_u64(out, kHeaderBytes);
    put_u64(out, static_cast<std::uint64_t>(package.kind));
    put_u64(out, kFlagNTT | (package.copies > 1 ? kFlagCopyPacked : 0));
    put_u64(out, package.layout.ring_dim);
    put_u64(out, L);
    put_u64(out, package.layout.num_objects);
    put_u64(out, package.layout.num_components);
    put_u64(out, package.layout.axis_width_bits);
    put_u64(out, package.matrix_rows);
    put_u64(out, package.matrix_cols);
    put_u64(out, package.chunks_per_column);
    put_u64(out, package.copies);
    put_u64(out, package.plain_modulus);
    put_u64(out, payload_offset);
    for (auto q : package.moduli) put_u64(out, q);
    // Payload in the in-memory order, little-endian.
    std::vector<unsigned char> buf(8 * 4096);
    std::size_t pos = 0;
    for (auto v : package.data) {
        for (int i = 0; i < 8; ++i) buf[pos++] = static_cast<unsigned char>(v >> (8 * i));
        if (pos == buf.size()) {
            out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(pos));
            pos = 0;
        }
    }
    out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(pos));
    if (!out) throw std::ios_base::failure("failed writing " + path);
}

HEPackage read_package(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::ios_base::failure("cannot open " + path);
    in.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0);

    char magic[8];
    in.read(magic, 8);
    require(in && std::memcmp(magic, kMagic, 8) == 0, "not an HEPACKLM package file");
    require(get_u64(in) == kVersion, "unsupported package version");
    require(get_u64(in) == kHeaderBytes, "unexpected header size");

    HEPackage p;
    const auto kind = get_u64(in);
    require(kind >= 1 && kind <= 3, "unknown package kind");
    p.kind = static_cast<PackageKind>(kind);
    const auto flags = get_u64(in);
    require((flags & ~(kFlagNTT | kFlagCopyPacked)) == 0 && (flags & kFlagNTT), "unsupported flags");
    p.layout.ring_dim = get_u64(in);
    p.layout.num_limbs = get_u64(in);
    p.layout.num_objects = get_u64(in);
    p.layout.num_components = get_u64(in);
    p.layout.axis_width_bits = get_u64(in);
    p.matrix_rows = get_u64(in);
    p.matrix_cols = get_u64(in);
    p.chunks_per_column = get_u64(in);
    p.copies = get_u64(in);
    p.plain_modulus = get_u64(in);
    const auto payload_offset = get_u64(in);
    require(((flags & kFlagCopyPacked) != 0) == (p.copies > 1), "copy flag does not match copies");

    p.layout.validate();
    const auto L = p.layout.num_limbs;
    require(payload_offset == kHeaderBytes + 8 * L, "unexpected payload offset");
    const auto words = p.layout.total_words();
    require(file_size == payload_offset + 8 * words, "file size does not match its header");

    p.moduli.resize(L);
    for (auto &q : p.moduli) q = get_u64(in);
    p.data.resize(words);
    std::vector<unsigned char> buf(8 * 4096);
    std::uint64_t done = 0;
    while (done < words) {
        const auto chunk = std::min<std::uint64_t>(buf.size() / 8, words - done);
        in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(8 * chunk));
        require(static_cast<bool>(in), "package file is truncated");
        for (std::uint64_t k = 0; k < chunk; ++k) {
            std::uint64_t v = 0;
            for (int i = 0; i < 8; ++i) v |= static_cast<std::uint64_t>(buf[8 * k + i]) << (8 * i);
            p.data[done + k] = v;
        }
        done += chunk;
    }
    p.validate();
    return p;
}

} // namespace hemm
