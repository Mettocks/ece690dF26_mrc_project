#include "he_packer.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <string>

namespace hemm {
namespace {

void require(bool ok, const std::string &what)
{
    if (!ok) throw std::invalid_argument(what);
}

std::uint64_t ceil_div(std::uint64_t a, std::uint64_t b) { return (a + b - 1) / b; }

// Copy one OpenFHE DCRTPoly (any format) into a package polynomial slot, limb by limb.
void store_poly(DCRTPoly poly, HEPackage &pkg, std::uint64_t object, std::uint64_t component)
{
    poly.SetFormat(Format::EVALUATION);
    const auto &towers = poly.GetAllElements();
    require(towers.size() == pkg.layout.num_limbs, "object has a different number of RNS limbs");
    const auto N = pkg.layout.ring_dim;
    for (std::uint64_t l = 0; l < towers.size(); ++l) {
        require(towers[l].GetModulus().ConvertToInt<std::uint64_t>() == pkg.moduli[l],
                "object uses different RNS moduli");
        const auto &values = towers[l].GetValues();
        require(values.GetLength() == N, "object has a different ring dimension");
        auto *dst = pkg.poly(l, object, component);
        for (std::uint64_t i = 0; i < N; ++i) dst[i] = values[i].ConvertToInt<std::uint64_t>();
    }
}

} // namespace

CryptoContext<DCRTPoly> make_bfv_context(const ContextConfig &config)
{
    lbcrypto::CCParams<lbcrypto::CryptoContextBFVRNS> params;
    params.SetPlaintextModulus(config.plain_modulus);
    params.SetMultiplicativeDepth(config.multiplicative_depth);
    params.SetScalingModSize(config.scaling_mod_size);
    params.SetSecurityLevel(config.security_level);
    params.SetRingDim(config.ring_dim);
    params.SetBatchSize(config.ring_dim);
    auto cc = lbcrypto::GenCryptoContext(params);
    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::LEVELEDSHE);
    return cc;
}

HEIm2colPacker::HEIm2colPacker(CryptoContext<DCRTPoly> cc, PublicKey<DCRTPoly> pk,
                               std::uint64_t axis_width_bits)
    : cc_(std::move(cc)), pk_(std::move(pk)), axis_width_bits_(axis_width_bits)
{
    require(cc_ != nullptr && pk_ != nullptr, "a crypto context and public key are required");
    require(cc_->getSchemeId() == lbcrypto::SCHEME::BFVRNS_SCHEME, "HEIm2colPacker requires BFV-RNS");
    ring_dim_ = cc_->GetRingDimension();
    plain_modulus_ = cc_->GetCryptoParameters()->GetPlaintextModulus();
    for (const auto &p : cc_->GetElementParams()->GetParams()) {
        moduli_.push_back(p->GetModulus().ConvertToInt<std::uint64_t>());
    }
    require(cc_->GetEncodingParams()->GetBatchSize() == ring_dim_,
            "the context's batch size must equal its ring dimension");

    // Validate the tile geometry once, up front.
    PackageLayout probe{ring_dim_, moduli_.size(), 1, 2, axis_width_bits_};
    probe.validate();

    template_ct_ = cc_->Encrypt(pk_, cc_->MakePackedPlaintext(std::vector<std::int64_t>(ring_dim_, 0)));
    require(template_ct_->GetElements().size() == 2 &&
                template_ct_->GetElements()[0].GetNumOfElements() == moduli_.size(),
            "fresh ciphertexts are expected to have two components at the full modulus");
}

void HEIm2colPacker::check_values(const std::vector<std::int64_t> &v, std::uint64_t rows,
                                  std::uint64_t cols) const
{
    require(rows > 0 && cols > 0, "matrix dimensions must be positive");
    require(rows <= std::numeric_limits<std::uint64_t>::max() / cols && v.size() == rows * cols,
            "flattened matrix size does not match rows * cols");
    // OpenFHE's packed encoding takes centered values in (-t/2, t/2).
    for (auto x : v) {
        const auto mag = x < 0 ? -static_cast<__int128>(x) : static_cast<__int128>(x);
        require(2 * mag < static_cast<__int128>(plain_modulus_), "matrix entries must satisfy |x| < t/2");
    }
}

HEPackage HEIm2colPacker::empty_package(PackageKind kind, std::uint64_t objects) const
{
    HEPackage p;
    p.kind = kind;
    p.layout.ring_dim = ring_dim_;
    p.layout.num_limbs = moduli_.size();
    p.layout.num_objects = objects;
    p.layout.num_components = kind == PackageKind::WeightPlaintexts ? 1 : 2;
    p.layout.axis_width_bits = axis_width_bits_;
    p.layout.validate();
    p.plain_modulus = plain_modulus_;
    p.moduli = moduli_;
    p.data.assign(p.layout.total_words(), 0);
    return p;
}

std::vector<Ciphertext<DCRTPoly>> HEIm2colPacker::encrypt_inputs(const std::vector<std::int64_t> &X,
                                                                std::uint64_t m, std::uint64_t n,
                                                                bool copy_pack) const
{
    check_values(X, m, n);
    const auto N = ring_dim_;
    const auto copies = copy_pack ? copy_count(m, N) : 1;
    const auto chunks = ceil_div(m, N);

    std::vector<Ciphertext<DCRTPoly>> cts;
    cts.reserve(n * chunks);
    std::vector<std::int64_t> slots(N);
    for (std::uint64_t col = 0; col < n; ++col) {
        for (std::uint64_t b = 0; b < chunks; ++b) {
            std::fill(slots.begin(), slots.end(), 0);
            const auto start = b * N;
            const auto rows = std::min(N, m - start);
            for (std::uint64_t s = 0; s < copies; ++s) {
                for (std::uint64_t r = 0; r < rows; ++r) slots[s * m + r] = X[(start + r) * n + col];
            }
            cts.push_back(cc_->Encrypt(pk_, cc_->MakePackedPlaintext(slots)));
        }
    }
    return cts;
}

HEPackage HEIm2colPacker::pack_inputs(const std::vector<std::int64_t> &X, std::uint64_t m,
                                      std::uint64_t n, bool copy_pack, InputTimings *timings) const
{
    // Same ciphertexts as encrypt_inputs + pack_ciphertexts, but each one is copied into
    // the package as soon as it is made and then freed, so the client never holds the
    // OpenFHE ciphertexts and the package at the same time (about half the peak memory).
    using clock = std::chrono::steady_clock;
    check_values(X, m, n);
    const auto N = ring_dim_;
    const auto copies = copy_pack ? copy_count(m, N) : 1;
    const auto chunks = ceil_div(m, N);

    HEPackage p = empty_package(PackageKind::InputCiphertexts, n * chunks);
    p.matrix_rows = m;
    p.matrix_cols = n;
    p.chunks_per_column = chunks;
    p.copies = copies;
    std::vector<std::int64_t> slots(N);
    clock::duration encode{}, encrypt{}, pack{};
    for (std::uint64_t col = 0; col < n; ++col) {
        for (std::uint64_t b = 0; b < chunks; ++b) {
            const auto t0 = clock::now();
            std::fill(slots.begin(), slots.end(), 0);
            const auto start = b * N;
            const auto rows = std::min(N, m - start);
            for (std::uint64_t s = 0; s < copies; ++s) {
                for (std::uint64_t r = 0; r < rows; ++r) slots[s * m + r] = X[(start + r) * n + col];
            }
            auto pt = cc_->MakePackedPlaintext(slots);
            const auto t1 = clock::now();
            auto ct = cc_->Encrypt(pk_, pt);
            const auto t2 = clock::now();
            const auto &elems = ct->GetElements();
            require(elems.size() == 2, "only two-component ciphertexts can be packed");
            for (std::uint64_t c = 0; c < 2; ++c) store_poly(elems[c], p, col * chunks + b, c);
            encode += t1 - t0;
            encrypt += t2 - t1;
            pack += clock::now() - t2;
        }
    }
    p.validate();
    if (timings) {
        timings->encode_s = std::chrono::duration<double>(encode).count();
        timings->encrypt_s = std::chrono::duration<double>(encrypt).count();
        timings->pack_s = std::chrono::duration<double>(pack).count();
    }
    return p;
}

std::vector<Plaintext> HEIm2colPacker::encode_weights(const std::vector<std::int64_t> &W,
                                                      std::uint64_t n, std::uint64_t k,
                                                      std::uint64_t copy_rows) const
{
    check_values(W, n, k);
    const auto N = ring_dim_;
    const auto copies = copy_rows ? copy_count(copy_rows, N) : 1;
    require(copy_rows == 0 || copies > 1, "copy packing needs copy_rows <= N / 2");
    const auto groups = ceil_div(k, copies);

    std::vector<Plaintext> pts;
    pts.reserve(groups * n);
    std::vector<std::int64_t> slots(N);
    for (std::uint64_t g = 0; g < groups; ++g) {
        for (std::uint64_t j = 0; j < n; ++j) {
            if (copies == 1) {
                std::fill(slots.begin(), slots.end(), W[j * k + g]);
            } else {
                // Segment s (slots [s*m, (s+1)*m)) carries output column g*copies + s.
                std::fill(slots.begin(), slots.end(), 0);
                for (std::uint64_t s = 0; s < copies && g * copies + s < k; ++s) {
                    std::fill(slots.begin() + s * copy_rows, slots.begin() + (s + 1) * copy_rows,
                              W[j * k + g * copies + s]);
                }
            }
            pts.push_back(cc_->MakePackedPlaintext(slots));
        }
    }
    return pts;
}

HEPackage HEIm2colPacker::pack_weights(const std::vector<std::int64_t> &W, std::uint64_t n,
                                       std::uint64_t k, std::uint64_t copy_rows) const
{
    const auto copies = copy_rows ? copy_count(copy_rows, ring_dim_) : 1;
    return pack_plaintexts(encode_weights(W, n, k, copy_rows), n, k, copies);
}

HEPackage HEIm2colPacker::pack_ciphertexts(const std::vector<Ciphertext<DCRTPoly>> &cts,
                                           PackageKind kind, std::uint64_t matrix_rows,
                                           std::uint64_t matrix_cols, std::uint64_t copies) const
{
    require(kind != PackageKind::WeightPlaintexts, "use pack_plaintexts for weights");
    require(!cts.empty(), "no ciphertexts to pack");
    HEPackage p = empty_package(kind, cts.size());
    p.matrix_rows = matrix_rows;
    p.matrix_cols = matrix_cols;
    p.chunks_per_column = ceil_div(matrix_rows, ring_dim_);
    p.copies = copies;
    for (std::uint64_t t = 0; t < cts.size(); ++t) {
        const auto &elems = cts[t]->GetElements();
        require(elems.size() == 2, "only two-component ciphertexts can be packed");
        for (std::uint64_t c = 0; c < 2; ++c) store_poly(elems[c], p, t, c);
    }
    p.validate();
    return p;
}

HEPackage HEIm2colPacker::pack_plaintexts(const std::vector<Plaintext> &pts, std::uint64_t n,
                                          std::uint64_t k, std::uint64_t copies) const
{
    require(!pts.empty(), "no plaintexts to pack");
    HEPackage p = empty_package(PackageKind::WeightPlaintexts, pts.size());
    p.matrix_rows = n;
    p.matrix_cols = k;
    p.chunks_per_column = 1;
    p.copies = copies;
    for (std::uint64_t t = 0; t < pts.size(); ++t) store_poly(pts[t]->GetElement<DCRTPoly>(), p, t, 0);
    p.validate();
    return p;
}

std::vector<Ciphertext<DCRTPoly>> HEIm2colPacker::unpack_ciphertexts(const HEPackage &package) const
{
    require(package.kind != PackageKind::WeightPlaintexts, "weights cannot be unpacked to ciphertexts");
    require(package.layout.ring_dim == ring_dim_ && package.moduli == moduli_ &&
                package.plain_modulus == plain_modulus_,
            "package parameters do not match this crypto context");
    package.validate();

    const auto N = ring_dim_;
    std::vector<Ciphertext<DCRTPoly>> cts;
    cts.reserve(package.layout.num_objects);
    for (std::uint64_t t = 0; t < package.layout.num_objects; ++t) {
        auto ct = template_ct_->Clone();
        auto &elems = ct->GetElements();
        for (std::uint64_t c = 0; c < 2; ++c) {
            elems[c].SetFormat(Format::EVALUATION);
            auto &towers = elems[c].GetAllElements();
            for (std::uint64_t l = 0; l < towers.size(); ++l) {
                const auto *src = package.poly(l, t, c);
                for (std::uint64_t i = 0; i < N; ++i) towers[l][i] = lbcrypto::NativeInteger(src[i]);
            }
        }
        cts.push_back(std::move(ct));
    }
    return cts;
}

std::vector<std::int64_t> HEIm2colPacker::decrypt_matrix(const HEPackage &package,
                                                         const PrivateKey<DCRTPoly> &sk) const
{
    const auto cts = unpack_ciphertexts(package);
    const auto N = ring_dim_;
    const auto m = package.matrix_rows;
    const auto cols = package.matrix_cols;
    const auto chunks = package.chunks_per_column;
    const bool is_result = package.kind == PackageKind::ResultCiphertexts;
    // Inputs: every copy segment holds the same column, so read segment 0.
    const auto segments = is_result ? package.copies : 1;
    const auto groups = cts.size() / chunks;

    std::vector<std::int64_t> out(m * cols, 0);
    Plaintext pt;
    for (std::uint64_t g = 0; g < groups; ++g) {
        for (std::uint64_t b = 0; b < chunks; ++b) {
            cc_->Decrypt(sk, cts[g * chunks + b], &pt);
            pt->SetLength(N);
            const auto &slots = pt->GetPackedValue();
            const auto rows = std::min(N, m - b * N);
            for (std::uint64_t s = 0; s < segments; ++s) {
                const auto col = g * segments + s;
                if (col >= cols) break;
                for (std::uint64_t r = 0; r < rows; ++r) out[(b * N + r) * cols + col] = slots[s * m + r];
            }
        }
    }
    return out;
}

} // namespace hemm
