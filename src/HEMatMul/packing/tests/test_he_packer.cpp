// Functional tests for the limb-major im2col packer.
//   build/test_he_packer [out_dir]
// With out_dir, example packages are also written there (used by the Python
// reader test, tests/test_he_packing.py).
#include "he_packer.hpp"

#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

using namespace hemm;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "  CHECK failed: " #cond " (" << __FILE__ << ":" << __LINE__ \
                      << ")\n";                                                       \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

template <class F> bool throws(F &&f)
{
    try {
        f();
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

void run(const std::string &name, const std::function<void()> &test)
{
    const int before = g_failures;
    try {
        test();
    } catch (const std::exception &e) {
        std::cerr << "  unexpected exception: " << e.what() << "\n";
        ++g_failures;
    }
    std::cout << (g_failures == before ? "[PASS] " : "[FAIL] ") << name << std::endl;
}

std::vector<std::int64_t> random_matrix(std::uint64_t rows, std::uint64_t cols, std::uint64_t t,
                                        std::mt19937_64 &rng)
{
    const auto half = static_cast<std::int64_t>((t - 1) / 2);
    std::uniform_int_distribution<std::int64_t> dist(-half, half);
    std::vector<std::int64_t> v(rows * cols);
    for (auto &x : v) x = dist(rng);
    return v;
}

// Y = X W mod t, centered in (-t/2, t/2] like OpenFHE's packed decoding.
std::vector<std::int64_t> matmul_mod_t(const std::vector<std::int64_t> &X,
                                       const std::vector<std::int64_t> &W, std::uint64_t m,
                                       std::uint64_t n, std::uint64_t k, std::uint64_t t)
{
    const auto T = static_cast<__int128>(t);
    std::vector<std::int64_t> Y(m * k);
    for (std::uint64_t i = 0; i < m; ++i) {
        for (std::uint64_t o = 0; o < k; ++o) {
            __int128 acc = 0;
            for (std::uint64_t j = 0; j < n; ++j) acc += static_cast<__int128>(X[i * n + j]) * W[j * k + o];
            acc %= T;
            if (acc < 0) acc += T;
            if (2 * acc > T) acc -= T;
            Y[i * k + o] = static_cast<std::int64_t>(acc);
        }
    }
    return Y;
}

struct Fixture {
    CryptoContext<DCRTPoly> cc;
    lbcrypto::KeyPair<DCRTPoly> keys;
    HEIm2colPacker packer;

    explicit Fixture(const ContextConfig &cfg)
        : cc(make_bfv_context(cfg)), keys(cc->KeyGen()), packer(cc, keys.publicKey)
    {
    }
};

ContextConfig small_config()
{
    ContextConfig cfg;
    cfg.ring_dim = 1024; // fast; not secure
    cfg.security_level = lbcrypto::HEStd_NotSet;
    return cfg;
}

// Full check of one matmul shape: packing, the CPU reference kernel, OpenFHE's
// own EvalMult/EvalAdd, and decryption against the plaintext product.
void check_matmul(Fixture &f, std::uint64_t m, std::uint64_t n, std::uint64_t k, bool copy_pack,
                  std::mt19937_64 &rng, const std::string &out_dir = "", const std::string &tag = "")
{
    const auto t = f.packer.plain_modulus();
    const auto N = f.packer.ring_dim();
    const auto X = random_matrix(m, n, t, rng);
    const auto W = random_matrix(n, k, t, rng);

    const auto cts = f.packer.encrypt_inputs(X, m, n, copy_pack);
    const auto copies = copy_pack ? copy_count(m, N) : 1;
    const auto inputs = f.packer.pack_ciphertexts(cts, PackageKind::InputCiphertexts, m, n, copies);
    const auto pts = f.packer.encode_weights(W, n, k, copy_pack ? m : 0);
    const auto weights = f.packer.pack_plaintexts(pts, n, k, copies);

    const auto chunks = (m + N - 1) / N;
    CHECK(inputs.chunks_per_column == chunks);
    CHECK(inputs.layout.num_objects == n * chunks);
    CHECK(weights.layout.num_objects == n * ((k + copies - 1) / copies));

    // Inputs decrypt back to X.
    CHECK(f.packer.decrypt_matrix(inputs, f.keys.secretKey) == X);

    // CPU model of the server kernel on raw buffers.
    const auto result = reference_matmul(inputs, weights);
    const auto expected = matmul_mod_t(X, W, m, n, k, t);
    CHECK(f.packer.decrypt_matrix(result, f.keys.secretKey) == expected);

    // Same computation with OpenFHE; the packed words must match exactly.
    std::vector<Ciphertext<DCRTPoly>> outs;
    const auto groups = weights.output_groups();
    for (std::uint64_t g = 0; g < groups; ++g) {
        for (std::uint64_t b = 0; b < chunks; ++b) {
            Ciphertext<DCRTPoly> acc;
            for (std::uint64_t j = 0; j < n; ++j) {
                auto prod = f.cc->EvalMult(cts[j * chunks + b], pts[g * n + j]);
                acc = j == 0 ? prod : f.cc->EvalAdd(acc, prod);
            }
            outs.push_back(acc);
        }
    }
    const auto openfhe_result =
        f.packer.pack_ciphertexts(outs, PackageKind::ResultCiphertexts, m, k, copies);
    CHECK(openfhe_result.layout.num_objects == result.layout.num_objects);
    CHECK(openfhe_result.data == result.data);

    if (!out_dir.empty()) {
        write_package(inputs, out_dir + "/" + tag + ".inputs.pkg");
        write_package(weights, out_dir + "/" + tag + ".weights.pkg");
        write_package(result, out_dir + "/" + tag + ".result.pkg");
        // Plaintext product for checking accelerator output after decryption.
        std::ofstream y(out_dir + "/" + tag + ".expected.txt");
        y << m << " " << k << "\n";
        for (auto v : expected) y << v << "\n";
    }
}

} // namespace

int main(int argc, char **argv)
{
    const std::string out_dir = argc > 1 ? argv[1] : "";
    std::mt19937_64 rng(690);

    run("layout offsets and tiles", [] {
        PackageLayout L{1024, 3, 9, 2, 512};
        CHECK(L.words_per_tile() == 8);
        CHECK(L.tiles_per_poly() == 128);
        CHECK(L.offset(0, 0, 1) == 1024);             // c1 of ct0 follows c0 of ct0
        CHECK(L.offset(0, 1, 0) == 2 * 1024);         // ct1 follows ct0 within a limb
        CHECK(L.offset(1, 0, 0) == 9 * 2 * 1024);     // limb 1 follows all 9 columns of limb 0
        CHECK(L.offset(2, 8, 1, 1023) + 1 == L.total_words());
        CHECK(L.tile_offset(1, 2, 1, 5) == L.offset(1, 2, 1) + 40);
        PackageLayout wide{1024, 1, 1, 1, 1024};
        CHECK(wide.words_per_tile() == 16 && wide.tiles_per_poly() == 64);
        CHECK(throws([] { PackageLayout{1024, 1, 1, 2, 96}.validate(); }));
        CHECK(throws([] { PackageLayout{1000, 1, 1, 2, 512}.validate(); }));
    });

    Fixture f(small_config());
    const auto N = f.packer.ring_dim();
    std::cout << "small context: N = " << N << ", t = " << f.packer.plain_modulus()
              << ", L = " << f.packer.num_limbs() << std::endl;

    run("packed words are the OpenFHE limbs, limb-major", [&] {
        const std::uint64_t m = 50, n = 9;
        const auto X = random_matrix(m, n, f.packer.plain_modulus(), rng);
        const auto cts = f.packer.encrypt_inputs(X, m, n);
        const auto pkg = f.packer.pack_ciphertexts(cts, PackageKind::InputCiphertexts, m, n);
        CHECK(pkg.layout.num_objects == 9 && pkg.layout.num_components == 2);
        CHECK(pkg.data.size() == pkg.layout.num_limbs * 9 * 2 * N);
        for (std::uint64_t t = 0; t < n; ++t) {
            for (std::uint64_t c = 0; c < 2; ++c) {
                auto poly = cts[t]->GetElements()[c];
                poly.SetFormat(Format::EVALUATION);
                for (std::uint64_t l = 0; l < pkg.layout.num_limbs; ++l) {
                    const auto &v = poly.GetElementAtIndex(l).GetValues();
                    for (std::uint64_t i = 0; i < N; ++i) {
                        if (pkg.data[((l * n + t) * 2 + c) * N + i] != v[i].ConvertToInt<std::uint64_t>()) {
                            CHECK(false);
                            return;
                        }
                    }
                }
            }
        }
        // Unpacking reproduces the ciphertexts exactly.
        const auto back = f.packer.unpack_ciphertexts(pkg);
        CHECK(f.packer.pack_ciphertexts(back, PackageKind::InputCiphertexts, m, n).data == pkg.data);
    });

    run("matmul: one chunk per column", [&] { check_matmul(f, 200, 9, 5, false, rng, out_dir, "small"); });
    run("matmul: m > N (two chunks, padded)", [&] { check_matmul(f, N + 37, 4, 3, false, rng); });
    run("matmul: copy packing (partial last group)", [&] {
        check_matmul(f, 196, 6, 11, true, rng, out_dir, "copy"); // 5 copies, groups of 5,5,1
    });
    run("matmul: dense layer (m = 1, copy packing)", [&] { check_matmul(f, 1, 8, N + 3, true, rng); });

    run("file round trip and validation", [&] {
        const std::uint64_t m = 30, n = 4, k = 3;
        const auto X = random_matrix(m, n, f.packer.plain_modulus(), rng);
        const auto W = random_matrix(n, k, f.packer.plain_modulus(), rng);
        const auto in = f.packer.pack_inputs(X, m, n);
        const auto w = f.packer.pack_weights(W, n, k);
        const std::string path = "he_packer_roundtrip.pkg";
        write_package(in, path);
        const auto back = read_package(path);
        CHECK(back.data == in.data && back.moduli == in.moduli && back.kind == in.kind);
        CHECK(back.matrix_rows == m && back.matrix_cols == n && back.copies == 1);
        write_package(w, path);
        CHECK(read_package(path).data == w.data);
        { // truncate
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out << "HEPACKLM";
        }
        CHECK(throws([&] { read_package(path); }));
        std::remove(path.c_str());

        auto bad = in;
        bad.data[5] = bad.moduli[0]; // unreduced residue
        CHECK(throws([&] { bad.validate(); }));
        CHECK(throws([&] { make_result_package(in, in); }));
        auto wrong_inner = f.packer.pack_weights(random_matrix(n + 1, k, f.packer.plain_modulus(), rng), n + 1, k);
        CHECK(throws([&] { reference_matmul(in, wrong_inner); }));
    });

    run("input validation", [&] {
        const auto t = static_cast<std::int64_t>(f.packer.plain_modulus());
        CHECK(throws([&] { f.packer.pack_inputs({1, 2, 3}, 2, 2); }));
        CHECK(throws([&] { f.packer.pack_inputs({0, t / 2 + 1}, 1, 2); }));
        CHECK(throws([&] { f.packer.pack_inputs({}, 0, 2); }));
        CHECK(throws([&] { f.packer.pack_weights({1, 2}, 1, 2, N); })); // copy_rows > N/2
        CHECK(!throws([&] { f.packer.pack_inputs({-(t / 2), t / 2}, 1, 2); }));
    });

    run("default parameters (N = 16384, 128-bit)", [&] {
        Fixture d{ContextConfig()};
        std::cout << "  default context: N = " << d.packer.ring_dim() << ", L = " << d.packer.num_limbs()
                  << ", moduli bits =";
        for (auto q : d.packer.moduli()) std::cout << " " << (64 - __builtin_clzll(q));
        std::cout << std::endl;
        CHECK(d.packer.ring_dim() == 16384);
        check_matmul(d, 196, 3, 4, true, rng);
    });

    std::cout << (g_failures ? "FAILED" : "ALL PASSED") << " (" << g_failures << " failed checks)\n";
    return g_failures ? 1 : 0;
}
