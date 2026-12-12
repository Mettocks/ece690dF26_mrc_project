/***
 * _hemm: Python bindings for the OpenFHE BFV-RNS im2col packer (../packing).
 *
 * Exposes only what the HE matrix-multiplication flow needs:
 *   Context     BFV-RNS crypto context (create, key generation, serialization)
 *   PublicKey / SecretKey   opaque OpenFHE keys (serialization only)
 *   Packer      encrypt + pack X (m x n), encode + pack W (n x k), decrypt packages
 *   WeightPlaintexts   encoded W kept in memory by the server
 *   evaluate_matmul    the server product with OpenFHE EvalMult / EvalAdd
 *   reference_matmul, copy_count
 *
 * Packages cross the boundary as plain dicts whose keys are the fields of
 * src/HEMatMul/packing/packing.py:HEPackage ("data" is a (L, T, C, N) uint64
 * array). Going into C++, any object with those attributes is accepted.
 * Matrices are 2-D int64 NumPy arrays. C++ std::invalid_argument errors
 * surface as Python ValueError.
 */
#include "he_package.hpp"
#include "he_packer.hpp"
#include "he_server.hpp"

#include "openfhe.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/bfvrns/bfvrns-ser.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace hemm;

namespace {

using Int64Matrix = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using Uint64Array = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>;

struct HEPublicKeyHandle { PublicKey<DCRTPoly> key; };
struct HESecretKeyHandle { PrivateKey<DCRTPoly> key; };
struct HEContextHandle { CryptoContext<DCRTPoly> cc; };

lbcrypto::SecurityLevel parse_security(const std::string &name)
{
    if (name == "128_classic") return lbcrypto::HEStd_128_classic;
    if (name == "192_classic") return lbcrypto::HEStd_192_classic;
    if (name == "256_classic") return lbcrypto::HEStd_256_classic;
    if (name == "none") return lbcrypto::HEStd_NotSet;  // Tests only: no security.
    throw std::invalid_argument("security must be 128_classic, 192_classic, 256_classic or none");
}

template <typename T>
void save_object(const T &obj, const std::string &path)
{
    if (!lbcrypto::Serial::SerializeToFile(path, obj, lbcrypto::SerType::BINARY))
        throw std::runtime_error("could not write " + path);
}

template <typename T>
T load_object(const std::string &path)
{
    T obj;
    if (!lbcrypto::Serial::DeserializeFromFile(path, obj, lbcrypto::SerType::BINARY))
        throw std::runtime_error("could not read " + path);
    return obj;
}

// Hand a std::vector to NumPy without copying it.
Uint64Array to_numpy(std::vector<std::uint64_t> &&words, std::vector<py::ssize_t> shape)
{
    auto *owned = new std::vector<std::uint64_t>(std::move(words));
    py::capsule free_when_done(owned, [](void *p) { delete static_cast<std::vector<std::uint64_t> *>(p); });
    return Uint64Array(shape, owned->data(), free_when_done);
}

py::dict package_to_dict(HEPackage &&p)
{
    const auto &l = p.layout;
    py::dict d;
    d["kind"] = static_cast<std::uint64_t>(p.kind);
    d["ring_dim"] = l.ring_dim;
    d["num_limbs"] = l.num_limbs;
    d["num_objects"] = l.num_objects;
    d["num_components"] = l.num_components;
    d["axis_width_bits"] = l.axis_width_bits;
    d["matrix_rows"] = p.matrix_rows;
    d["matrix_cols"] = p.matrix_cols;
    d["chunks_per_column"] = p.chunks_per_column;
    d["copies"] = p.copies;
    d["plain_modulus"] = p.plain_modulus;
    d["moduli"] = to_numpy(std::move(p.moduli), {static_cast<py::ssize_t>(l.num_limbs)});
    d["data"] = to_numpy(std::move(p.data),
                         {static_cast<py::ssize_t>(l.num_limbs), static_cast<py::ssize_t>(l.num_objects),
                          static_cast<py::ssize_t>(l.num_components), static_cast<py::ssize_t>(l.ring_dim)});
    return d;
}

// Accepts a dict (as returned above) or an object with the same attributes.
HEPackage package_from_py(const py::handle &obj)
{
    auto get = [&](const char *name) -> py::object {
        if (py::isinstance<py::dict>(obj)) return py::reinterpret_borrow<py::dict>(obj)[name];
        return obj.attr(name);
    };
    HEPackage p;
    p.kind = static_cast<PackageKind>(py::int_(get("kind")).cast<std::uint64_t>());
    p.layout.ring_dim = get("ring_dim").cast<std::uint64_t>();
    p.layout.num_limbs = get("num_limbs").cast<std::uint64_t>();
    p.layout.num_objects = get("num_objects").cast<std::uint64_t>();
    p.layout.num_components = get("num_components").cast<std::uint64_t>();
    p.layout.axis_width_bits = get("axis_width_bits").cast<std::uint64_t>();
    p.matrix_rows = get("matrix_rows").cast<std::uint64_t>();
    p.matrix_cols = get("matrix_cols").cast<std::uint64_t>();
    p.chunks_per_column = get("chunks_per_column").cast<std::uint64_t>();
    p.copies = get("copies").cast<std::uint64_t>();
    p.plain_modulus = get("plain_modulus").cast<std::uint64_t>();
    auto moduli = get("moduli").cast<Uint64Array>();
    p.moduli.assign(moduli.data(), moduli.data() + moduli.size());
    auto data = get("data").cast<Uint64Array>();
    if (static_cast<std::uint64_t>(data.size()) != p.layout.total_words())
        throw std::invalid_argument("package data size does not match its layout");
    p.data.assign(data.data(), data.data() + data.size());
    p.validate();
    return p;
}

std::vector<std::int64_t> flatten(const Int64Matrix &M, std::uint64_t &rows, std::uint64_t &cols)
{
    if (M.ndim() != 2) throw std::invalid_argument("expected a 2-D matrix");
    rows = M.shape(0);
    cols = M.shape(1);
    return std::vector<std::int64_t>(M.data(), M.data() + M.size());
}

Int64Matrix to_matrix(std::vector<std::int64_t> &&v, std::uint64_t rows, std::uint64_t cols)
{
    Int64Matrix out({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
    std::copy(v.begin(), v.end(), out.mutable_data());
    return out;
}

} // namespace

PYBIND11_MODULE(_hemm, m)
{
    m.doc() = "OpenFHE BFV-RNS im2col packer (see src/HEMatMul/packing/README.md)";
    py::register_exception<std::runtime_error>(m, "HEError", PyExc_RuntimeError);

    py::class_<HEPublicKeyHandle>(m, "PublicKey")
        .def("save", [](const HEPublicKeyHandle &k, const std::string &path) { save_object(k.key, path); })
        .def_static("load", [](const std::string &path) {
            return HEPublicKeyHandle{load_object<PublicKey<DCRTPoly>>(path)};
        }, "Load a public key; its Context must be loaded first.");

    py::class_<HESecretKeyHandle>(m, "SecretKey")
        .def("save", [](const HESecretKeyHandle &k, const std::string &path) { save_object(k.key, path); })
        .def_static("load", [](const std::string &path) {
            return HESecretKeyHandle{load_object<PrivateKey<DCRTPoly>>(path)};
        }, "Load a secret key; its Context must be loaded first.");

    py::class_<HEContextHandle>(m, "Context")
        .def_static("create", [](std::uint32_t ring_dim, std::uint64_t plain_modulus,
                                 std::uint32_t multiplicative_depth, std::uint32_t scaling_mod_size,
                                 const std::string &security) {
            ContextConfig c;
            c.ring_dim = ring_dim;
            c.plain_modulus = plain_modulus;
            c.multiplicative_depth = multiplicative_depth;
            c.scaling_mod_size = scaling_mod_size;
            c.security_level = parse_security(security);
            return HEContextHandle{make_bfv_context(c)};
        }, py::arg("ring_dim") = 16384, py::arg("plain_modulus") = 65537,
           py::arg("multiplicative_depth") = 1, py::arg("scaling_mod_size") = 60,
           py::arg("security") = "128_classic")
        .def_static("load", [](const std::string &path) {
            lbcrypto::CryptoContextFactory<DCRTPoly>::ReleaseAllContexts();
            return HEContextHandle{load_object<CryptoContext<DCRTPoly>>(path)};
        })
        .def("save", [](const HEContextHandle &c, const std::string &path) { save_object(c.cc, path); })
        .def("keygen", [](const HEContextHandle &c) {
            auto keys = c.cc->KeyGen();
            return std::make_pair(HEPublicKeyHandle{keys.publicKey}, HESecretKeyHandle{keys.secretKey});
        }, "Return (public_key, secret_key).")
        .def_property_readonly("ring_dim", [](const HEContextHandle &c) {
            return static_cast<std::uint64_t>(c.cc->GetRingDimension());
        })
        .def_property_readonly("plain_modulus", [](const HEContextHandle &c) {
            return static_cast<std::uint64_t>(c.cc->GetCryptoParameters()->GetPlaintextModulus());
        });

    py::class_<HEIm2colPacker>(m, "Packer")
        .def(py::init([](const HEContextHandle &c, const HEPublicKeyHandle &pk,
                         std::uint64_t axis_width_bits) {
            return HEIm2colPacker(c.cc, pk.key, axis_width_bits);
        }), py::arg("context"), py::arg("public_key"), py::arg("axis_width_bits") = 512)
        .def_property_readonly("ring_dim", &HEIm2colPacker::ring_dim)
        .def_property_readonly("num_limbs", &HEIm2colPacker::num_limbs)
        .def_property_readonly("plain_modulus", &HEIm2colPacker::plain_modulus)
        .def_property_readonly("moduli", &HEIm2colPacker::moduli)
        .def("pack_inputs", [](const HEIm2colPacker &p, const Int64Matrix &X, bool copy_pack) {
            std::uint64_t rows, cols;
            auto x = flatten(X, rows, cols);
            HEPackage pkg;
            {
                py::gil_scoped_release release;
                pkg = p.pack_inputs(x, rows, cols, copy_pack);
            }
            return package_to_dict(std::move(pkg));
        }, py::arg("X"), py::arg("copy_pack") = false,
           "Encrypt the columns of X (m x n, |x| < t/2) and pack them.")
        .def("pack_inputs_timed", [](const HEIm2colPacker &p, const Int64Matrix &X, bool copy_pack) {
            std::uint64_t rows, cols;
            auto x = flatten(X, rows, cols);
            HEPackage pkg;
            InputTimings timings;
            {
                py::gil_scoped_release release;
                pkg = p.pack_inputs(x, rows, cols, copy_pack, &timings);
            }
            py::dict t;
            t["encode_s"] = timings.encode_s;
            t["encrypt_s"] = timings.encrypt_s;
            t["pack_s"] = timings.pack_s;
            return py::make_tuple(package_to_dict(std::move(pkg)), t);
        }, py::arg("X"), py::arg("copy_pack") = false,
           "pack_inputs, plus a dict of seconds spent encoding, encrypting and packing.")
        .def("pack_weights", [](const HEIm2colPacker &p, const Int64Matrix &W, std::uint64_t copy_rows) {
            std::uint64_t rows, cols;
            auto w = flatten(W, rows, cols);
            HEPackage pkg;
            {
                py::gil_scoped_release release;
                pkg = p.pack_weights(w, rows, cols, copy_rows);
            }
            return package_to_dict(std::move(pkg));
        }, py::arg("W"), py::arg("copy_rows") = 0,
           "Encode W (n x k) as plaintexts; copy_rows = m of a copy-packed input.")
        .def("decrypt", [](const HEIm2colPacker &p, const py::object &package, const HESecretKeyHandle &sk) {
            auto pkg = package_from_py(package);
            const auto rows = pkg.matrix_rows, cols = pkg.matrix_cols;
            std::vector<std::int64_t> out;
            {
                py::gil_scoped_release release;
                out = p.decrypt_matrix(pkg, sk.key);
            }
            return to_matrix(std::move(out), rows, cols);
        }, py::arg("package"), py::arg("secret_key"),
           "Decrypt an input or result package to an int64 matrix (centered mod t).");

    py::class_<WeightPlaintexts>(m, "WeightPlaintexts")
        .def(py::init([](const HEIm2colPacker &p, const Int64Matrix &W, std::uint64_t copy_rows) {
            std::uint64_t rows, cols;
            auto w = flatten(W, rows, cols);
            py::gil_scoped_release release;
            return encode_weight_plaintexts(p, w, rows, cols, copy_rows);
        }), py::arg("packer"), py::arg("W"), py::arg("copy_rows") = 0,
           "Encode W (n x k) as BFV plaintexts; copy_rows = m of a copy-packed input.")
        .def_readonly("n", &WeightPlaintexts::n)
        .def_readonly("k", &WeightPlaintexts::k)
        .def_readonly("copy_rows", &WeightPlaintexts::copy_rows)
        .def_readonly("copies", &WeightPlaintexts::copies)
        .def_property_readonly("output_groups", &WeightPlaintexts::output_groups)
        .def_property_readonly("num_plaintexts", [](const WeightPlaintexts &w) { return w.plaintexts.size(); })
        .def("package", [](const WeightPlaintexts &w, const HEIm2colPacker &p) {
            return package_to_dict(pack_weight_plaintexts(p, w));
        }, py::arg("packer"), "The plaintexts as a weight package (limb-major layout).");

    m.def("evaluate_matmul", [](const HEContextHandle &c, const HEIm2colPacker &p, const py::object &inputs,
                                const WeightPlaintexts &w) {
        auto x = package_from_py(inputs);
        HEPackage y;
        {
            py::gil_scoped_release release;
            y = evaluate_matmul(c.cc, p, x, w);
        }
        return package_to_dict(std::move(y));
    }, py::arg("context"), py::arg("packer"), py::arg("inputs"), py::arg("weights"),
       "Result package of X W using OpenFHE EvalMult(ct, pt) and EvalAdd.");
    m.def("reference_matmul", [](const py::object &inputs, const py::object &weights) {
        auto x = package_from_py(inputs);
        auto w = package_from_py(weights);
        HEPackage y;
        {
            py::gil_scoped_release release;
            y = reference_matmul(x, w);
        }
        return package_to_dict(std::move(y));
    }, py::arg("inputs"), py::arg("weights"), "CPU model of the server kernel (C++).");
    m.def("copy_count", &copy_count, py::arg("m"), py::arg("ring_dim"),
          "Copies of an m-row column that fit in one ciphertext (1 if m > N/2).");
}
