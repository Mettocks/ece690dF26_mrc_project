# syntax=docker/dockerfile:1
#
# Builds everything native the AUP-ZU3 board needs, for linux/arm64, on an x86
# machine (buildx + QEMU). Driven by mrc_board.sh build; see README.md.
#
#   toolchain  Ubuntu (same release as the PYNQ image) + compilers + Python dev
#   openfhe    OpenFHE C++ (shared libs, OpenMP) installed to /opt/openfhe
#   hemm       the repo's packer (src/HEMatMul/packing) and the _hemm module
#   artifacts  only the files to ship: FROM scratch, exported with --output
#
# The repo's src/HEMatMul comes in as the named build context "hemm_src", so
# the rest of the repo (models, runs) is never sent to the builder.

ARG BASE_IMAGE=ubuntu:22.04

# Extra CA certificates (*.crt) for networks behind a TLS-inspecting proxy.
# mrc_board.sh replaces this empty stage with --build-context extra_ca=<dir>.
FROM scratch AS extra_ca

FROM ${BASE_IMAGE} AS toolchain
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates patchelf file \
        python3 python3-dev python3-pip python3-venv libgomp1 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=extra_ca . /usr/local/share/ca-certificates/extra/
RUN update-ca-certificates >/dev/null
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
ARG PYBIND11_SPEC="pybind11>=2.11"
RUN python3 -m pip install --no-cache-dir "${PYBIND11_SPEC}"

FROM toolchain AS openfhe
ARG OPENFHE_VERSION=v1.6.1
ARG JOBS=0
# e.g. "-mcpu=cortex-a53" to tune for the board's cores. Empty = generic armv8-a,
# which runs on any arm64 machine (including the QEMU build itself).
ARG EXTRA_CXX_FLAGS=""
RUN git clone --depth 1 --branch "${OPENFHE_VERSION}" \
        https://github.com/openfheorg/openfhe-development.git /tmp/openfhe \
 && cmake -S /tmp/openfhe -B /tmp/openfhe-build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/opt/openfhe \
        -DCMAKE_CXX_FLAGS="${EXTRA_CXX_FLAGS}" \
        -DBUILD_UNITTESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
        -DBUILD_STATIC=OFF -DBUILD_SHARED=ON \
        -DWITH_OPENMP=ON -DWITH_NATIVEOPT=OFF \
 && j="${JOBS}"; [ "$j" -gt 0 ] 2>/dev/null || j="$(nproc)"; \
    cmake --build /tmp/openfhe-build -j "$j" \
 && cmake --install /tmp/openfhe-build \
 && rm -rf /tmp/openfhe /tmp/openfhe-build

FROM openfhe AS hemm
ARG JOBS=0
ARG EXTRA_CXX_FLAGS=""
ARG OPENFHE_VERSION=v1.6.1
ARG NUMPY_SPEC="numpy<2"
COPY --from=hemm_src . /work/src/HEMatMul
RUN rm -f /work/src/HEMatMul/_hemm*.so \
 && cmake -S /work/src/HEMatMul/bindings -B /work/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS="${EXTRA_CXX_FLAGS}" \
        -DOpenFHE_DIR=/opt/openfhe/lib/OpenFHE \
        -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" \
        -DPython_EXECUTABLE="$(command -v python3)" \
        -DHEMM_PYTHON_OUTPUT_DIR=/work/out \
 && j="${JOBS}"; [ "$j" -gt 0 ] 2>/dev/null || j="$(nproc)"; \
    cmake --build /work/build -j "$j"
# Lay out what ships. On the board the bundle is
#   <root>/native/lib/        OpenFHE + libgomp shared libraries
#   <root>/native/bin/        test_he_packer (C++ self-test)
#   <root>/repo/src/HEMatMul/_hemm*.so
# so _hemm finds the libraries at $ORIGIN/../../../native/lib with no
# LD_LIBRARY_PATH, and the libraries find each other at $ORIGIN.
RUN set -eu; mkdir -p /stage/native/lib /stage/native/bin /stage/hemm /stage/wheels \
 && cp -a /opt/openfhe/lib/libOPENFHE*.so* /stage/native/lib/ \
 && cp -aL "$(gcc -print-file-name=libgomp.so.1)" /stage/native/lib/libgomp.so.1 \
 && for f in /stage/native/lib/*.so*; do [ -L "$f" ] || patchelf --set-rpath '$ORIGIN' "$f"; done \
 && cp /work/out/_hemm*.so /stage/hemm/ \
 && patchelf --set-rpath '$ORIGIN/../../../native/lib:$ORIGIN' /stage/hemm/_hemm*.so \
 && cp /work/build/packing/test_he_packer /stage/native/bin/ \
 && patchelf --set-rpath '$ORIGIN/../lib' /stage/native/bin/test_he_packer \
 && python3 -m pip download --no-cache-dir --only-binary=:all: -d /stage/wheels "${NUMPY_SPEC}" \
 && { echo "arch=$(uname -m)"; \
      echo "base=$(. /etc/os-release; echo "$PRETTY_NAME")"; \
      echo "glibc=$(ldd --version | head -1 | awk '{print $NF}')"; \
      echo "gcc=$(gcc -dumpfullversion)"; \
      echo "python=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"; \
      echo "python_ext_suffix=$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"; \
      echo "openfhe=${OPENFHE_VERSION}"; \
      echo "pybind11=$(python3 -m pybind11 --version)"; \
      echo "extra_cxx_flags=${EXTRA_CXX_FLAGS}"; \
      echo "numpy_wheel=$(ls /stage/wheels)"; \
    } > /stage/build-info.txt \
 && cat /stage/build-info.txt

FROM scratch AS artifacts
COPY --from=hemm /stage/ /
