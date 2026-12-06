cmake_minimum_required(VERSION 3.16.3)
project(hemm_python CXX)

# Builds the _hemm Python module (pybind11) on top of ../packing.
#
#   cmake -S src/HEMatMul/bindings -B build/hemm \
#         -DOpenFHE_DIR=<prefix>/lib/OpenFHE \
#         -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
#   cmake --build build/hemm -j
#
# The module is written next to src/HEMatMul/__init__.py so that
# `from src.HEMatMul import _hemm` works without installing anything.

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)  # The static packer libs go into a shared module.
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenFHE CONFIG REQUIRED)
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../packing ${CMAKE_CURRENT_BINARY_DIR}/packing)

pybind11_add_module(_hemm hemm_bindings.cpp)
target_link_libraries(_hemm PRIVATE he_packer)

set(HEMM_PYTHON_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "Where _hemm*.so is written")
set_target_properties(_hemm PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${HEMM_PYTHON_OUTPUT_DIR}"
    # Find the OpenFHE shared libraries without LD_LIBRARY_PATH.
    BUILD_RPATH "${OpenFHE_LIBDIR}"
    INSTALL_RPATH "${OpenFHE_LIBDIR}")
