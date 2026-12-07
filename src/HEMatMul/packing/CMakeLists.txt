cmake_minimum_required(VERSION 3.16.3)
project(he_packing CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Layout, file I/O and the reference kernel need only the standard library.
# An FPGA/Vitis host can build just this target (-DHE_PACKING_IO_ONLY=ON).
add_library(he_package STATIC src/he_package.cpp)
target_include_directories(he_package PUBLIC include)
target_compile_options(he_package PRIVATE -Wall -Wextra)

option(HE_PACKING_IO_ONLY "Build only the OpenFHE-free layout/I/O library" OFF)
if(HE_PACKING_IO_ONLY)
    return()
endif()

# OpenFHE (https://github.com/openfheorg/openfhe-development), installed with
# `make install`. Point CMake at it with -DOpenFHE_DIR=<prefix>/lib/OpenFHE
# or -DCMAKE_PREFIX_PATH=<prefix> if it is not in a default location.
find_package(OpenFHE CONFIG REQUIRED)
message(STATUS "OpenFHE ${BASE_OPENFHE_VERSION} at ${OpenFHE_INCLUDE}")

set(OPENFHE_INCLUDES
    ${OPENMP_INCLUDES}
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/third-party/include
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe)
separate_arguments(OPENFHE_CXX_FLAGS UNIX_COMMAND "${OpenFHE_CXX_FLAGS}")

add_library(he_packer STATIC src/he_packer.cpp src/he_server.cpp)
target_include_directories(he_packer PUBLIC include ${OPENFHE_INCLUDES})
target_compile_options(he_packer PUBLIC ${OPENFHE_CXX_FLAGS})
target_link_directories(he_packer PUBLIC ${OpenFHE_LIBDIR} ${OPENMP_LIBRARIES})
target_link_libraries(he_packer PUBLIC he_package ${OpenFHE_SHARED_LIBRARIES})
if(OpenFHE_EXE_LINKER_FLAGS)
    separate_arguments(OPENFHE_LINK_FLAGS UNIX_COMMAND "${OpenFHE_EXE_LINKER_FLAGS}")
    target_link_options(he_packer PUBLIC ${OPENFHE_LINK_FLAGS})
endif()

add_executable(test_he_packer tests/test_he_packer.cpp)
target_link_libraries(test_he_packer PRIVATE he_packer)

enable_testing()
add_test(NAME test_he_packer COMMAND test_he_packer)
