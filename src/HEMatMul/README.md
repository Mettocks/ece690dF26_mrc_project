# HEMatMul: Sources for performing Matrix Mutliplication using Homomorphic Encryption
This directory contains the operations for performing the matrix multiplication using the BFV homomorphic encryption scheme. 

## Theory

### Matrix Mult (MatMul)
Given two matricies, $A$ and $B$, where A is a $m \times n$ matrix and B is a $n \times k$ matrix, the matrix multiplication results in a matrix, $Y$, which is a $m \times k$ matrix. The elements of $Y$, where $y_{i, j}$ is the matrix element where $i = 1, \dots , m$ and $j = 1, \dots , k$:

$$
y_{i, j} = \sum_{l=1}^{n} a_{i,l}b_{l,j}
$$

In another way of thinking, this can be 

#### Side note: why MatMul matters in the context of CNNs
Convolution layers in a neural network can be converted into a matrix multiplication. This is done through an algorithm commonly known as 'im2col' (and also 'im2row', although usually this is refered to im2col as well). The conversion from layer parameters and inputs to their respective matricies are described in further detail in 'src/model' directory, but it is briefly covered here.

<!-- this explanation of the sliding window stuff is stupid. TODO: fix -->
<!-- In the 'sliding window' view of convolution, each weight kernel is passed 'over' the input image. When done like this, the kernel's values are multiplied element wise and then summed (i.e. an innerproduct) with the associated image 'patch'. For example, if a $3\times 3$ weight kernel is applied to a $128 \times 128$ input, the first patch of $3\times 3$ extracted from the input is centered around the first element of the input, with the surrounding 9 tiles around it extracted. We then extract a patch  -->
In brief, the im2col algorithim is as follows. Given an input (i.e. an image), we extract patches of 

### Packing scheme to avoid using HE Rotations:

Consider that $Y$ can be represented as:

$$
Y = \begin{bmatrix}
 a_{11}b_{11} +\cdots + a_{1n}b_{n1} & a_{11}b_{12} +\cdots + a_{1n}b_{n2} & \cdots & a_{11}b_{1k} +\cdots + a_{1n}b_{nk} \\
 a_{21}b_{11} +\cdots + a_{2n}b_{n1} & a_{21}b_{12} +\cdots + a_{2n}b_{n2} & \cdots & a_{21}b_{1k} +\cdots + a_{2n}b_{nk} \\
\vdots & \vdots & \ddots & \vdots \\
 a_{m1}b_{11} +\cdots + a_{mn}b_{n1} & a_{m1}b_{12} +\cdots + a_{mn}b_{n2} & \cdots & a_{m1}b_{1k} +\cdots + a_{mn}b_{nk} \\
\end{bmatrix} 
$$

Notice here, that each column has the same element of $b$ being multiplied by itself. For example the first column of C:


$$
Y_{1} = \begin{bmatrix}
a_{11}b_{11} +\cdots + a_{1n}b_{n1} \\
a_{21}b_{11} +\cdots + a_{2n}b_{n1} \\
\vdots \\
a_{m1}b_{11} +\cdots + a_{mn}b_{n1} 
\end{bmatrix}
$$

The first term in each row has a common term of $b$. We can factor this out of each term:


$$
Y_{1} =
b_{11} \cdot
\begin{bmatrix}
    a_{11} \\
    a_{21} \\
    \vdots \\
    a_{m1}
\end{bmatrix}
+
b_{21} \cdot
\begin{bmatrix}
    a_{12} \\
    a_{22} \\
    \vdots \\
    a_{m2}
\end{bmatrix}
+
\cdots
+
b_{21} \cdot
\begin{bmatrix}
    a_{1n} \\
    a_{2n} \\
    \vdots \\
    a_{mn}
\end{bmatrix}
$$

And we can do this similarly for the other columns, generalized:

$$
Y_{l} =
b_{1l} \cdot
\begin{bmatrix}
    a_{11} \\
    a_{21} \\
    \vdots \\
    a_{m1}
\end{bmatrix}
+
b_{2l} \cdot
\begin{bmatrix}
    a_{12} \\
    a_{22} \\
    \vdots \\
    a_{m2}
\end{bmatrix}
+
\cdots
+
b_{2l} \cdot
\begin{bmatrix}
    a_{1n} \\
    a_{2n} \\
    \vdots \\
    a_{mn}
\end{bmatrix}
$$

Where $Y_{l}$ being a column vector of the full $Y$, with $Y$ being represented as:

$$
Y =     
    \left[ \begin{array}{c|c|c|c}
            & & & \\
            & & & \\
            & & & \\
            Y_{0} & Y_{1} & \cdots & Y_{k} \\
            & & & \\
            & & & \\
            & & &
     \end{array} \right]
$$

### Utilizing HE constructs
Usefully, we can utilize this identity:

$$
b_{1l} \cdot
\begin{bmatrix}
    a_{11} \\
    a_{21} \\
    \vdots \\
    a_{m1}
\end{bmatrix} = 
\begin{bmatrix}
    b_{1l} \\
    b_{1l} \\
    \vdots \\
    b_{1l}
\end{bmatrix} \circ
\begin{bmatrix}
    a_{11} \\
    a_{21} \\
    \vdots \\
    a_{m1}
\end{bmatrix} =
\begin{bmatrix}
    b_{1l}a_{11} \\
    b_{1l}a_{21} \\
    \vdots \\
    b_{1l}a_{m1}
\end{bmatrix}
$$


Where $\circ$ represents the Hadamard Operator, which is an elementwise multiplication between two vectors of the same size.

This useful in the context of the BFV scheme as the Polynomial multiplications of ciphertext-plaintext multiplications (and ciphertext-ciphertext multiplications, although not of concern here) are overlying a elementwise multiplication. Given that $\mathcal{E}(\cdot)$ is the HE encryption* function, given some vector $\vec{v}$

$$
\mathcal{E}(\vec{v}) = C_{\vec{v}}(x)  
$$

Where $C_{\vec{v}}(x)$ is the polynomial representation of data vector $\vec{v}$. If we have another vector $\vec{p}$ similarly encrypted into $C_{\vec{p}}(x)$, the ismorphic equivelence is:

$$
C_{\vec{v}}(x) \cdot C_{\vec{p}}(x) = \vec{v} \circ \vec{p}
$$

In short: multiplication of the two polynomials, where those polynomials are the encrypted data, is equivelent to the elementwise multiplication of their underlying vectors.

*Note that this is abstracting away a lot of details of the HE scheme at the moment, like how the polynomial is constructed, polynomial degree, encryption modulus, NTT, etc. This will be described further below. For now assume that the function transforms a vector into a polynomial.

### Consequences for sizing foot print

TODO: Packing methods


## Directory Information
The following contains the general overview of what the source code here provides. Each subdirectory has more details as well as available functions

### BFV Scheme and Primitives used

The BFV scheme is an HE scheme that is compatible with many HE libraries, including SEAL and OpenFHE.

The particular BFV primitives offered here operations are:
- Data Vector to Plaintext Batch Encoding and Decoding (Information on implementation located in the 'client' subdirectory)
- Plaintext to Ciphertext Encryption and Decryption (Information on implementation located in the 'client' subdirectory)
- Ciphertext-Plaintext Multiplication (Partially described above, see 'server' subdirectory for more info)
- Ciphertext-Ciphertext Addition (also partially described above, see 'server' subdirectory for more info)

There is a presumption that most vectors will be in their NTT form before it reaches the server.

### Internal Utilities
Modular Multiplication via Barett Reduction


### Packing Utilities
The Packing subdirectory is used to define utilities used by both client and server to construct and deconstruct sets of plaintexts and ciphertexts

The packer (C++, OpenFHE BFV-RNS) encrypts the columns of the im2col input and encodes the weights, then stores their RNS limbs in one limb-major buffer split into AXI-width tiles. See `packing/README.md` for the layout, file format and build steps.

### Client (`client/hemm_client.py`)
`HEMMClient` owns the BFV-RNS context and key pair. It works only on integer matrices and packages, and knows nothing about the model. Turning a layer into a matrix (im2col), quantizing to integers and reshaping the result are the caller's job.

```python
from src.HEMatMul.client.hemm_client import HEMMClient, HEParams

client = HEMMClient(HEParams())        # N = 16384, t = 65537, 128-bit; or HEMMClient.load("keys/")
client.export_public("keys_public/")   # context + public key + params for the server
x_pkg = client.encrypt(X)              # X: int m x n, |x| < t/2  -> input HEPackage
plan = client.plan(m, n, k)            # ciphertext counts, copy packing choice
Y = client.decrypt(y_pkg)              # result HEPackage (or a .pkg path) -> int64 m x k
client.save("keys/")                   # includes the secret key (written with mode 600)
```

Results are $XW \bmod t$, centered in $(-t/2, t/2)$, so the caller must keep every product entry inside that range (`client.max_abs`). With `encrypt(X, copy_pack=True)` the server must encode its weights with `copy_rows = m`.

Both the client and the server are thin wrappers over the compiled `_hemm` module (`bindings/hemm_bindings.cpp`, pybind11). Things they share (`HEParams`, the names of the exported key files, loading `_hemm`) live in `he_common.py`.

### Server (`server/hemm_server.py`)
`HEMMServer` never holds the secret key. It loads the client's public export and encodes each weight matrix once as BFV plaintexts. It keeps those in memory under a name the caller chooses, then multiplies them into incoming input packages.

```python
from src.HEMatMul.server.hemm_server import HEMMServer

server = HEMMServer.from_public("keys_public/")    # or HEMMServer.from_client(client) in one process
server.store_weights("layer3", W)                  # W: int n x k; copy_rows=m if the client copy-packs
y_pkg = server.multiply("layer3", x_pkg)           # input HEPackage (or .pkg path) -> result HEPackage
server.weight_package("layer3", "w.pkg")           # the plaintexts in the package layout, e.g. for an accelerator
server.save_weights("weights/")                    # stores the int matrices; load_weights re-encodes them
```

The product is plain OpenFHE with no acceleration: for every output group $g$ and row chunk $b$, `EvalMult(ct[j, b], pt[g, j])` summed with `EvalAdd` over $j$. This lives in `packing/src/he_server.cpp`, and `tests/test_hemm_server.py` checks that it matches `reference_matmul` word for word.

**Memory:** every weight is broadcast across a whole plaintext. A weight set therefore holds $n \lceil k / \text{copies} \rceil$ plaintexts of $N L \cdot 8$ bytes each (256 KiB with the defaults). A full-size VGG16 conv such as $n = 576, k = 64$ needs about 9 GiB. Check `server.plaintext_bytes(n, k, copy_rows)` before storing a layer.

### Building the Python module
1. Install OpenFHE v1.6.1 to a prefix. On the dev machine it lives outside the repo, in `../third_party/openfhe`. See `packing/README.md` for the commands, with `-DCMAKE_INSTALL_PREFIX=<prefix>`.
2. Install pybind11 into the venv: `pip install pybind11`.
3. From the repository root:

```sh
cmake -S src/HEMatMul/bindings -B build/hemm \
      -DOpenFHE_DIR=<prefix>/lib/OpenFHE \
      -Dpybind11_DIR=$(.venv/bin/python -m pybind11 --cmakedir) \
      -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build/hemm -j
```

This writes `src/HEMatMul/_hemm*.so` (git-ignored, with an rpath to OpenFHE) and also builds the packer's C++ tests (`build/hemm/packing/test_he_packer`). Use CMake 3.16 or newer. On the dev machine the Xilinx `cmake` on `PATH` is too old, so call `/usr/bin/cmake`. `tests/test_hemm_client.py` is skipped until the module is built.

### Other utilities
Fast Negacyclic Number Theoretic Transform (NTT)
Fast Inverse Negacyclic Number Theoretic Transform (iNTT)

