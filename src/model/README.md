# model
This directory is meant to hold python code relating to the model and any retraing done due to pruning

## Files
- `model.py`: VGG16 with torchvision's default ImageNet weights (`VGG16_Weights.DEFAULT`), its preprocessing transform, and `conv_layers()`, which lists every Conv2d with the input/output shape it sees.
- `im2col.py`: turns each Conv2d into one matrix multiplication, $Y = X' W' + b$.
- `quantize.py`: encodes the conv layers to integers for BFV and runs them with integer arithmetic only (see below). Driven by `misc/he_encode_model.ipynb`.

Run from the repository root:

```
pip install -r requirements.txt
python -m src.model.model                    # print VGG16 and each conv layer's im2col sizes
python -m src.model.model --image cat.jpg    # top-5 ImageNet classes for an image
python -m pytest                             # im2col == Conv2d checks
```

The first run downloads the pretrained weights (~528 MB) to `~/.cache/torch`. `--no-weights` / `load_vgg16(pretrained=False)` skips this and uses random weights.

## im2col
For a conv layer with input $x$ of shape $C_{in} \times H \times W$, kernel $k_h \times k_w$ and $C_{out}$ filters:

| Matrix | Shape | Meaning |
|---|---|---|
| $X'$ | $M \times K$ | one row per output pixel, $M = H_{out} W_{out}$; one column per kernel tap, $K = C_{in} k_h k_w$ |
| $W'$ | $K \times C$ | one column per filter, $C = C_{out}$ |
| $Y = X'W' + b$ | $M \times C$ | column $c$ is output channel $c$, flattened row-major |

Indexing (same as PyTorch's weight layout and `F.unfold`):

- row $m = o_h W_{out} + o_w$
- column $k = c_i k_h k_w + i k_w + j$
- $X'[m, k] = x_{pad}[c_i,\ o_h s_h + i d_h,\ o_w s_w + j d_w]$
- $W'[k, c_o] = \text{weight}[c_o, c_i, i, j]$

This is the $[M, K] \times [K, C]$ layout the HE packing in `src/HEMatMul` works on: the client encrypts the columns of $X'$ and the server holds $W'$ in plaintext.

Main functions:
- `im2col(x, kernel_size, stride, padding, dilation)` gives $X'$ as `[N, M, K]`.
- `weight_matrix(conv)` gives $W'$ as `[K, C]`.
- `conv_matrices(conv, x)` gives $X'$, $W'$, the bias and the output size.
- `conv2d_im2col(conv, x)` computes the layer as a matmul and reshapes back to `[N, C, H_out, W_out]`.
- `matrix_shape(conv, input_shape)` gives $(M, K, C)$ without building anything.
- `to_im2col(model)` swaps every Conv2d for an `Im2ColConv2d` that shares its weights, so the whole network runs on im2col matmuls.

VGG16 at 224x224 (all convs are 3x3, stride 1, padding 1):

| Layer | M | K | C |
|---|---|---|---|
| features.0 | 50176 | 27 | 64 |
| features.2 | 50176 | 576 | 64 |
| features.5 | 12544 | 576 | 128 |
| features.7 | 12544 | 1152 | 128 |
| features.10 | 3136 | 1152 | 256 |
| features.12, .14 | 3136 | 2304 | 256 |
| features.17 | 784 | 2304 | 512 |
| features.19, .21 | 784 | 4608 | 512 |
| features.24, .26, .28 | 196 | 4608 | 512 |

Grouped convolutions and non-zero padding modes are not supported (VGG16 uses neither).

## Integer encoding for BFV (`quantize.py`)
BFV works on integers mod the plaintext modulus $t$, and OpenFHE decrypts to $(-t/2, t/2)$. What has to fit is the accumulated product $X'_q W'_q + b_q$, not the operands: with $K$ up to 4608, even 4-bit operands can overflow $t = 65537$.

Measured with OpenFHE (N = 16384, depth 1, 128-bit): any $t$ up to about $2^{40}$ gives the same 2-limb, 525 KB ciphertext and decrypts a 4608-term ct×pt accumulation exactly, and the slot count (so the ciphertext count) does not depend on $t$. The default is therefore int8 activations and weights with $t$ = `bfv_plain_modulus(30)` = 1073872897; set `HEParams(plain_modulus=...)` to match.

- `calibrate(model, batches)`: per-conv input ranges from real data.
- `quantize_model(model, ranges, QuantConfig(...))`: per-channel symmetric weights, per-layer activation scales, integer bias, fixed-point requantization, BatchNorm folded. Returns a dict with one entry per conv; `weight_q` is $W'$ as `[K, C]` int32 for the packer.
- `run_features_int(encoded, x)` / `forward_int(model, encoded, x)`: integer conv (int64 im2col matmul) with ReLU, max-pool and requantization on integers; the accumulator is reduced mod $t$ as HE would, and `stats` counts any wraps. FC layers stay fp32.
- `accumulator_bound`, `bound_report`, `min_plain_modulus_bits`: the guaranteed worst-case $|acc|$ per channel and the $t$ it needs.
- `export_encoded` / `load_encoded`: save and load (`weights_only=True`).
