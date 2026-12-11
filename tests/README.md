Validation testing

Run `python -m pytest` from the repository root (`pytest.ini` puts the root on the import path). Add `-rs` to see which tests were skipped and why.

For each test, the notes below say what it compares against. A test is only worth trusting if its expected answer comes from somewhere other than the code under test, such as PyTorch, a hand calculation, plain NumPy or OpenFHE itself. Each file also lists what it does **not** check.

---

## `test_model.py`: the baseline VGG16

| Test | What it checks | Compared against |
|---|---|---|
| `test_architecture` | `load_vgg16` returns a model in eval mode. `conv_layers` finds all 13 convs with the right input channels, input height and output channels for a 224×224 image. Every conv is 3×3, stride 1, padding 1. The output is `(1, 1000)`. | A hard-coded table of VGG16's published layer shapes (`VGG16_CONV_SHAPES`). |
| `test_pretrained_weights_load` | Every tensor in the loaded model equals torchvision's official ImageNet weights, and a forward pass gives finite numbers. | torchvision's own copy of the weights. Skipped if the download fails. |

**Not checked:** accuracy. That needs ImageNet; see `scripts/`.

## `test_im2col.py`: convolution as a matrix product

This is the base of the whole HE approach. If im2col is wrong, every encrypted product is wrong too.

| Test | What it checks | Compared against |
|---|---|---|
| `test_tiny_example_by_hand` | A 3×3 input with a 2×2 kernel gives exactly the 4×4 patch matrix you would write by hand. | Hand-written expected matrix. |
| `test_im2col_matches_unfold` | `im2col` equals PyTorch's `F.unfold` **bit for bit** for five kernel/stride/padding/dilation combinations, including non-square ones. | PyTorch `F.unfold`. |
| `test_conv_matches_torch` | `conv2d_im2col` (patches × weight matrix + bias, reshaped) equals `nn.Conv2d` to 1e-12 in float64, with and without bias, for several shapes. | PyTorch `nn.Conv2d`. |
| `test_every_vgg16_conv_layer` | Records the real input and output of each of the 13 VGG16 convs during a normal forward pass. Recomputing each with im2col reproduces the output, and the matrix sizes `(M, K, C)` agree with `matrix_shape` and the real output shape. | The real VGG16 forward pass. |
| `test_vgg16_end_to_end` / `_float64` | Swaps every conv in VGG16 for `Im2ColConv2d` and checks the final logits match the original model (1e-3 in float32, 1e-10 in float64). It also checks that no plain `Conv2d` was left in place. | The unmodified VGG16. |
| `test_weight_matrix_layout` | Column `co` of the weight matrix is filter `co` flattened in (channel, row, col) order. A single entry is checked against its index computed by hand. | Index arithmetic by hand. |

**Not checked:** integer or quantized inputs, which is what HE will actually see.

## `test_pruners.py`: channel-structured pruning

Most tests run on **two** random-weight models: VGG16, and VGG11-BN to cover BatchNorm. They use small 32×32 inputs so they run fast and offline.

| Test | What it checks | Compared against |
|---|---|---|
| `test_ratio_validation` | One ratio per conv is required. Ratios must be in [0, 1). `set_uniform_ratio(skip_first=True)` sets conv 0 to 0. | Expected errors and values. |
| `test_prune_before_finetune_raises` | Calling `finetune` before `prune` fails loudly. | Expected error. |
| `test_zero_ratios_are_identity` | Pruning with every ratio at 0 gives the same outputs as the original model. | The original model. |
| `test_compact_matches_masked_reference` | **The main correctness test.** The pruned model, with physically smaller layers, gives the same outputs as a full-size copy where the test zeroes the removed filters, biases and BatchNorm scale/shift itself. This shows that removing channels and rewiring the next layer (conv inputs, BN, and the first Linear's column blocks) is exactly equivalent to switching those channels off. The ratios cover unpruned layers, a pruned layer followed by an unpruned one, and a pruned last conv. It also checks that the original model's weights are untouched and that the parameter count dropped. | A masked model built separately by the test. |
| `test_channel_counts_and_wiring` | Each conv keeps `C − round(ratio·C)` channels. Each conv's input count equals the previous conv's output count. BN sizes match. `classifier[0].in_features = last channels × 7 × 7`. | Arithmetic on the ratios. |
| `test_keeps_highest_l1_channels` | On a hand-built 4-filter conv with norms 3, 0.5, 1, 2, ratio 0.5 keeps filters [0, 3] in sorted order, and ratio 0.99 still keeps one filter. | Hand-picked weights. |
| `test_finetune_and_evaluate_run` | `finetune` and `evaluate` run on a pruned model and return the expected history and metric fields. | Shapes only: a **smoke test**. |
| `test_checkpoint_roundtrip` | `save_pruned` → `load_pruned` rebuilds the pruned model with its smaller layer shapes and identical outputs, and keeps the metadata. | The in-memory pruned model. |

**Not checked:** that pruning or fine-tuning keeps *accuracy*. That's what the notebooks in `scripts/` measure. The masked-reference test proves that compaction is correct, not that the chosen channels are good ones.

## `test_he_packing.py`: the package file format (Python side)

| Test | What it checks | Compared against |
|---|---|---|
| `test_round_trip_and_layout` | Saving and loading a random package keeps all data. The flat word offsets follow the documented limb-major order `[limb][object][component][coeff]`, and 512-bit tiles are 8 consecutive words. | Offsets computed by hand from the documented layout. |
| `test_rejects_bad_files` | A truncated file or a wrong magic header is rejected. | Expected errors. |
| `test_reference_matmul_small` | The Python server kernel computes `Σ_j input_j · weight_j mod q` for one limb, one output group and one component. | The same sum written out separately in the test. |
| `test_cpp_packages` | Packages written by the **C++** test program (real OpenFHE ciphertexts) load in Python, have residues below their moduli, and the Python kernel reproduces the C++ result word for word. | The C++ packer's output. Skipped unless `HE_PACKAGE_DIR` points at the folder from `build/hemm/packing/test_he_packer <dir>`. |

The C++ test program (`src/HEMatMul/packing/tests/test_he_packer.cpp`) is where the packer is checked against OpenFHE itself. It shows that every packed word equals OpenFHE's limb coefficient, and that the reference kernel matches OpenFHE's own `EvalMult` + `EvalAdd` word for word. See `src/HEMatMul/packing/README.md`.

## `test_hemm_client.py`: encrypt → multiply → decrypt

These use real OpenFHE encryption through the `_hemm` module. Most use N = 1024 with **no security**, for speed. One test uses the real 128-bit N = 16384 parameters. The "server" here is a stand-in: it encodes W with the packer and multiplies with the C++ `reference_matmul`. The real server is tested in `test_hemm_server.py`. Skipped until `_hemm` is built.

| Test | What it checks | Compared against |
|---|---|---|
| `test_parameters` | The context reports the ring dimension, t and `max_abs = (t−1)/2` it was created with. | The requested parameters. |
| `test_encrypt_decrypt_round_trip` | Random X at the full allowed range (±32768) decrypts back to exactly X. Sizes include 1×1, a column that fills exactly one ciphertext (1024 rows), and one that spans 3 ciphertexts (2500 rows). The ciphertext count is n × ⌈m/N⌉. | The original X. |
| `test_matmul_through_packages` | **The end-to-end test.** encrypt(X) → server product with W on packages → decrypt equals `X @ W` from NumPy exactly. Cases: single chunk, multiple chunks (m > N), and copy packing (several output columns per ciphertext, including k = 45, which leaves a partial last group). Ciphertext counts match `client.plan`. | NumPy `X @ W`. |
| `test_product_wraps_mod_t` | A product larger than t/2 comes back wrapped (centered mod t). This documents the overflow behaviour the caller has to avoid. | NumPy product reduced mod t by hand. |
| `test_plan_auto_copy_packing` | `plan` uses copy packing only when m ≤ N/2, and computes copies and result counts correctly (m = 100 → 10 copies → 3 result ciphertexts for k = 25). | Arithmetic by hand. |
| `test_rejects_bad_inputs` | Values out of range, floats (they must be quantized first) and non-2-D inputs are rejected. | Expected errors. |
| `test_save_load_and_files` | Encrypt to a file, save the keys, load a fresh client from disk, and decrypt the file back to X. The secret key file is not readable by group or others. | The original X. |
| `test_export_public_has_no_secret` | The server-facing export contains the public key but not the secret key. | File presence. |
| `test_other_context_is_rejected` | A client with different parameters refuses to decrypt another context's package instead of returning garbage. | Expected error. |
| `test_default_secure_parameters` | With the real defaults (N = 16384, t = 65537, 128-bit), OpenFHE picks 2 RNS limbs and a round trip still works. | The original X. |

**Not checked:**
- Wrong *keys* with the *same* parameters. That gives garbage rather than an error, and nothing can detect it.
- Speed.

## `test_network.py`: sockets and frames

Real TCP connections on localhost, with the server in a thread.

| Test | What it checks | Compared against |
|---|---|---|
| `test_config_defaults_and_env` | The default address is 127.0.0.1:50690. `HE_HOST` / `HE_PORT` override it, explicit arguments override those, and a bad port is rejected. | Expected values. |
| `test_echo_frames_of_many_sizes` | Frames of 0 bytes up to 3 MB come back unchanged. | The bytes sent. |
| `test_multi_part_frame_is_concatenated` | A frame sent as several parts (bytes, memoryview, NumPy array) arrives as their concatenation. | The joined bytes. |
| `test_listen_on_other_interface` | A server bound to 0.0.0.0 accepts a client that connects to 127.0.0.1. | Expected reply. |
| `test_peer_close_and_truncated_frame` | A closed peer raises `ConnectionClosed`, and a frame cut off mid-way says how many bytes arrived. | Expected errors. |
| `test_frame_limit` | Frames over `max_frame` are refused when sending and when the peer announces one. | Expected errors. |
| `test_connect_refused_and_retry` | Connecting to a closed port fails after the retries. | Expected error. |

**Not checked:** other machines, IPv6, slow or lossy links.

## `test_protocol.py`: messages, plan and a full session

Packages here are random residues with N = 64, so these tests check transport and bookkeeping, not encryption. The server's compute step is the Python `reference_matmul`.

| Test | What it checks | Compared against |
|---|---|---|
| `test_message_round_trip_and_alignment` | Type, JSON metadata (including non-ASCII) and blobs survive encode/decode, and blobs start 8-byte aligned. | The original message. |
| `test_bad_messages_are_rejected` | Bad magic, version, type, trailing bytes and short frames raise `ProtocolError`; an `ERROR` message raises `RemoteError`. | Expected errors. |
| `test_package_bytes_match_file` | A package blob is byte-for-byte what `save_package` writes, and parses back to the same data. | The file on disk. |
| `test_plan_counts_and_json` | Chunk, copy and ciphertext counts for a multi-chunk, a copy-packed and a linear layer; the plan survives a JSON round trip. | Arithmetic by hand. |
| `test_full_session_over_tcp` | **The end-to-end test.** HELLO, PLAN and three layers over a real socket. Each result the client receives equals `reference_matmul` run locally on the same input and weights, and the server saw the same plan and key blobs. | Local `reference_matmul`. |
| `test_server_rejects_package_that_does_not_fit_plan` | A package with the wrong shape is answered with `ERROR` instead of computed on. | Expected error. |
| `test_client_checks_before_sending_and_compute_errors_propagate` | The client refuses to send a package with the wrong moduli, and an exception in the server's compute step reaches the client as `RemoteError`. | Expected errors. |
| `test_plan_from_model` | The plan built from a small torch model has the right names, kinds, shapes and copy-packing choices. Skipped without torch. | Arithmetic by hand. |

**Not checked:** real OpenFHE ciphertexts going through a session.

## `test_hemm_server.py`: stored weight plaintexts × client ciphertexts

These use the real `HEMMServer`, which multiplies with OpenFHE `EvalMult` + `EvalAdd`. As in the client tests, most use N = 1024 with no security, and one uses the 128-bit defaults. Skipped until `_hemm` is built.

| Test | What it checks | Compared against |
|---|---|---|
| `test_multiply_matches_numpy` | Store W, encrypt X, `multiply`, decrypt, and get `X @ W`. Cases: 1×1×1, one chunk, a full chunk (m = N), two row chunks, and copy packing with a partial last group (k = 45). The result ciphertext count matches `client.plan`. | NumPy `X @ W`. |
| `test_openfhe_result_equals_reference_kernel` | The OpenFHE result package and the raw-package C++ `reference_matmul` give **identical words**. So the two implementations agree before decryption, not just after. | The C++ reference kernel. |
| `test_stored_weights_are_reused` | One stored weight set answers two different inputs correctly. Shows the plaintexts are encoded once and reused. | NumPy. |
| `test_several_named_weight_sets` | Two named weight sets multiply the same input correctly. `info` reports n, k, the plaintext count and bytes. A removed set can no longer be used. | NumPy, and n·k plaintexts by hand. |
| `test_rejects_mismatched_operands` | Rejected with a clear error: wrong inner dimension, copy-packed input with plain weights (and the reverse), copy packing for a different m, a weight package passed as input, float weights, and out-of-range weights. | Expected errors. |
| `test_files_and_public_only_server` | A server built **only from the client's public export** (no secret key) multiplies a `.pkg` file from the client and writes a result file, which the client decrypts to `X @ W`. The weight package writes and reads back as a weight package. | NumPy. |
| `test_save_and_load_weights` | Saved weight sets, plain and copy-packed, reload into a fresh server and still give `X @ W`. Loading into a server with different HE parameters is refused. | NumPy. |
| `test_default_secure_parameters` | A copy-packed product at the real 128-bit parameters (m = 196, the size of VGG16's last conv layers) decrypts to `X @ W`. | NumPy. |

**Not checked:**
- Client and server in separate processes or machines (the file-based test comes closest).
- Speed.
- Full-size VGG16 layers, which are too large to keep as plaintexts in a test.
