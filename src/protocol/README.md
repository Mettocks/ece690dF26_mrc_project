This directory contains HE specific protocol methods and functions.

The basic protocol has no thrills (i.e. we do not use PIPO or GAZELLE here). It simply recieves the ciphertexts on the server side, and processes it as a matrix mult, and send the results back.

| File | What it is |
|---|---|
| `messages.py` | Message types and their byte layout inside one network frame. |
| `plan.py` | `LayerSpec` / `ComputationPlan`: how many matmuls to expect, their shapes and ciphertext counts. `plan_from_model` builds one from a (pruned) torch model. |
| `session.py` | `ClientSession` / `ServerSession`: the conversation below, with checks on every package. |

## The conversation

```text
client                                     server
  HELLO  params, RNS moduli, public key  ->
                                         <-  READY
  PLAN   ComputationPlan                 ->
                                         <-  READY
  LAYER_INPUT 0   input package          ->
                                         <-  LAYER_RESULT 0   result package
  ... one round trip per layer in the plan, in order ...
  DONE                                   ->
```

Either side can send `ERROR` instead of its next message and close. The other side raises `RemoteError` with the message. Between layers the client decrypts, adds the bias, applies ReLU / pooling and requantizes in plaintext, then encrypts the next layer's im2col matrix.

- **HELLO** carries the `HEParams` (ring dimension, $t$, depth, ...) as JSON and the RNS moduli OpenFHE chose. Every package must match them. It also carries the serialized context and public key as opaque blobs (`Hello.from_client(client, key_dir)` attaches the files `HEMMClient.export_public` writes), which the server needs to encode its weights. It never carries the secret key.
- **PLAN** tells the server how many matmuls are coming and, for each, its name, kind (`conv` / `linear`), $m \times n$ by $n \times k$ shape, activation shapes and whether the input is copy packed. From that and $N$, `LayerSpec` gives the expected ciphertext counts: inputs $n \lceil m/N \rceil$, results $\lceil k / \text{copies} \rceil \lceil m/N \rceil$.
- **LAYER_INPUT / LAYER_RESULT** carry `{"layer": i}` and one package. A layer's input may instead be streamed as several LAYER_INPUT parts, each a package of a contiguous block of X' columns with `{"layer": i, "col_start": c, "last": bool}`. The server checks each part, copies it into one input package and computes after the last part (`ClientSession.run_layer_streamed(encrypt_columns, batch_columns)`). The client then holds only one part at a time.

For unpruned VGG16 at $N = 16384$ (`plan_from_model(load_vgg16(), ring_dim=16384)`), the plan has 13 matmuls and 35,244 input ciphertexts in total; layers 4 to 12 use copy packing.

## Usage

```python
from src.network import NetworkConfig, Server, connect
from src.protocol import ClientSession, Hello, ServerSession, plan_from_model

# Client
plan = plan_from_model(pruned_model, ring_dim=client.ring_dim)
with connect(NetworkConfig.from_env()) as conn:
    session = ClientSession(conn)
    session.start(Hello.from_client(client, "keys_public/"), plan)
    for spec in plan.layers:
        X = ...                                         # quantized im2col matrix for this layer
        y_pkg = session.run_layer(client.encrypt(X, copy_pack=spec.copy_pack))
        Y = client.decrypt(y_pkg)
    session.finish()

# Server
with Server(NetworkConfig.from_env()) as server, server.accept() as conn:
    session = ServerSession(conn)
    hello, plan = session.handshake()                   # load keys from hello.keys, pick weights
    session.serve(lambda spec, x_pkg, s: kernel(x_pkg, weights_for(spec)))
```

`handshake(accept)` takes an optional `accept(hello, plan)` callback that runs before the last READY; whatever it raises goes back to the client as `ERROR`, so a server can refuse a plan it has no weights for before any ciphertext is sent (`scripts/start_server.py` uses this).

`serve` calls the compute function once per layer, in plan order. It can return an `HEPackage` or a raw result payload of shape `(L, T, 2, N)` (what `packing.reference_matmul` returns), which is wrapped for you. Before calling it, the server checks that the package's kind, $N$, $t$, moduli, matrix shape, copy count and ciphertext count match HELLO and the plan; the client checks the result the same way. A mismatch is sent back as `ERROR` instead of being computed on.

## Message layout

Each message is one frame (see `../network`):

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | magic `HEMP` |
| 4 | 2 | protocol version (1), little-endian |
| 6 | 2 | message type (`MessageType`) |
| 8 | 4 | metadata length $J$ |
| 12 | $J$ | metadata: a JSON object, padded with spaces |
| $12 + J$ | ... | binary blobs, in order, each padded with zeros |

The metadata lists the blobs under the reserved key `"_blobs": [[name, nbytes], ...]`. Padding puts every blob on an 8-byte boundary, so a received package's `uint64` payload is viewed in place without a copy. A package blob is byte-for-byte the `HEPACKLM` file format (`packing.package_buffers` / `package_from_bytes`), so it can be saved and read by the C++ side unchanged.
