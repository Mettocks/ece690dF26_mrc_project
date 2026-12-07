# network
This directory contains sources to allow for setup of server and client side network connections. It contains functions/method to setup the sockets, and provides methods for sending data between client and server.
The code in these files do not themselves start or stop computation; they just provide the general network methods to send and accept packets.

For HE protocol specific items, see ../protocol

| File | What it is |
|---|---|
| `config.py` | `NetworkConfig(host, port, timeout)`, defaults, `HE_HOST` / `HE_PORT`, and `--host` / `--port` / `--timeout` for argparse. |
| `connection.py` | `Connection`: a connected socket that sends and receives whole frames. |
| `server.py` | `Server`: binds, listens, and `accept()`s clients as `Connection`s. |
| `client.py` | `connect()`: opens a `Connection` to a server, with optional retries. |

## Choosing the address

The server listens on **127.0.0.1:50690** by default, so only the same machine can reach it. To change it, in order of precedence:

1. Pass it in code: `Server(NetworkConfig("0.0.0.0", 6000))`, or `NetworkConfig.from_env(host=..., port=...)`.
2. Pass `--host` / `--port` to a script that uses `add_network_args` (for example `demo/he_session.py`).
3. Set `HE_HOST` / `HE_PORT` in the environment (read by `NetworkConfig.from_env`).

Use `0.0.0.0` (or `::` for IPv6) to accept connections on every interface, for example from the embedded client on the lab network. Port `0` asks the OS for a free port; `server.address` then gives the real one.

## Frames

TCP is a byte stream, so each message is sent as a **frame**: an 8-byte little-endian length, then that many bytes. The network layer never looks inside a frame.

```python
from src.network import NetworkConfig, Server, connect

with Server(NetworkConfig.from_env()) as server:       # server process
    with server.accept() as conn:
        data = conn.recv_frame()                       # bytearray, the whole frame
        conn.send_frame(b"header", payload_array)      # parts are sent back to back, not joined

with connect(NetworkConfig.from_env(host="10.0.0.2"), retries=10) as conn:   # client process
    conn.send_frame(b"hello")
```

- `send_frame(*parts)` takes any bytes-like objects (bytes, `memoryview`, contiguous NumPy arrays) and sends them as one frame without copying them together first. Packages of 1 GB or more (VGG16's second conv) go out directly from the package's array.
- `recv_frame()` receives into one `bytearray`, so NumPy can view the payload in place.
- Frames larger than `max_frame` (4 GiB by default) are refused on both ends, so a corrupt length cannot make the receiver allocate unbounded memory.
- A peer that closes raises `ConnectionClosed`, with how many bytes of the frame arrived if it closed mid-frame.
- `NetworkConfig.timeout` (seconds) bounds each blocking socket call; `None` waits forever. `conn.bytes_sent` / `bytes_received` count traffic, frame headers included.

There is no TLS. The ciphertexts are already encrypted and the server never sees the secret key, but metadata (layer shapes) is in the clear.
