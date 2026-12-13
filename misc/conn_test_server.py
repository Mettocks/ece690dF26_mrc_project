#!/usr/bin/env python3
"""Connection test server for the AUP board. Run on zzgpu. Python 3 stdlib only.

    python3 conn_test_server.py              # listens on 0.0.0.0:50690
    python3 conn_test_server.py --port 50691

Uses the same wire framing as src/network/connection.py: every frame is an
8-byte little-endian length followed by the payload. The first payload byte
is an opcode (this is test-only, not the real HE protocol):

    H            hello: reply with server info as JSON
    E<data>      echo: reply with the same frame
    U<data>      upload: reply with 8-byte count of bytes received
    D<u64 n>     download: reply with a frame of n bytes
    Q            close this connection
"""
import argparse, json, platform, socket, struct, threading, time

LENGTH = struct.Struct("<Q")
MAX_FRAME = 1 << 30


def recv_exact(sock, n):
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], min(n - got, 16 << 20))
        if k == 0:
            raise ConnectionError(f"peer closed after {got} of {n} bytes")
        got += k
    return buf


def send_frame(sock, *parts):
    size = sum(len(p) for p in parts)
    sock.sendall(LENGTH.pack(size))
    for p in parts:
        sock.sendall(p)


def recv_frame(sock):
    (size,) = LENGTH.unpack(recv_exact(sock, LENGTH.size))
    if size > MAX_FRAME:
        raise ValueError(f"frame of {size} bytes is over the {MAX_FRAME} limit")
    return recv_exact(sock, size)


def handle(sock, addr):
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t0, frames, nbytes = time.time(), 0, 0
    print(f"[+] {addr[0]}:{addr[1]} connected", flush=True)
    try:
        while True:
            try:
                frame = recv_frame(sock)
            except ConnectionError:
                break
            frames += 1
            nbytes += len(frame) + 8
            op = bytes(frame[:1])
            if op == b"H":
                info = {"hostname": socket.gethostname(), "python": platform.python_version(),
                        "platform": platform.platform(), "peer": list(addr[:2]), "time": time.time()}
                send_frame(sock, json.dumps(info).encode())
            elif op == b"E":
                send_frame(sock, frame)
            elif op == b"U":
                send_frame(sock, LENGTH.pack(len(frame) - 1))
            elif op == b"D":
                (n,) = LENGTH.unpack(frame[1:9])
                n = min(n, MAX_FRAME)
                block = bytes(range(256)) * 4096          # 1 MiB pattern
                sock.sendall(LENGTH.pack(n))
                left = n
                while left:
                    k = min(left, len(block))
                    sock.sendall(block[:k])
                    left -= k
            elif op == b"Q":
                break
            else:
                send_frame(sock, b"!unknown opcode")
    except Exception as e:
        print(f"[!] {addr[0]}: {type(e).__name__}: {e}", flush=True)
    finally:
        sock.close()
        print(f"[-] {addr[0]}:{addr[1]} closed after {time.time()-t0:.1f}s, "
              f"{frames} frames, {nbytes/2**20:.1f} MiB in", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 = all interfaces)")
    p.add_argument("--port", type=int, default=50690, help="TCP port (default 50690, same as HE_PORT default)")
    a = p.parse_args()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.host, a.port))
    srv.listen(8)
    print(f"conn_test_server on {socket.gethostname()} listening on {a.host}:{a.port}  (Ctrl-C to stop)")
    try:
        ips = sorted({i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)})
        print("this host's IPv4 addresses (by name lookup):", ", ".join(ips))
    except OSError:
        pass
    try:
        while True:
            conn, addr = srv.accept()
            threading.Thread(target=handle, args=(conn, addr), daemon=True).start()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
