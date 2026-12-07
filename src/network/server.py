"""Listening socket for the HE server.

    from src.network import NetworkConfig, Server

    with Server(NetworkConfig.from_env()) as server:   # 127.0.0.1:50690 by default
        print("listening on", server.address)
        with server.accept() as conn:
            frame = conn.recv_frame()
            conn.send_frame(b"reply")

To listen on every interface, pass host "0.0.0.0" (or "::" for IPv6), or set
HE_HOST. This module only opens sockets; what is said over them is in
src/protocol.
"""

from __future__ import annotations

import socket

from src.network.config import NetworkConfig
from src.network.connection import DEFAULT_MAX_FRAME, Connection


class Server:
    def __init__(self, config: NetworkConfig = NetworkConfig(), backlog: int = 1,
                 max_frame: int = DEFAULT_MAX_FRAME):
        self.config = config
        self.max_frame = max_frame
        family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
        self.sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(config.address)
            self.sock.listen(backlog)
        except OSError:
            self.sock.close()
            raise

    @property
    def address(self) -> tuple[str, int]:
        """The bound (host, port); the real port when config.port was 0."""
        host, port = self.sock.getsockname()[:2]
        return host, port

    def accept(self, timeout: float | None = None) -> Connection:
        """Wait for the next client. ``timeout`` limits only the wait for it."""
        self.sock.settimeout(timeout)
        sock, _ = self.sock.accept()
        sock.settimeout(self.config.timeout)
        return Connection(sock, self.max_frame)

    def close(self) -> None:
        self.sock.close()

    def __enter__(self) -> "Server":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
