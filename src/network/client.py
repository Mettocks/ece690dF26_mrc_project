"""Outgoing connection from the HE client to the server.

    from src.network import NetworkConfig, connect

    with connect(NetworkConfig.from_env(host="192.168.1.20")) as conn:
        conn.send_frame(b"hello")
        reply = conn.recv_frame()
"""

from __future__ import annotations

import socket
import time

from src.network.config import NetworkConfig
from src.network.connection import DEFAULT_MAX_FRAME, Connection


def connect(config: NetworkConfig = NetworkConfig(), retries: int = 0, retry_delay: float = 0.5,
            max_frame: int = DEFAULT_MAX_FRAME) -> Connection:
    """Open a connection to config.host:config.port.

    ``retries`` extra attempts are made when the server refuses or is not up
    yet, ``retry_delay`` seconds apart (handy when both sides start together).
    """
    for attempt in range(retries + 1):
        try:
            sock = socket.create_connection(config.address, timeout=config.timeout)
            break
        except (ConnectionRefusedError, TimeoutError):
            if attempt == retries:
                raise
            time.sleep(retry_delay)
    sock.settimeout(config.timeout)
    return Connection(sock, max_frame)
