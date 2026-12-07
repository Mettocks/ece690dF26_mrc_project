"""Where the server listens and where the client connects.

Defaults to localhost. Change it with arguments, or with the environment
variables HE_HOST and HE_PORT (for example HE_HOST=0.0.0.0 to accept
connections from other machines, such as the embedded client).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 50690
HOST_ENV = "HE_HOST"
PORT_ENV = "HE_PORT"


@dataclass(frozen=True)
class NetworkConfig:
    """host/port pair. port 0 lets the OS pick a free port (useful in tests)."""
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    timeout: float | None = None   # seconds per blocking socket call; None = no limit

    @classmethod
    def from_env(cls, host: str | None = None, port: int | None = None,
                 timeout: float | None = None) -> "NetworkConfig":
        """Explicit arguments win, then HE_HOST / HE_PORT, then the defaults."""
        host = host or os.environ.get(HOST_ENV) or DEFAULT_HOST
        port = port if port is not None else int(os.environ.get(PORT_ENV, DEFAULT_PORT))
        if not 0 <= port <= 65535:
            raise ValueError(f"port must be in [0, 65535], got {port}")
        return cls(host, port, timeout)

    @property
    def address(self) -> tuple[str, int]:
        return self.host, self.port


def add_network_args(parser) -> None:
    """Add --host / --port / --timeout to an argparse parser."""
    parser.add_argument("--host", default=None,
                        help=f"IP or hostname (default ${HOST_ENV} or {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=None,
                        help=f"TCP port (default ${PORT_ENV} or {DEFAULT_PORT})")
    parser.add_argument("--timeout", type=float, default=None,
                        help="seconds to wait on a socket call before giving up")


def config_from_args(args) -> NetworkConfig:
    return NetworkConfig.from_env(args.host, args.port, args.timeout)
