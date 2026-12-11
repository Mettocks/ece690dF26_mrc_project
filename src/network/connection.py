"""A connected TCP socket that sends and receives length-prefixed frames.

TCP is a byte stream, so a frame boundary has to be put on the wire. Each
frame is an 8-byte little-endian length followed by that many bytes. The
network layer does not look inside a frame; src/protocol decides what the
bytes mean.

A frame can be sent from several buffers (for example a header and a large
NumPy payload) without joining them first, and is received into one
``bytearray`` so NumPy can view it without another copy.
"""

from __future__ import annotations

import socket
import struct

LENGTH = struct.Struct("<Q")

# Refuse frames above this size by default (the largest VGG16 input package,
# conv 2 at N = 16384 with two limbs, is about 1.2 GB). Stops a corrupt length from allocating
# unbounded memory.
DEFAULT_MAX_FRAME = 4 << 30

# sendall on a huge memoryview is fine, but sending in pieces keeps a single
# syscall bounded and lets a timeout fire between pieces.
_SEND_CHUNK = 16 << 20


class ConnectionClosed(ConnectionError):
    """The peer closed the connection (cleanly between frames, or mid-frame)."""


class FrameTooLarge(ValueError):
    pass


class Connection:
    """One end of an established connection. Use as a context manager."""

    def __init__(self, sock: socket.socket, max_frame: int = DEFAULT_MAX_FRAME):
        self.sock = sock
        self.max_frame = max_frame
        self.bytes_sent = 0
        self.bytes_received = 0
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:  # not TCP (e.g. a socketpair in tests)
            pass

    # ---- Addresses -----------------------------------------------------------

    @property
    def peer(self) -> tuple:
        return self.sock.getpeername()

    @property
    def local(self) -> tuple:
        return self.sock.getsockname()

    def settimeout(self, seconds: float | None) -> None:
        """Timeout for each blocking send/recv call (None = wait forever)."""
        self.sock.settimeout(seconds)

    # ---- Frames --------------------------------------------------------------

    def send_frame(self, *parts) -> int:
        """Send one frame made of the concatenation of ``parts``.

        Each part is any bytes-like object (bytes, bytearray, memoryview, a
        contiguous NumPy array). Returns the frame's payload length.
        """
        views = [memoryview(p).cast("B") for p in parts]
        size = sum(len(v) for v in views)
        if size > self.max_frame:
            raise FrameTooLarge(f"frame of {size} bytes exceeds limit {self.max_frame}")
        self.sock.sendall(LENGTH.pack(size))
        for view in views:
            for start in range(0, len(view), _SEND_CHUNK):
                self.sock.sendall(view[start:start + _SEND_CHUNK])
        self.bytes_sent += LENGTH.size + size
        return size

    def recv_frame(self) -> bytearray:
        """Block until one whole frame has arrived and return its payload."""
        (size,) = LENGTH.unpack(self._recv_exact(LENGTH.size, at_boundary=True))
        if size > self.max_frame:
            raise FrameTooLarge(f"peer sent a {size}-byte frame; limit is {self.max_frame}")
        payload = self._recv_exact(size)
        self.bytes_received += LENGTH.size + size
        return payload

    def _recv_exact(self, size: int, at_boundary: bool = False) -> bytearray:
        buffer = bytearray(size)
        view = memoryview(buffer)
        got = 0
        while got < size:
            n = self.sock.recv_into(view[got:], min(size - got, _SEND_CHUNK))
            if n == 0:
                where = "" if at_boundary and got == 0 else f" after {got} of {size} bytes"
                raise ConnectionClosed(f"connection closed by peer{where}")
            got += n
        return buffer

    # ---- Lifetime ------------------------------------------------------------

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()

    def __enter__(self) -> "Connection":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        try:
            return f"Connection({self.local} <-> {self.peer})"
        except OSError:
            return "Connection(closed)"
