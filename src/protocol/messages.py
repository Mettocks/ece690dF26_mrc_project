"""Message format carried inside one network frame.

Every message is one frame (see src/network/connection.py) laid out as

    offset  size  field
    0       4     magic b"HEMP"
    4       2     protocol version (uint16, little-endian)
    6       2     message type     (uint16, MessageType)
    8       4     metadata length  (uint32), JSON in UTF-8
    12      J     metadata (a JSON object)
    12+J    ...   binary blobs, in order

The metadata names the blobs and their sizes in order under the reserved key
"_blobs": [[name, nbytes], ...]. The JSON is padded with spaces, and each blob
with zero bytes, to a multiple of 8 bytes, so every blob starts 8-byte aligned
and NumPy can view uint64 payloads in place. Ciphertext packages travel as the blob
"package", in exactly the HEPACKLM file format of
src/HEMatMul/packing/packing.py, so a received blob can be written to disk and
read by the C++ side unchanged.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from enum import IntEnum

PROTOCOL_MAGIC = b"HEMP"
PROTOCOL_VERSION = 1
MESSAGE_HEADER = struct.Struct("<4sHHI")  # 12 bytes
_BLOBS = "_blobs"


class ProtocolError(ValueError):
    """A message that is malformed or not what the protocol expects next."""


class RemoteError(RuntimeError):
    """The peer reported an error with an ERROR message."""


class MessageType(IntEnum):
    HELLO = 1          # client -> server: crypto params, moduli, optional public key material
    PLAN = 2           # client -> server: ComputationPlan (layers and matmul shapes)
    READY = 3          # server -> client: previous message accepted
    LAYER_INPUT = 4    # client -> server: {"layer": i}, blob "package" (input ciphertexts)
    LAYER_RESULT = 5   # server -> client: {"layer": i}, blob "package" (result ciphertexts)
    DONE = 6           # client -> server: no more layers; the server may close
    ERROR = 7          # either way: {"message": "..."}; the sender then closes


@dataclass
class Message:
    type: MessageType
    meta: dict = field(default_factory=dict)
    blobs: dict = field(default_factory=dict)   # name -> bytes-like (or a list of bytes-like parts)

    def expect(self, *types: MessageType) -> "Message":
        """Return self if its type is one of ``types``; raise on ERROR or anything else."""
        if self.type == MessageType.ERROR:
            raise RemoteError(self.meta.get("message", "peer reported an error"))
        if self.type not in types:
            names = ", ".join(t.name for t in types)
            raise ProtocolError(f"expected {names}, got {self.type.name}")
        return self


def _parts(blob) -> list:
    parts = blob if isinstance(blob, (list, tuple)) else [blob]
    return [memoryview(p).cast("B") for p in parts]


def encode(message: Message) -> list:
    """The frame for ``message`` as a list of buffers (blobs are not copied)."""
    if _BLOBS in message.meta:
        raise ValueError(f"metadata key {_BLOBS!r} is reserved")
    blob_parts = {name: _parts(blob) for name, blob in message.blobs.items()}
    sizes = [[name, sum(len(p) for p in parts)] for name, parts in blob_parts.items()]
    meta = json.dumps({**message.meta, _BLOBS: sizes}, separators=(",", ":")).encode()
    meta += b" " * _pad(MESSAGE_HEADER.size + len(meta))
    header = MESSAGE_HEADER.pack(PROTOCOL_MAGIC, PROTOCOL_VERSION, int(message.type), len(meta))
    out = [header, meta]
    for (_, size), parts in zip(sizes, blob_parts.values()):
        out += parts
        if _pad(size):
            out.append(bytes(_pad(size)))
    return out


def _pad(size: int) -> int:
    return -size % 8


def decode(frame) -> Message:
    """Parse one frame. Blobs are memoryviews into ``frame`` (no copy)."""
    view = memoryview(frame).cast("B")
    if len(view) < MESSAGE_HEADER.size:
        raise ProtocolError("frame too short for a message header")
    magic, version, kind, meta_len = MESSAGE_HEADER.unpack(view[:MESSAGE_HEADER.size])
    if magic != PROTOCOL_MAGIC:
        raise ProtocolError("not an HE protocol message (bad magic)")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"protocol version {version}, expected {PROTOCOL_VERSION}")
    try:
        kind = MessageType(kind)
    except ValueError:
        raise ProtocolError(f"unknown message type {kind}") from None
    start = MESSAGE_HEADER.size
    if start + meta_len > len(view):
        raise ProtocolError("metadata runs past the end of the frame")
    try:
        meta = json.loads(bytes(view[start:start + meta_len]))
    except ValueError as error:
        raise ProtocolError(f"metadata is not valid JSON: {error}") from None
    if not isinstance(meta, dict):
        raise ProtocolError("metadata must be a JSON object")

    blobs, offset = {}, start + meta_len
    for entry in meta.pop(_BLOBS, []):
        name, size = entry
        if offset + size > len(view):
            raise ProtocolError(f"blob {name!r} runs past the end of the frame")
        blobs[name] = view[offset:offset + size]
        offset += size + _pad(size)
    if offset != len(view):
        raise ProtocolError(f"{len(view) - offset} unexpected bytes after the last blob")
    return Message(kind, meta, blobs)


def send(conn, message: Message) -> int:
    """Send ``message`` over a src.network Connection. Returns the frame size."""
    return conn.send_frame(*encode(message))


def receive(conn) -> Message:
    """Receive one message from a src.network Connection."""
    return decode(conn.recv_frame())
