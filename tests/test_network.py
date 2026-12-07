"""Sockets and length-prefixed frames over real localhost TCP connections."""

import socket
import threading

import numpy as np
import pytest

from src.network import (DEFAULT_HOST, DEFAULT_PORT, Connection, ConnectionClosed, FrameTooLarge,
                         NetworkConfig, Server, connect)


def run_server(handler, config=NetworkConfig(port=0), **kwargs):
    """Start a server thread that accepts one client and calls handler(conn)."""
    server = Server(config, **kwargs)
    errors = []

    def body():
        try:
            with server.accept(timeout=10) as conn:
                handler(conn)
        except Exception as error:  # surfaced by the test
            errors.append(error)
        finally:
            server.close()

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return server.address, thread, errors


def test_config_defaults_and_env(monkeypatch):
    monkeypatch.delenv("HE_HOST", raising=False)
    monkeypatch.delenv("HE_PORT", raising=False)
    assert NetworkConfig.from_env().address == (DEFAULT_HOST, DEFAULT_PORT) == ("127.0.0.1", 50690)
    monkeypatch.setenv("HE_HOST", "0.0.0.0")
    monkeypatch.setenv("HE_PORT", "6000")
    assert NetworkConfig.from_env().address == ("0.0.0.0", 6000)
    # Explicit arguments win over the environment.
    assert NetworkConfig.from_env("10.0.0.5", 7000).address == ("10.0.0.5", 7000)
    with pytest.raises(ValueError):
        NetworkConfig.from_env(port=70000)


def test_echo_frames_of_many_sizes():
    sizes = [0, 1, 7, 8, 4096, 3 * (1 << 20) + 5]
    address, thread, errors = run_server(
        lambda conn: [conn.send_frame(conn.recv_frame()) for _ in sizes])
    rng = np.random.default_rng(0)
    with connect(NetworkConfig(*address, timeout=10)) as conn:
        for size in sizes:
            data = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
            conn.send_frame(data)
            assert conn.recv_frame() == data
    thread.join(10)
    assert not errors


def test_multi_part_frame_is_concatenated():
    received = []
    address, thread, errors = run_server(lambda conn: received.append(conn.recv_frame()))
    payload = np.arange(1000, dtype=np.uint64)
    with connect(NetworkConfig(*address)) as conn:
        assert conn.send_frame(b"head", memoryview(b"er"), payload) == 6 + payload.nbytes
    thread.join(10)
    assert not errors and received[0] == b"header" + payload.tobytes()


def test_listen_on_other_interface():
    """The listen address is configurable; 0.0.0.0 accepts on every interface."""
    address, thread, errors = run_server(lambda conn: conn.send_frame(b"hi"),
                                         NetworkConfig("0.0.0.0", 0))
    assert address[0] == "0.0.0.0"
    with connect(NetworkConfig("127.0.0.1", address[1])) as conn:
        assert conn.recv_frame() == b"hi"
    thread.join(10)
    assert not errors


def test_peer_close_and_truncated_frame():
    a, b = socket.socketpair()
    left, right = Connection(a), Connection(b)
    right.close()
    with pytest.raises(ConnectionClosed, match="closed by peer$"):
        left.recv_frame()
    left.close()

    a, b = socket.socketpair()
    left = Connection(a)
    b.sendall((100).to_bytes(8, "little") + b"x" * 10)
    b.close()
    with pytest.raises(ConnectionClosed, match="after 10 of 100"):
        left.recv_frame()
    left.close()


def test_frame_limit():
    a, b = socket.socketpair()
    left, right = Connection(a, max_frame=16), Connection(b, max_frame=16)
    with pytest.raises(FrameTooLarge):
        left.send_frame(b"x" * 17)
    b.sendall((1 << 40).to_bytes(8, "little"))
    with pytest.raises(FrameTooLarge):
        left.recv_frame()
    left.close()
    right.close()


def test_connect_refused_and_retry():
    with Server(NetworkConfig(port=0)) as probe:
        port = probe.address[1]
    with pytest.raises(ConnectionRefusedError):
        connect(NetworkConfig(port=port), retries=1, retry_delay=0.01)
