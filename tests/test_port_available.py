import socket
import time

import pytest

from mistral_fast.server import ensure_port_available


def test_ensure_port_available_fails_fast_on_occupied_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        t0 = time.perf_counter()
        with pytest.raises(OSError, match="already in use"):
            ensure_port_available("127.0.0.1", port)
        assert time.perf_counter() - t0 < 0.1


def test_ensure_port_available_passes_on_free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    ensure_port_available("127.0.0.1", port)
    ensure_port_available("127.0.0.1", 0)
