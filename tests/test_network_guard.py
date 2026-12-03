"""Meta-tests: prove that the network guard really blocks outbound connections."""
import socket

import pytest
import requests


def test_lookup_of_external_host_is_blocked(network_guard):
    with pytest.raises(RuntimeError, match="Network access blocked"):
        socket.getaddrinfo("example.com", 80)
    assert len(network_guard) == 1
    network_guard.clear()  # this test expects the block, so it must not fail at teardown


def test_connect_to_public_ip_is_blocked(network_guard):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="Network access blocked"):
            sock.connect(("8.8.8.8", 53))
    finally:
        sock.close()
    assert len(network_guard) == 1
    network_guard.clear()


def test_requests_call_is_blocked(network_guard):
    with pytest.raises(RuntimeError, match="Network access blocked"):
        requests.get("https://example.com", timeout=1)
    assert network_guard
    network_guard.clear()


def test_loopback_is_allowed(network_guard):
    socket.getaddrinfo("127.0.0.1", 80)
    assert network_guard == []