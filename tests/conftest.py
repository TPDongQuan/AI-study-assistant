"""Shared pytest fixtures. Every test runs offline: real network access is blocked."""
import ipaddress
import socket

import pytest

_AF_UNIX = getattr(socket, "AF_UNIX", None)  # not available on Windows


def _is_local(host) -> bool:
    """True for loopback hosts. On Windows the asyncio event loop needs loopback sockets."""
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode("ascii", "ignore")
    if host in ("", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False  # a real hostname such as "example.com"


@pytest.fixture(autouse=True)
def network_guard(request, monkeypatch):
    """Block outbound network calls and fail the test if any were attempted.

    The failure is raised at teardown, not only inside the call, because the app
    code has broad `except Exception` blocks that would otherwise swallow the error.
    Use @pytest.mark.allow_network to opt out.
    """
    attempts: list[str] = []

    if request.node.get_closest_marker("allow_network"):
        yield attempts
        return

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def block(action, target):
        message = f"{action} {target!r}"
        attempts.append(message)
        raise RuntimeError(f"Network access blocked in tests: {message}")

    def is_allowed(sock, address) -> bool:
        if _AF_UNIX is not None and sock.family == _AF_UNIX:
            return True
        return _is_local(address[0])

    def guarded_connect(self, address):
        if is_allowed(self, address):
            return real_connect(self, address)
        block("connect", address)

    def guarded_connect_ex(self, address):
        if is_allowed(self, address):
            return real_connect_ex(self, address)
        block("connect_ex", address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        if _is_local(host):
            return real_getaddrinfo(host, *args, **kwargs)
        block("getaddrinfo", host)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)

    yield attempts

    if attempts:
        pytest.fail("Test tried to use the network:\n" + "\n".join(attempts), pytrace=False)