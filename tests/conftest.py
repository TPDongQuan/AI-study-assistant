"""Shared pytest fixtures. Every test runs offline: real network access is blocked."""
import ipaddress
import socket

import pytest

from app.config import settings
from app.services import embedding, llm_client, vector_store
from tests.fakes import FakeEncoder, FakeHTTP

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

@pytest.fixture(autouse=True)
def fake_encoder(monkeypatch):
    """Replace the real sentence-transformers model with a fast deterministic fake.

    `embed_texts` looks up `get_embedding_model` at call time, so patching it here
    reaches every caller (documents, rag_pipeline, extras).
    """
    encoder = FakeEncoder()
    monkeypatch.setattr(embedding, "get_embedding_model", lambda: encoder)
    return encoder



@pytest.fixture(autouse=True)
def hermetic_settings(tmp_path, monkeypatch):
    """Point STORAGE_DIR at a private temp folder so tests never touch the real `storage/`.

    `settings` is a module-level singleton that is read at import time, so changing
    environment variables would be too late: patch the attribute on the object instead.
    The returned path is a sandbox: its parent is a safe place for "must survive" sentinel files.
    """
    storage = tmp_path / "sandbox" / "storage"
    monkeypatch.setattr(settings, "STORAGE_DIR", str(storage))
    # Pin the LLM settings too, so a developer's real .env (key, model, fallbacks) can never leak in.
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(settings, "OPENROUTER_MODEL", "test/primary")
    monkeypatch.setattr(settings, "OPENROUTER_BASE_URL", "https://openrouter.test/api/v1")
    monkeypatch.setattr(settings, "OPENROUTER_FALLBACK_MODELS", "")
    monkeypatch.setattr(settings, "OPENROUTER_AGENT_MODEL", "")
    return storage


@pytest.fixture(autouse=True)
def reset_vector_cache():
    """`vector_store._CACHE` is global state: empty it so tests cannot leak into each other."""
    vector_store._CACHE.clear()
    yield
    vector_store._CACHE.clear()


@pytest.fixture
def http(monkeypatch):
    """Replace requests.post inside llm_client with a recorder that answers from a script."""
    fake = FakeHTTP()
    monkeypatch.setattr(llm_client.requests, "post", fake.post)
    return fake


@pytest.fixture
def client():
    """FastAPI TestClient over the real app. Outbound calls stay blocked by network_guard."""
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client