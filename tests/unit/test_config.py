"""Settings defaults that the code relies on."""
from app.config import Settings


def test_agent_model_is_empty_by_default(monkeypatch):
    # Empty means "use OPENROUTER_MODEL". Ignore any real .env file and environment variable.
    monkeypatch.delenv("OPENROUTER_AGENT_MODEL", raising=False)
    assert Settings(_env_file=None).OPENROUTER_AGENT_MODEL == ""