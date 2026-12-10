"""llm_client: every way the provider can fail must surface as LLMError, never as a raw exception."""
import pytest
import requests

from app.config import settings
from app.services import llm_client
from app.services.llm_client import LLMError
from tests.fakes import make_response, ok_body

MESSAGES = [{"role": "user", "content": "hello"}]


# ---------- success path ----------


def test_returns_the_reply_without_surrounding_whitespace(http):
    http.reply = make_response(body=ok_body("  Hello!\n"))
    assert llm_client.chat_completion(MESSAGES) == "Hello!"


def test_the_longer_variant_also_returns_finish_reason(http):
    http.reply = make_response(body=ok_body("cut off", finish_reason="length"))
    assert llm_client.chat_completion_with_finish_reason(MESSAGES) == ("cut off", "length")


def test_finish_reason_defaults_to_unknown(http):
    http.reply = make_response(body={"choices": [{"message": {"content": "x"}}]})
    assert llm_client.chat_completion_with_finish_reason(MESSAGES) == ("x", "unknown")


# ---------- what is sent ----------


def test_request_shape(http):
    llm_client.chat_completion(MESSAGES, temperature=0.1, max_tokens=77)

    (call,) = http.calls
    assert call["url"] == "https://openrouter.test/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["json"] == {
        "model": "test/primary",
        "messages": MESSAGES,
        "temperature": 0.1,
        "max_tokens": 77,
    }
    assert call["timeout"] == 60  # without a timeout a stuck provider would hang the server


def test_an_explicit_model_overrides_the_default(http):
    llm_client.chat_completion(MESSAGES, model="other/model")
    assert http.calls[0]["json"]["model"] == "other/model"


def test_fallback_models_are_sent_as_a_clean_list(http, monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_FALLBACK_MODELS", " a/b , ,c/d,")
    llm_client.chat_completion(MESSAGES)
    assert http.calls[0]["json"]["models"] == ["a/b", "c/d"]


def test_no_fallback_models_means_no_models_field(http):
    llm_client.chat_completion(MESSAGES)
    assert "models" not in http.calls[0]["json"]


def test_a_missing_api_key_fails_before_any_network_call(http, monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "")
    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        llm_client.chat_completion(MESSAGES)
    assert http.calls == []


# ---------- the provider fails ----------


@pytest.mark.parametrize("status", [401, 402, 429, 500, 502, 504])
def test_http_errors_become_llm_errors_that_keep_the_status_and_reason(http, status):
    http.reply = make_response(status, text="provider says: no capacity")
    with pytest.raises(LLMError) as error:
        llm_client.chat_completion(MESSAGES)
    assert str(status) in str(error.value)
    assert "no capacity" in str(error.value)


def test_a_huge_error_body_is_truncated(http):
    http.reply = make_response(502, text="x" * 5000)
    with pytest.raises(LLMError) as error:
        llm_client.chat_completion(MESSAGES)
    assert len(str(error.value)) < 700


@pytest.mark.parametrize(
    "failure",
    [requests.Timeout("too slow"), requests.ConnectionError("no route"), requests.exceptions.SSLError("tls")],
    ids=["timeout", "connection", "ssl"],
)
def test_network_failures_become_llm_errors_and_keep_the_original_cause(http, failure):
    http.reply = failure
    with pytest.raises(LLMError) as error:
        llm_client.chat_completion(MESSAGES)
    assert error.value.__cause__ is failure


# ---------- the provider answers 200 but the answer is unusable ----------

BROKEN_BODIES = {
    "html page instead of json": {"text": "<html>502 Bad Gateway</html>"},
    "empty body": {"text": ""},
    "json null": {"body": None},
    "json list": {"body": []},
    "no choices key": {"body": {}},
    "empty choices": {"body": {"choices": []}},
    "choices is null": {"body": {"choices": None}},
    "choice is a string": {"body": {"choices": ["oops"]}},
    "choice without message": {"body": {"choices": [{}]}},
    "message without content": {"body": {"choices": [{"message": {}}]}},
    "content is a number": {"body": {"choices": [{"message": {"content": 123}}]}},
    "content is a list of parts": {"body": {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]}},
}


@pytest.mark.parametrize("reply", BROKEN_BODIES.values(), ids=BROKEN_BODIES.keys())
def test_an_unusable_200_reply_becomes_an_llm_error(http, reply):
    http.reply = make_response(200, **reply)
    with pytest.raises(LLMError):
        llm_client.chat_completion(MESSAGES)


def test_an_error_object_inside_a_200_reply_shows_the_provider_message(http):
    http.reply = make_response(body={"error": {"message": "rate limit exceeded", "code": 429}})
    with pytest.raises(LLMError, match="rate limit exceeded"):
        llm_client.chat_completion(MESSAGES)


def test_null_content_names_the_models_involved(http):
    http.reply = make_response(body=ok_body(content=None, finish_reason="length", model="x/y"))
    with pytest.raises(LLMError) as error:
        llm_client.chat_completion(MESSAGES)
    assert "finish_reason='length'" in str(error.value)
    assert "actual_model='x/y'" in str(error.value)