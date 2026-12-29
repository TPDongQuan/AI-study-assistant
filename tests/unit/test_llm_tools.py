"""chat_with_tools: the tool-calling side of the LLM client.

A model that supports tools answers with text, with tool calls, or with both. Whatever the provider
sends, the caller gets either a ToolReply it can act on or an LLMError, never a raw KeyError.
"""
import json

import pytest
import requests

from app.config import settings
from app.services import llm_client
from app.services.llm_client import LLMError
from tests.fakes import make_response, ok_body

MESSAGES = [{"role": "user", "content": "Where does photosynthesis happen?"}]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_document",
            "description": "Search the uploaded document.",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
        },
    }
]


def raw_call(arguments='{"query": "chloroplast"}', *, name="search_document", call_id="call_1") -> dict:
    """One element of message.tool_calls as OpenRouter sends it. `arguments` is a JSON *string*."""
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool_body(tool_calls=None, content=None, finish_reason="tool_calls", model="test/agent") -> dict:
    """A 200 reply. When a model calls tools its `content` is usually null."""
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {"model": model, "choices": [{"message": message, "finish_reason": finish_reason}]}


def ask(http, body, **kwargs):
    """Make the provider answer with `body`, then call chat_with_tools."""
    http.reply = make_response(body=body)
    return llm_client.chat_with_tools(MESSAGES, TOOLS, **kwargs)


# ---------- what comes back ----------


def test_a_tool_call_is_parsed_into_name_and_arguments(http):
    reply = ask(http, tool_body([raw_call('{"query": "chloroplast"}')]))

    assert reply.tool_calls == [llm_client.ToolCall("call_1", "search_document", {"query": "chloroplast"})]
    assert reply.content == ""  # the model said nothing, it only asked for a tool
    assert reply.finish_reason == "tool_calls"
    assert reply.model == "test/agent"


def test_a_plain_answer_has_no_tool_calls(http):
    reply = ask(http, ok_body("  It happens in the chloroplast.\n"))

    assert reply.tool_calls == []
    assert reply.content == "It happens in the chloroplast."
    assert reply.finish_reason == "stop"


def test_several_tool_calls_keep_their_order(http):
    calls = [raw_call('{"query": "a"}', call_id="c1"), raw_call('{"query": "b"}', call_id="c2")]

    reply = ask(http, tool_body(calls))

    assert [(c.id, c.arguments["query"]) for c in reply.tool_calls] == [("c1", "a"), ("c2", "b")]


def test_text_next_to_a_tool_call_is_kept(http):
    reply = ask(http, tool_body([raw_call()], content="  Let me look that up.\n"))

    assert reply.content == "Let me look that up."
    assert len(reply.tool_calls) == 1


@pytest.mark.parametrize("tool_calls", [None, []], ids=["null", "empty list"])
def test_null_or_empty_tool_calls_mean_a_plain_answer(http, tool_calls):
    body = tool_body(None, content="Done.", finish_reason="stop")
    body["choices"][0]["message"]["tool_calls"] = tool_calls

    reply = ask(http, body)

    assert reply.tool_calls == []
    assert reply.content == "Done."


# ---------- arguments: models are sloppy, the caller must not have to care ----------

ARGUMENTS_THAT_WORK = {
    "a dict instead of a json string": ({"query": "x"}, {"query": "x"}),
    "an empty string": ("", {}),
    "a blank string": ("  ", {}),
    "null": (None, {}),
    "non-ascii text": ('{"query": "quang hợp"}', {"query": "quang hợp"}),
}


@pytest.mark.parametrize("raw, expected", ARGUMENTS_THAT_WORK.values(), ids=ARGUMENTS_THAT_WORK.keys())
def test_arguments_in_a_slightly_different_shape_are_accepted(http, raw, expected):
    (call,) = ask(http, tool_body([raw_call(raw)])).tool_calls

    assert call.arguments == expected
    assert call.error is None


def test_a_tool_call_without_an_arguments_field_has_empty_arguments(http):
    call = raw_call()
    del call["function"]["arguments"]

    (parsed,) = ask(http, tool_body([call])).tool_calls

    assert (parsed.arguments, parsed.error) == ({}, None)


ARGUMENTS_THAT_ARE_BROKEN = {
    "not json": "{not json",
    "cut off in the middle": '{"query": "photosyn',
    "a json list": "[1, 2]",
    "a json string": '"photosynthesis"',
    "a json number": "42",
    "a number instead of text": 42,
    "a list instead of text": ["query"],
}


@pytest.mark.parametrize("raw", ARGUMENTS_THAT_ARE_BROKEN.values(), ids=ARGUMENTS_THAT_ARE_BROKEN.keys())
def test_unusable_arguments_are_reported_on_the_call_instead_of_raising(http, raw):
    # The agent can show this reason to the model and let it try again, so it must not be an exception.
    (call,) = ask(http, tool_body([raw_call(raw)])).tool_calls

    assert call.arguments == {}
    assert call.error


def test_one_bad_call_does_not_hide_the_good_ones(http):
    reply = ask(http, tool_body([raw_call("{oops", call_id="bad"), raw_call(call_id="good")]))

    assert [(c.id, c.error is None) for c in reply.tool_calls] == [("bad", False), ("good", True)]


# ---------- replies that cannot be used at all ----------

MALFORMED_CALLS = {
    "a string": "call_1",
    "no id": {"type": "function", "function": {"name": "search_document", "arguments": "{}"}},
    "empty id": {"id": "", "function": {"name": "search_document", "arguments": "{}"}},
    "id is a number": {"id": 5, "function": {"name": "search_document", "arguments": "{}"}},
    "no function": {"id": "call_1", "type": "function"},
    "function is a string": {"id": "call_1", "function": "search_document"},
    "no name": {"id": "call_1", "function": {"arguments": "{}"}},
    "empty name": {"id": "call_1", "function": {"name": "", "arguments": "{}"}},
    "name is a number": {"id": "call_1", "function": {"name": 7, "arguments": "{}"}},
}


@pytest.mark.parametrize("bad", MALFORMED_CALLS.values(), ids=MALFORMED_CALLS.keys())
def test_a_tool_call_without_an_id_or_a_name_is_an_llm_error(http, bad):
    # No id means no way to send a tool result back, so this cannot be handled as a tool error.
    with pytest.raises(LLMError):
        ask(http, tool_body([bad]))


@pytest.mark.parametrize("tool_calls", [{"id": "call_1"}, "oops"], ids=["a dict", "a string"])
def test_tool_calls_that_is_not_a_list_is_an_llm_error(http, tool_calls):
    body = tool_body(None)
    body["choices"][0]["message"]["tool_calls"] = tool_calls

    with pytest.raises(LLMError):
        ask(http, body)


@pytest.mark.parametrize("content", [None, "", "  \n"], ids=["null", "empty", "blank"])
def test_a_reply_with_neither_text_nor_tool_calls_is_an_llm_error_that_names_the_model(http, content):
    body = tool_body(None, content=content, finish_reason="length", model="x/y")

    with pytest.raises(LLMError) as error:
        ask(http, body)

    assert "finish_reason='length'" in str(error.value)
    assert "x/y" in str(error.value)


BROKEN_BODIES = {
    "html page instead of json": {"text": "<html>502 Bad Gateway</html>"},
    "json list": {"body": []},
    "no choices key": {"body": {}},
    "empty choices": {"body": {"choices": []}},
    "choice without message": {"body": {"choices": [{}]}},
    "message is a string": {"body": {"choices": [{"message": "oops"}]}},
    "empty message": {"body": {"choices": [{"message": {}}]}},
    "content is a list of parts": {"body": {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]}},
}


@pytest.mark.parametrize("reply", BROKEN_BODIES.values(), ids=BROKEN_BODIES.keys())
def test_an_unusable_200_reply_becomes_an_llm_error(http, reply):
    http.reply = make_response(200, **reply)

    with pytest.raises(LLMError):
        llm_client.chat_with_tools(MESSAGES, TOOLS)


@pytest.mark.parametrize("status", [401, 404, 429, 502])
def test_http_errors_keep_the_status_and_the_reason(http, status):
    http.reply = make_response(status, text="No endpoints found that support tools")

    with pytest.raises(LLMError) as error:
        llm_client.chat_with_tools(MESSAGES, TOOLS)

    assert str(status) in str(error.value)
    assert "support tools" in str(error.value)


def test_a_network_failure_becomes_an_llm_error_and_keeps_the_cause(http):
    failure = requests.Timeout("too slow")
    http.reply = failure

    with pytest.raises(LLMError) as error:
        llm_client.chat_with_tools(MESSAGES, TOOLS)

    assert error.value.__cause__ is failure


def test_a_missing_api_key_fails_before_any_network_call(http, monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_API_KEY", "")

    with pytest.raises(LLMError, match="OPENROUTER_API_KEY"):
        llm_client.chat_with_tools(MESSAGES, TOOLS)

    assert http.calls == []


# ---------- what is sent ----------


def test_request_shape(http):
    ask(http, tool_body([raw_call()]))

    (call,) = http.calls
    assert call["url"] == "https://openrouter.test/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer test-key"
    assert call["json"] == {
        "model": "test/primary",
        "messages": MESSAGES,
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 2000,  # reasoning models spend tokens thinking before they call the tool
        "provider": {"require_parameters": True},  # only route to providers that support `tools`
    }
    assert call["timeout"] == 60


def test_the_agent_model_is_used_when_one_is_configured(http, monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_AGENT_MODEL", "agent/model")

    ask(http, tool_body([raw_call()]))

    assert http.calls[0]["json"]["model"] == "agent/model"


def test_an_explicit_model_beats_the_agent_model(http, monkeypatch):
    monkeypatch.setattr(settings, "OPENROUTER_AGENT_MODEL", "agent/model")

    ask(http, tool_body([raw_call()]), model="explicit/model")

    assert http.calls[0]["json"]["model"] == "explicit/model"


def test_fallback_models_are_never_sent(http, monkeypatch):
    # A fallback that cannot call tools would silently turn the agent into a plain chatbot.
    monkeypatch.setattr(settings, "OPENROUTER_FALLBACK_MODELS", "a/b,c/d")

    ask(http, tool_body([raw_call()]))

    assert "models" not in http.calls[0]["json"]


def test_strict_routing_can_be_switched_off(http):
    ask(http, tool_body([raw_call()]), strict_routing=False)

    assert "provider" not in http.calls[0]["json"]


def test_tool_choice_and_limits_are_passed_through(http):
    choice = {"type": "function", "function": {"name": "search_document"}}

    ask(http, tool_body([raw_call()]), tool_choice=choice, temperature=0.5, max_tokens=123)

    sent = http.calls[0]["json"]
    assert (sent["tool_choice"], sent["temperature"], sent["max_tokens"]) == (choice, 0.5, 123)


def test_calling_without_any_tool_is_a_programming_error(http):
    with pytest.raises(ValueError):
        llm_client.chat_with_tools(MESSAGES, [])

    assert http.calls == []


# ---------- sending the tool result back ----------


def test_the_assistant_message_echoes_the_tool_calls_in_the_shape_the_api_expects(http):
    reply = ask(http, tool_body([raw_call('{"query": "quang hợp"}', call_id="c1")]))

    assert reply.assistant_message() == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "search_document", "arguments": '{"query": "quang hợp"}'},
            }
        ],
    }


def test_the_assistant_message_of_a_plain_answer_has_no_tool_calls_key(http):
    reply = ask(http, ok_body("Hi."))

    assert reply.assistant_message() == {"role": "assistant", "content": "Hi."}


def test_broken_arguments_are_echoed_as_empty_json_so_the_next_request_is_not_rejected(http):
    reply = ask(http, tool_body([raw_call("{oops")]))

    (echoed,) = reply.assistant_message()["tool_calls"]

    assert json.loads(echoed["function"]["arguments"]) == {}


def test_the_tool_result_goes_back_in_the_next_request(http):
    http.queue = [
        make_response(body=tool_body([raw_call(call_id="c1")])),
        make_response(body=ok_body("In the chloroplast.")),
    ]

    first = llm_client.chat_with_tools(MESSAGES, TOOLS)
    messages = MESSAGES + [
        first.assistant_message(),
        {"role": "tool", "tool_call_id": first.tool_calls[0].id, "content": "chloroplast (page 1)"},
    ]
    second = llm_client.chat_with_tools(messages, TOOLS)

    assert second.content == "In the chloroplast."
    sent = http.calls[1]["json"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[1]["tool_calls"][0]["id"] == sent[2]["tool_call_id"] == "c1"