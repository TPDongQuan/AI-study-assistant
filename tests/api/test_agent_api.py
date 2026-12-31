"""POST /agent/ask end to end: a real upload and real tools; only the model is scripted."""
import json

import pytest

from app.services import agent
from app.services.llm_client import LLMError
from tests.helpers import install_llm, script_agent, text_reply, tool_call, tool_reply

NOTES = b"Photosynthesis takes place in the chloroplast. Sunlight drives the reaction."
CARD = {"question": "Where does photosynthesis happen?", "answer": "In the chloroplast."}


def upload_notes(client) -> str:
    response = client.post("/documents/upload", files={"file": ("notes.txt", NOTES, "text/plain")})
    return response.json()["doc_id"]


def ask(client, doc_id, question="Where does photosynthesis happen?"):
    return client.post("/agent/ask", json={"doc_id": doc_id, "question": question})


def test_the_agent_searches_the_document_and_answers(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(
        monkeypatch,
        [tool_reply(tool_call("search_document", {"query": "photosynthesis"})), text_reply("In the chloroplast (p. 1).")],
    )

    response = ask(client, doc_id)

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "In the chloroplast (p. 1)."
    assert body["model"] == "test/agent"
    (step,) = body["steps"]
    assert (step["tool"], step["arguments"], step["ok"], step["error"]) == (
        "search_document",
        {"query": "photosynthesis"},
        True,
        None,
    )
    assert "chloroplast" in step["output"][0]["text"]


def test_a_question_that_needs_no_tool_has_no_steps(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(monkeypatch, [text_reply("Hello!")])

    body = ask(client, doc_id, "hi").json()

    assert body["answer"] == "Hello!"
    assert body["steps"] == []


def test_the_flashcards_the_agent_makes_come_back_in_the_steps(client, monkeypatch):
    doc_id = upload_notes(client)
    install_llm(monkeypatch, generate=json.dumps([CARD]))
    script_agent(
        monkeypatch,
        [tool_reply(tool_call("make_flashcards", {"num_cards": 1})), text_reply("I made one flashcard.")],
    )

    body = ask(client, doc_id, "make a flashcard").json()

    assert body["answer"] == "I made one flashcard."
    assert body["steps"][0]["output"] == [CARD]


def test_a_failed_tool_call_is_part_of_the_answer_not_an_http_error(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(monkeypatch, [tool_reply(tool_call("search_document", {"query": ""})), text_reply("Sorry.")])

    response = ask(client, doc_id)

    assert response.status_code == 200
    (step,) = response.json()["steps"]
    assert step["ok"] is False
    assert "query" in step["error"]
    assert step["output"] is None


@pytest.mark.parametrize("doc_id", ["ffffffffffff", "../outside"], ids=["unknown", "unsafe"])
def test_an_unknown_document_is_a_404_and_the_model_is_never_called(client, monkeypatch, doc_id):
    calls = script_agent(monkeypatch, [text_reply("x")])

    response = ask(client, doc_id)

    assert response.status_code == 404
    assert calls == []


def test_when_the_llm_is_down_the_answer_is_a_502_with_the_reason(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(monkeypatch, [LLMError("OpenRouter trả lỗi 429: slow down")])

    response = ask(client, doc_id)

    assert response.status_code == 502
    assert "429" in response.json()["detail"]


def test_a_model_that_never_answers_is_a_502(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(monkeypatch, [tool_reply(tool_call("search_document", {"query": "x"}))])  # forever

    response = ask(client, doc_id)

    assert response.status_code == 502
    assert "lượt cuối" in response.json()["detail"]


def test_the_model_is_called_at_most_max_steps_times(client, monkeypatch):
    doc_id = upload_notes(client)
    calls = script_agent(monkeypatch, [tool_reply(tool_call("search_document", {"query": "x"}))])

    ask(client, doc_id)

    assert len(calls) == agent.MAX_STEPS


@pytest.mark.parametrize(
    "payload",
    [{}, {"doc_id": "0123456789ab"}, {"doc_id": "0123456789ab", "question": ""}, {"doc_id": "0123456789ab", "question": "x" * 2001}],
    ids=["empty body", "no question", "empty question", "question too long"],
)
def test_an_invalid_request_is_a_422_and_the_model_is_never_called(client, monkeypatch, payload):
    calls = script_agent(monkeypatch, [text_reply("x")])

    response = client.post("/agent/ask", json=payload)

    assert response.status_code == 422
    assert calls == []

def test_a_model_that_writes_the_tool_call_as_text_is_a_502_not_a_200_with_junk(client, monkeypatch):
    doc_id = upload_notes(client)
    script_agent(monkeypatch, [text_reply('search_document(query="photosynthesis")')])

    response = ask(client, doc_id)

    assert response.status_code == 502
    assert "lời gọi tool" in response.json()["detail"]