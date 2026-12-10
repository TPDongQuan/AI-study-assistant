"""POST /chat/ask end to end: real upload, retrieval and prompt building; only the provider is scripted."""
import pytest
import requests

from tests.fakes import make_response, ok_body

NOTES = b"Photosynthesis takes place in the chloroplast. Sunlight drives the reaction."
QUESTION = "where does photosynthesis happen"


def upload_notes(client) -> str:
    response = client.post("/documents/upload", files={"file": ("notes.txt", NOTES, "text/plain")})
    return response.json()["doc_id"]


def test_answer_has_sources_and_the_prompt_contains_the_retrieved_text(client, http):
    doc_id = upload_notes(client)
    http.reply = make_response(body=ok_body("It happens in the chloroplast."))

    response = client.post("/chat/ask", json={"doc_id": doc_id, "question": QUESTION})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "It happens in the chloroplast."
    assert body["sources"][0]["chunk_id"] == 0
    (call,) = http.calls  # no history, so no "condense" call
    prompt = call["json"]["messages"][-1]["content"]
    assert "chloroplast" in prompt  # the retrieved chunk reached the model
    assert QUESTION in prompt


@pytest.mark.parametrize(
    "failure",
    [
        make_response(500, text="upstream exploded"),
        make_response(200, text="<html>502 Bad Gateway</html>"),
        requests.Timeout("too slow"),
    ],
    ids=["http-500", "html-instead-of-json", "timeout"],
)
def test_any_provider_failure_is_a_502_with_a_readable_message(client, http, failure):
    doc_id = upload_notes(client)
    http.reply = failure

    response = client.post("/chat/ask", json={"doc_id": doc_id, "question": QUESTION})

    assert response.status_code == 502
    assert "OpenRouter" in response.json()["detail"]


def test_a_failing_condense_step_falls_back_to_the_original_question(client, http):
    doc_id = upload_notes(client)
    http.queue = [requests.Timeout("condense failed"), make_response(body=ok_body("Chloroplast."))]
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]

    response = client.post("/chat/ask", json={"doc_id": doc_id, "question": QUESTION, "history": history})

    assert response.status_code == 200
    assert response.json()["condensed_question"] == QUESTION
    assert len(http.calls) == 2  # the condense attempt, then the real answer