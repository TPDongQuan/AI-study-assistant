"""/study endpoints end to end: real upload, retrieval, generation and verification; only the LLM is scripted."""
import json

import pytest

from app.services.llm_client import LLMError
from tests.helpers import install_llm

NOTES = b"Photosynthesis takes place in the chloroplast. Sunlight drives the reaction."
CARD = {"question": "Where does photosynthesis happen?", "answer": "In the chloroplast."}
QUESTION = {
    "question": "Where does photosynthesis happen?",
    "choices": [{"label": "A", "text": "Chloroplast"}, {"label": "B", "text": "Nucleus"}],
    "correct_label": "A",
    "explanation": "It is stated in the text.",
}


def upload_notes(client) -> str:
    response = client.post("/documents/upload", files={"file": ("notes.txt", NOTES, "text/plain")})
    return response.json()["doc_id"]


def test_flashcards_endpoint_returns_verified_cards(client, monkeypatch):
    doc_id = upload_notes(client)
    install_llm(monkeypatch, generate=json.dumps([CARD]))

    response = client.post("/study/flashcards", json={"doc_id": doc_id, "num_cards": 1})

    assert response.status_code == 200
    assert response.json()["flashcards"] == [CARD]


def test_quiz_endpoint_returns_verified_questions(client, monkeypatch):
    doc_id = upload_notes(client)
    install_llm(monkeypatch, generate=json.dumps([QUESTION]))

    response = client.post("/study/quiz", json={"doc_id": doc_id, "num_questions": 1, "num_choices": 2})

    assert response.status_code == 200
    (question,) = response.json()["questions"]
    assert question["question"] == QUESTION["question"]
    assert question["explanation"] == QUESTION["explanation"]  # verified, so no warning added


@pytest.mark.parametrize("path, payload", [
    ("/study/flashcards", {"num_cards": 1}),
    ("/study/quiz", {"num_questions": 1}),
])
def test_when_the_llm_is_down_the_answer_is_a_502_not_an_empty_200(client, monkeypatch, path, payload):
    doc_id = upload_notes(client)
    install_llm(monkeypatch, generate=LLMError("OpenRouter trả lỗi 504: gateway timeout"))

    response = client.post(path, json={"doc_id": doc_id, **payload})

    assert response.status_code == 502
    assert "504" in response.json()["detail"]


@pytest.mark.parametrize("path", ["/study/flashcards", "/study/quiz"])
def test_an_llm_reply_that_is_not_json_is_asked_again_and_then_a_502(client, monkeypatch, path):
    doc_id = upload_notes(client)
    llm = install_llm(monkeypatch, generate="Sorry, I cannot do that.")

    response = client.post(path, json={"doc_id": doc_id})

    assert response.status_code == 502
    assert llm.count("generate") == 3  # the first reply plus two retries


@pytest.mark.parametrize("path", ["/study/summary", "/study/flashcards", "/study/quiz"])
@pytest.mark.parametrize("doc_id", ["ffffffffffff", "../outside"], ids=["unknown", "unsafe"])
def test_an_unknown_document_is_a_404_and_the_llm_is_never_called(client, monkeypatch, path, doc_id):
    llm = install_llm(monkeypatch, generate="[]")

    response = client.post(path, json={"doc_id": doc_id})

    assert response.status_code == 404
    assert llm.calls == []