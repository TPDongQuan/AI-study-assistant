"""When the verifier cannot give a verdict, say so: never let a card or question pass as if it had been checked."""
import json

import pytest

from app.services import extras
from app.services.llm_client import LLMError
from tests.fakes import PASS
from tests.helpers import add_doc, install_llm
from tests.unit.test_study_verify import DOC, TEXTS, VERIFIERS, flashcards, quiz, quiz_item


@pytest.fixture
def doc():
    add_doc(DOC, TEXTS)


UNREADABLE_VERDICTS = {
    "the llm call fails": LLMError("OpenRouter 504"),
    "plain prose": "I think it is fine",
    "empty reply": "",
    "json list": "[1, 2]",
    "no result key": '{"reason": "because"}',
    "unknown result": '{"result": "MAYBE", "reason": "unsure"}',
}


@VERIFIERS
@pytest.mark.parametrize("reply", UNREADABLE_VERDICTS.values(), ids=UNREADABLE_VERDICTS.keys())
def test_an_unreadable_verdict_is_unknown_not_a_pass(doc, monkeypatch, verifier, reply):
    install_llm(monkeypatch, generate="[]", verify_default=reply)

    verdict, reason = verifier()

    assert verdict is None
    assert reason


@VERIFIERS
def test_without_context_the_verdict_is_unknown_and_the_llm_is_not_asked(monkeypatch, verifier):
    llm = install_llm(monkeypatch, generate="[]")  # no document is stored, so retrieval finds nothing

    verdict, _ = verifier()

    assert verdict is None
    assert llm.count("verify") == 0


UNVERIFIED_CASES = {
    "verifier is down": LLMError("verifier down"),
    "verdict is not json": "not json",
    "verdict is unclear": '{"result": "MAYBE"}',
}


@pytest.mark.parametrize("verify_default", UNVERIFIED_CASES.values(), ids=UNVERIFIED_CASES.keys())
def test_flashcards_that_could_not_be_verified_are_kept_but_flagged(doc, monkeypatch, verify_default):
    install_llm(monkeypatch, generate=flashcards(1, 2), verify_default=verify_default)

    result = extras.generate_flashcards(DOC, num_cards=2)

    assert [c["question"] for c in result] == ["Q1", "Q2"]
    for card, n in zip(result, (1, 2)):
        assert card["answer"].startswith(f"A{n}")
        assert "Chưa kiểm chứng" in card["answer"]


def test_flashcards_without_retrievable_context_are_flagged(doc, monkeypatch):
    install_llm(monkeypatch, generate=flashcards(1))
    monkeypatch.setattr(extras, "_retrieve_context", lambda *args, **kwargs: "")

    result = extras.generate_flashcards(DOC, num_cards=1)

    assert "Chưa kiểm chứng" in result[0]["answer"]


@pytest.mark.parametrize("verify_default", UNVERIFIED_CASES.values(), ids=UNVERIFIED_CASES.keys())
def test_quiz_questions_that_could_not_be_verified_are_kept_but_flagged(doc, monkeypatch, verify_default):
    install_llm(monkeypatch, generate=quiz(1, 2), verify_default=verify_default)

    result = extras.generate_quiz(DOC, num_questions=2)

    assert [q["question"] for q in result] == ["Q1", "Q2"]
    for question in result:
        assert "Chưa kiểm chứng" in question["explanation"]
    assert result[0]["explanation"].startswith("E1")  # the original explanation is kept


def test_a_verified_question_is_not_flagged(doc, monkeypatch):
    install_llm(monkeypatch, generate=quiz(1), verify_default=PASS)
    result = extras.generate_quiz(DOC, num_questions=1)
    assert result[0]["explanation"] == "E1"


# ---------- candidates the LLM got wrong ----------


def test_malformed_flashcard_candidates_are_skipped(doc, monkeypatch):
    candidates = [
        None,
        42,
        "just text",
        ["a"],
        {"question": "no answer"},
        {"answer": "no question"},
        {"question": 5, "answer": "the question is not text"},
        {"question": "Q9", "answer": 7},
        {"question": "Q1", "answer": "A1"},
    ]
    install_llm(monkeypatch, generate=json.dumps(candidates))

    result = extras.generate_flashcards(DOC, num_cards=5)

    assert result == [{"question": "Q1", "answer": "A1"}]


BAD_QUIZ_ITEMS = {
    "null": None,
    "number": 42,
    "text": "just text",
    "list": [1],
    "missing correct_label": {"question": "Q9", "choices": [{"label": "A", "text": "x"}]},
    "choices is not a list": {"question": "Q9", "choices": "A,B", "correct_label": "A"},
    "empty choices": {"question": "Q9", "choices": [], "correct_label": "A"},
    "a single choice": {"question": "Q9", "choices": [{"label": "A", "text": "x"}], "correct_label": "A"},
    "choice without label": {"question": "Q9", "choices": [{"text": "x"}], "correct_label": "A"},
    "choice is not a dict": {"question": "Q9", "choices": ["x"], "correct_label": "A"},
    "correct label matches no choice": {
        "question": "Q9",
        "choices": [{"label": "A", "text": "x"}, {"label": "B", "text": "y"}],
        "correct_label": "Z",
    },
}


@pytest.mark.parametrize("bad", BAD_QUIZ_ITEMS.values(), ids=BAD_QUIZ_ITEMS.keys())
def test_malformed_quiz_candidates_are_skipped(doc, monkeypatch, bad):
    install_llm(monkeypatch, generate=json.dumps([bad, quiz_item(1)]))

    result = extras.generate_quiz(DOC, num_questions=3)

    assert [q["question"] for q in result] == ["Q1"]