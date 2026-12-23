"""Verify step and flashcard/quiz generation, with a scripted LLM and a real (fake-embedded) document."""
import copy
import json

import pytest

from app.services import extras
from tests.fakes import FAIL, PASS
from tests.helpers import add_doc, install_llm

DOC = "0123456789ab"
TEXTS = [
    "photosynthesis takes place in the chloroplast",
    "mitochondria release energy from glucose",
    "the french revolution began in 1789",
]
CHOICES = [{"label": label, "text": f"{label}1 text"} for label in "ABCD"]


@pytest.fixture
def doc():
    add_doc(DOC, TEXTS)


def flashcards(*numbers):
    """What the LLM replies to a generation prompt: cards Q1/A1, Q2/A2, ..."""
    return json.dumps([{"question": f"Q{n}", "answer": f"A{n}"} for n in numbers])


def quiz_item(n, correct="A"):
    return {
        "question": f"Q{n}",
        "choices": [{"label": label, "text": f"{label}{n} text"} for label in "ABCD"],
        "correct_label": correct,
        "explanation": f"E{n}",
    }


def quiz(*numbers):
    return json.dumps([quiz_item(n) for n in numbers])


def verify_flashcard():
    return extras._verify_flashcard(DOC, "Q1", "A1")


def verify_quiz():
    return extras._verify_quiz_question(DOC, "Q1", CHOICES, "A")


VERIFIERS = pytest.mark.parametrize("verifier", [verify_flashcard, verify_quiz], ids=["flashcard", "quiz"])


# ---------- _extract_json ----------


@pytest.mark.parametrize(
    "raw",
    ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! Here it is: {"a": 1} Hope it helps.'],
    ids=["plain", "fenced", "with prose"],
)
def test_extract_json_finds_the_object(raw):
    assert extras._extract_json(raw) == {"a": 1}


def test_extract_json_reads_a_list():
    assert extras._extract_json('prefix [{"q": 1}, {"q": 2}] suffix') == [{"q": 1}, {"q": 2}]


def test_extract_json_raises_value_error_on_garbage():
    with pytest.raises(ValueError):
        extras._extract_json("no json here")


# ---------- the verify step ----------


@VERIFIERS
@pytest.mark.parametrize(
    "reply, expected",
    [
        (PASS, True),
        (FAIL, False),
        ('{"result": "pass", "reason": "x"}', True),
        ('```json\n{"result": "FAIL", "reason": "x"}\n```', False),
    ],
    ids=["pass", "fail", "lower-case pass", "fenced fail"],
)
def test_a_readable_verdict_is_returned_as_is(doc, monkeypatch, verifier, reply, expected):
    install_llm(monkeypatch, generate="[]", verify_default=reply)
    verdict, reason = verifier()
    assert verdict is expected


def test_the_retrieval_query_is_the_question_only(doc, monkeypatch):
    seen = []

    def fake_retrieve(doc_id, query, top_k=extras.VERIFY_TOP_K):
        seen.append(query)
        return "some context"

    monkeypatch.setattr(extras, "_retrieve_context", fake_retrieve)
    install_llm(monkeypatch, generate="[]")

    extras._verify_flashcard(DOC, "What is X?", "An invented answer")

    # If the answer steered retrieval, a made-up answer could pull in text that happens to match it.
    assert seen == ["What is X?"]


def test_the_verify_prompt_contains_question_answer_and_retrieved_text(doc, monkeypatch):
    llm = install_llm(monkeypatch, generate="[]")

    extras._verify_flashcard(DOC, "photosynthesis chloroplast", "It happens in the chloroplast")

    ((kind, messages),) = llm.calls
    prompt = messages[1]["content"]
    assert kind == "verify"
    assert "photosynthesis chloroplast" in prompt
    assert "It happens in the chloroplast" in prompt
    assert TEXTS[0] in prompt  # the stored chunk reached the verifier


# ---------- flashcards, end to end ----------


def test_flashcards_that_pass_are_returned_and_verification_stops_when_there_are_enough(doc, monkeypatch):
    llm = install_llm(monkeypatch, generate=flashcards(1, 2, 3, 4, 5))

    result = extras.generate_flashcards(DOC, num_cards=3)

    assert result == [{"question": f"Q{n}", "answer": f"A{n}"} for n in (1, 2, 3)]
    assert llm.count("verify") == 3  # no wasted LLM calls on Q4 and Q5


def test_failed_flashcards_are_dropped_when_enough_others_pass(doc, monkeypatch):
    install_llm(monkeypatch, generate=flashcards(1, 2, 3, 4, 5), verify={"Q1": FAIL, "Q3": FAIL})

    result = extras.generate_flashcards(DOC, num_cards=3)

    assert [(c["question"], c["answer"]) for c in result] == [("Q2", "A2"), ("Q4", "A4"), ("Q5", "A5")]


def test_when_too_many_flashcards_fail_the_failed_ones_fill_the_gap_with_a_warning(doc, monkeypatch):
    install_llm(monkeypatch, generate=flashcards(1, 2, 3), verify={"Q2": FAIL, "Q3": FAIL})

    result = extras.generate_flashcards(DOC, num_cards=3)

    assert [c["question"] for c in result] == ["Q1", "Q2", "Q3"]
    assert result[0]["answer"] == "A1"
    assert "Cảnh báo" in result[1]["answer"]
    assert "contradicts the text" in result[1]["answer"]


# ---------- quiz, end to end ----------


def test_quiz_questions_that_pass_keep_the_right_answer_after_shuffling(doc, monkeypatch):
    install_llm(monkeypatch, generate=json.dumps([quiz_item(1, "B"), quiz_item(2, "C")]))
    correct = {"Q1": "B1 text", "Q2": "C2 text"}

    for _ in range(20):  # the shuffle is random: the property must hold every time
        result = extras.generate_quiz(DOC, num_questions=2)
        assert [q["question"] for q in result] == ["Q1", "Q2"]
        for question in result:
            chosen = next(c for c in question["choices"] if c["label"] == question["correct_label"])
            assert chosen["text"] == correct[question["question"]]
            assert [c["label"] for c in question["choices"]] == ["A", "B", "C", "D"]


def test_failed_quiz_questions_are_dropped_when_enough_others_pass(doc, monkeypatch):
    install_llm(monkeypatch, generate=quiz(1, 2, 3, 4), verify={"Q2": FAIL})

    result = extras.generate_quiz(DOC, num_questions=3)

    assert [q["question"] for q in result] == ["Q1", "Q3", "Q4"]


def test_when_too_many_quiz_questions_fail_they_fill_the_gap_with_a_note(doc, monkeypatch):
    install_llm(monkeypatch, generate=quiz(1, 2), verify_default=FAIL)

    result = extras.generate_quiz(DOC, num_questions=2)

    assert [q["question"] for q in result] == ["Q1", "Q2"]
    assert all("chưa được xác nhận" in q["explanation"] for q in result)
    assert result[0]["explanation"].startswith("E1")  # the original explanation is kept


def test_shuffling_does_not_modify_its_input():
    item = quiz_item(1, "C")
    before = copy.deepcopy(item)
    extras._shuffle_choices(item)
    assert item == before


def test_shuffling_leaves_an_item_with_an_unknown_correct_label_alone():
    item = quiz_item(1, "Z")
    assert extras._shuffle_choices(item) == item