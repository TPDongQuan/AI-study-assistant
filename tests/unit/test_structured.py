"""complete_structured: validate each element, ask again when the format is wrong, give up clearly."""
import json

import pytest
from pydantic import BaseModel

from app.services import extras
from app.services.llm_client import LLMError
from app.services.structured import StructuredOutputError, complete_structured
from tests.helpers import add_doc, install_llm, script_llm
from tests.unit.test_study_verify import DOC, TEXTS, flashcards, quiz


class Card(BaseModel):
    question: str
    answer: str


MESSAGES = [{"role": "system", "content": "Make cards"}, {"role": "user", "content": "text"}]


def cards(*numbers):
    return json.dumps([{"question": f"Q{n}", "answer": f"A{n}"} for n in numbers])


def ask(**kwargs):
    return complete_structured(MESSAGES, Card, **kwargs)


def test_a_valid_reply_costs_one_call_and_comes_back_as_models(monkeypatch):
    calls = script_llm(monkeypatch, [cards(1, 2)])

    result = ask()

    assert [c.question for c in result] == ["Q1", "Q2"]
    assert all(isinstance(c, Card) for c in result)
    assert len(calls) == 1


def test_invalid_elements_are_dropped_and_the_valid_ones_kept_without_asking_again(monkeypatch):
    reply = json.dumps([{"question": "no answer"}, None, {"question": "Q1", "answer": "A1"}])
    calls = script_llm(monkeypatch, [reply])

    assert [c.question for c in ask()] == ["Q1"]
    assert len(calls) == 1


def test_a_reply_that_is_not_json_is_corrected_on_the_second_call(monkeypatch):
    calls = script_llm(monkeypatch, ["Sure, here are some cards!", cards(1)])

    assert [c.question for c in ask()] == ["Q1"]
    assert len(calls) == 2


def test_the_retry_shows_the_model_its_own_reply_and_what_was_wrong(monkeypatch):
    bad = json.dumps([{"question": "Q1"}])
    calls = script_llm(monkeypatch, [bad, cards(1)])

    ask()

    retry = calls[1]
    assert retry[:2] == MESSAGES  # the original request is kept
    assert retry[2] == {"role": "assistant", "content": bad}
    assert retry[3]["role"] == "user"
    assert "answer" in retry[3]["content"]  # names the missing field


def test_a_json_object_instead_of_an_array_is_asked_again(monkeypatch):
    calls = script_llm(monkeypatch, [json.dumps({"flashcards": []}), cards(1)])

    assert [c.question for c in ask()] == ["Q1"]
    assert len(calls) == 2


def test_a_stray_array_in_the_prose_does_not_hide_the_real_one(monkeypatch):
    script_llm(monkeypatch, [f"As noted in [1], here you go: {cards(1)}"])

    assert [c.question for c in ask()] == ["Q1"]


def test_an_empty_array_is_a_valid_answer_and_is_not_asked_again(monkeypatch):
    calls = script_llm(monkeypatch, ["[]"])

    assert ask() == []
    assert len(calls) == 1


def test_it_gives_up_after_max_retries_with_a_clear_error(monkeypatch):
    calls = script_llm(monkeypatch, ["still not json"])  # the last reply repeats

    with pytest.raises(StructuredOutputError, match="3 lần"):
        ask(max_retries=2)

    assert len(calls) == 3  # the first try plus two retries


def test_with_no_retries_there_is_a_single_call(monkeypatch):
    calls = script_llm(monkeypatch, ["nope"])

    with pytest.raises(StructuredOutputError):
        ask(max_retries=0)

    assert len(calls) == 1


def test_the_final_error_says_what_was_wrong(monkeypatch):
    script_llm(monkeypatch, [json.dumps([{"question": "Q1"}])])

    with pytest.raises(StructuredOutputError, match="answer"):
        ask()


def test_the_error_is_an_llm_error_so_the_api_answers_502():
    assert issubclass(StructuredOutputError, LLMError)


def test_a_failing_llm_call_is_not_retried(monkeypatch):
    calls = script_llm(monkeypatch, [LLMError("OpenRouter 504")])

    with pytest.raises(LLMError, match="504"):
        ask()

    assert len(calls) == 1


# ---------- end to end: generation recovers from one badly formatted reply ----------


@pytest.fixture
def doc():
    add_doc(DOC, TEXTS)


def test_flashcards_recover_from_one_badly_formatted_reply(doc, monkeypatch):
    llm = install_llm(monkeypatch, generate=["Sorry, I forgot the JSON.", flashcards(1)])

    result = extras.generate_flashcards(DOC, num_cards=1)

    assert [c["question"] for c in result] == ["Q1"]
    assert llm.count("generate") == 2


def test_quiz_questions_recover_from_one_badly_formatted_reply(doc, monkeypatch):
    llm = install_llm(monkeypatch, generate=["```not json```", quiz(1)])

    result = extras.generate_quiz(DOC, num_questions=1)

    assert [q["question"] for q in result] == ["Q1"]
    assert llm.count("generate") == 2