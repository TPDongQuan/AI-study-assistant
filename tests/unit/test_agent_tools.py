"""The four agent tools: what the model is offered, how arguments are checked, what each tool returns."""
import json

import pytest

from app.services import agent_tools, extras
from app.services.agent_tools import TOOLS, ToolError
from tests.helpers import add_doc, install_llm

DOC = "0123456789ab"
OTHER_DOC = "ba9876543210"
TEXTS = [
    "photosynthesis takes place in the chloroplast",
    "mitochondria release energy from glucose",
    "the french revolution began in 1789",
    "the nile is the longest river in africa",
    "the moon orbits the earth",
]
CARD = {"question": "Where does photosynthesis happen?", "answer": "In the chloroplast."}
QUESTION = {
    "question": "Where does photosynthesis happen?",
    "choices": [{"label": "A", "text": "Chloroplast"}, {"label": "B", "text": "Nucleus"}],
    "correct_label": "A",
    "explanation": "It is stated in the text.",
}


@pytest.fixture
def doc():
    add_doc(DOC, TEXTS)


def call(name, arguments):
    return TOOLS[name].call(DOC, arguments)


# ---------- what the model is offered ----------


def test_the_four_tools_are_offered_in_the_openai_format():
    definitions = agent_tools.tool_definitions()

    assert [d["function"]["name"] for d in definitions] == [
        "search_document",
        "make_flashcards",
        "make_quiz",
        "summarize",
    ]
    for definition in definitions:
        assert definition["type"] == "function"
        assert definition["function"]["description"]
        assert definition["function"]["parameters"]["type"] == "object"


def test_no_tool_lets_the_model_choose_the_document():
    # The document is bound by the server. If a schema had a doc_id, a model could ask for another one.
    for definition in agent_tools.tool_definitions():
        assert "doc_id" not in definition["function"]["parameters"]["properties"]


def test_the_search_schema_says_what_is_required_and_what_the_limits_are():
    parameters = TOOLS["search_document"].definition()["function"]["parameters"]

    assert parameters["required"] == ["query"]
    assert parameters["properties"]["top_k"]["maximum"] == 8
    assert "title" not in json.dumps(parameters)  # noise that only wastes the model's tokens


# ---------- arguments are checked before anything runs ----------

BAD_ARGUMENTS = {
    "search without a query": ("search_document", {}, "query"),
    "search with an empty query": ("search_document", {"query": ""}, "query"),
    "search with a blank query": ("search_document", {"query": "   "}, "query"),
    "search with a number as query": ("search_document", {"query": 5}, "query"),
    "search with top_k 0": ("search_document", {"query": "x", "top_k": 0}, "top_k"),
    "search with top_k too big": ("search_document", {"query": "x", "top_k": 99}, "top_k"),
    "flashcards with 0 cards": ("make_flashcards", {"num_cards": 0}, "num_cards"),
    "flashcards with too many cards": ("make_flashcards", {"num_cards": 100}, "num_cards"),
    "flashcards with words as number": ("make_flashcards", {"num_cards": "five"}, "num_cards"),
    "quiz with 0 questions": ("make_quiz", {"num_questions": 0}, "num_questions"),
    "quiz with one choice": ("make_quiz", {"num_choices": 1}, "num_choices"),
}


@pytest.mark.parametrize("name, arguments, field", BAD_ARGUMENTS.values(), ids=BAD_ARGUMENTS.keys())
def test_invalid_arguments_raise_a_tool_error_that_names_the_field(doc, name, arguments, field):
    with pytest.raises(ToolError) as error:
        call(name, arguments)

    assert name in str(error.value)
    assert field in str(error.value)


def test_nothing_runs_when_the_arguments_are_invalid(doc, monkeypatch):
    llm = install_llm(monkeypatch, generate=json.dumps([CARD]))

    with pytest.raises(ToolError):
        call("make_flashcards", {"num_cards": 0})

    assert llm.calls == []


def test_an_argument_named_doc_id_is_ignored_and_the_bound_document_is_used(doc):
    add_doc(OTHER_DOC, ["the secret of the other document is a banana"])

    passages = call("search_document", {"query": "banana", "doc_id": OTHER_DOC})

    assert passages
    assert all("banana" not in p["text"] for p in passages)


# ---------- search_document ----------


def test_search_returns_the_most_relevant_passage_first_with_its_page(doc):
    passages = call("search_document", {"query": "where does photosynthesis take place"})

    assert passages[0]["text"] == TEXTS[0]
    assert passages[0]["page"] == 1
    assert set(passages[0]) == {"page", "chunk_id", "text"}


def test_search_returns_4_passages_by_default_and_top_k_changes_that(doc):
    assert len(call("search_document", {"query": "river"})) == 4
    assert len(call("search_document", {"query": "river", "top_k": 2})) == 2


def test_search_strips_the_query(doc):
    passages = call("search_document", {"query": "  moon  "})

    assert passages[0]["text"] == TEXTS[4]


# ---------- make_flashcards / make_quiz / summarize ----------


def test_make_flashcards_returns_the_verified_cards(doc, monkeypatch):
    install_llm(monkeypatch, generate=json.dumps([CARD]))

    assert call("make_flashcards", {"num_cards": 1}) == [CARD]


def test_make_flashcards_defaults_to_5_cards(doc, monkeypatch):
    seen = []
    monkeypatch.setattr(extras, "generate_flashcards", lambda doc_id, n: seen.append((doc_id, n)) or [CARD])

    call("make_flashcards", {})

    assert seen == [(DOC, 5)]


def test_make_quiz_passes_its_arguments_on(doc, monkeypatch):
    seen = []
    monkeypatch.setattr(extras, "generate_quiz", lambda *args: seen.append(args) or [QUESTION])

    result = call("make_quiz", {"num_questions": 2, "num_choices": 3})

    assert result == [QUESTION]
    assert seen == [(DOC, 2, 3)]


@pytest.mark.parametrize("name, function", [("make_flashcards", "generate_flashcards"), ("make_quiz", "generate_quiz")])
def test_a_document_with_nothing_to_work_on_is_a_tool_error(doc, monkeypatch, name, function):
    monkeypatch.setattr(extras, function, lambda *args: [])

    with pytest.raises(ToolError, match="no content"):
        call(name, {})


def test_summarize_returns_only_the_summary(doc, monkeypatch):
    monkeypatch.setattr(
        extras,
        "summarize_document",
        lambda doc_id: {"summary": "It is about cells.", "section_summaries": ["[Trang 1]\nCells."]},
    )

    assert call("summarize", {}) == {"summary": "It is about cells."}