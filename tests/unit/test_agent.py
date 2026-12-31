"""The agent loop: which tools it runs, what the model gets to see, and when it stops.

The model is scripted (see script_agent), the tools are real: they search a real FAISS index built with
the fake encoder, and flashcard generation runs the real pipeline against a scripted LLM.
"""
import json

import pytest

from app.services import agent, extras
from app.services.agent import MAX_TOOL_CALLS, AgentError, run_agent
from app.services.llm_client import LLMError
from tests.helpers import add_doc, install_llm, script_agent, text_reply, tool_call, tool_reply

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
SEARCH_MOON = tool_call("search_document", {"query": "moon"})


@pytest.fixture
def doc():
    add_doc(DOC, TEXTS)


def tool_messages(messages):
    return [m for m in messages if m["role"] == "tool"]


def as_seen_by_the_model(message) -> dict:
    """A tool message is JSON text: {"ok": true, "result": ...} or {"ok": false, "error": ...}."""
    return json.loads(message["content"])


# ---------- the basic flow ----------


def test_a_question_the_model_can_answer_alone_runs_no_tool(doc, monkeypatch):
    calls = script_agent(monkeypatch, [text_reply("Hello! Ask me about your document.")])

    result = run_agent(DOC, "hi")

    assert result == {"answer": "Hello! Ask me about your document.", "steps": [], "model": "test/agent"}
    assert len(calls) == 1


def test_the_model_is_given_the_system_prompt_the_question_and_all_four_tools(doc, monkeypatch):
    calls = script_agent(monkeypatch, [text_reply("ok")])

    run_agent(DOC, "What is in the document?")

    (first,) = calls
    assert [m["role"] for m in first["messages"]] == ["system", "user"]
    assert first["messages"][0]["content"] == agent.SYSTEM_PROMPT
    assert first["messages"][1]["content"] == "What is in the document?"
    assert [t["function"]["name"] for t in first["tools"]] == [
        "search_document",
        "make_flashcards",
        "make_quiz",
        "summarize",
    ]
    assert first["tool_choice"] == "auto"


def test_the_result_of_a_tool_is_shown_to_the_model_and_kept_in_the_steps(doc, monkeypatch):
    calls = script_agent(
        monkeypatch,
        [
            tool_reply(tool_call("search_document", {"query": "chloroplast"}, call_id="c1")),
            text_reply("In the chloroplast (p. 1)."),
        ],
    )

    result = run_agent(DOC, "Where does photosynthesis happen?")

    assert result["answer"] == "In the chloroplast (p. 1)."
    (step,) = result["steps"]
    assert (step["tool"], step["arguments"], step["ok"], step["error"]) == (
        "search_document",
        {"query": "chloroplast"},
        True,
        None,
    )
    assert step["output"][0]["text"] == TEXTS[0]

    second = calls[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool"]
    assert second[2]["tool_calls"][0]["id"] == "c1"
    assert second[3]["tool_call_id"] == "c1"
    seen = as_seen_by_the_model(second[3])
    assert seen["ok"] is True
    assert seen["result"][0]["text"] == TEXTS[0]


def test_the_model_can_use_tools_one_after_another(doc, monkeypatch):
    calls = script_agent(
        monkeypatch,
        [
            tool_reply(tool_call("search_document", {"query": "moon"}, call_id="c1")),
            tool_reply(tool_call("search_document", {"query": "nile"}, call_id="c2")),
            text_reply("Both done."),
        ],
    )

    result = run_agent(DOC, "x")

    assert [s["arguments"]["query"] for s in result["steps"]] == ["moon", "nile"]
    assert [m["role"] for m in calls[2]["messages"]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert [c["tool_choice"] for c in calls] == ["auto", "auto", "auto"]


def test_every_tool_call_of_one_reply_is_run_and_answered_in_order(doc, monkeypatch):
    calls = script_agent(
        monkeypatch,
        [
            tool_reply(
                tool_call("search_document", {"query": "moon"}, call_id="a"),
                tool_call("search_document", {"query": "nile"}, call_id="b"),
            ),
            text_reply("done"),
        ],
    )

    result = run_agent(DOC, "x")

    assert [s["arguments"]["query"] for s in result["steps"]] == ["moon", "nile"]
    assert [m["tool_call_id"] for m in tool_messages(calls[1]["messages"])] == ["a", "b"]


# ---------- the tools run on the right document ----------


def test_the_model_cannot_read_another_document(doc, monkeypatch):
    add_doc(OTHER_DOC, ["the other document talks about bananas"])
    script_agent(
        monkeypatch,
        [tool_reply(tool_call("search_document", {"query": "bananas", "doc_id": OTHER_DOC})), text_reply("done")],
    )

    result = run_agent(DOC, "x")

    assert result["steps"][0]["ok"] is True
    assert all("banana" not in p["text"] for p in result["steps"][0]["output"])


def test_make_flashcards_runs_the_real_generation_and_the_cards_are_kept_in_the_steps(doc, monkeypatch):
    install_llm(monkeypatch, generate=json.dumps([CARD]))
    calls = script_agent(
        monkeypatch,
        [tool_reply(tool_call("make_flashcards", {"num_cards": 1})), text_reply("Made 1 flashcard.")],
    )

    result = run_agent(DOC, "make a flashcard")

    assert result["steps"][0]["output"] == [CARD]
    assert as_seen_by_the_model(tool_messages(calls[1]["messages"])[0])["result"] == [CARD]


# ---------- a tool call goes wrong: the model is told, the loop goes on ----------


def test_an_unknown_tool_is_reported_to_the_model(doc, monkeypatch):
    calls = script_agent(monkeypatch, [tool_reply(tool_call("delete_everything")), text_reply("Sorry.")])

    result = run_agent(DOC, "x")

    (step,) = result["steps"]
    assert step["ok"] is False
    assert "delete_everything" in step["error"]
    seen = as_seen_by_the_model(tool_messages(calls[1]["messages"])[0])
    assert seen["ok"] is False
    assert "search_document" in seen["error"]  # it lists the tools that do exist
    assert result["answer"] == "Sorry."


def test_a_model_that_sends_bad_arguments_is_told_why_and_can_try_again(doc, monkeypatch):
    calls = script_agent(
        monkeypatch,
        [
            tool_reply(tool_call("search_document", {"query": ""}, call_id="c1")),
            tool_reply(tool_call("search_document", {"query": "chloroplast"}, call_id="c2")),
            text_reply("In the chloroplast."),
        ],
    )

    result = run_agent(DOC, "x")

    assert [s["ok"] for s in result["steps"]] == [False, True]
    assert "query" in result["steps"][0]["error"]
    told = as_seen_by_the_model(tool_messages(calls[1]["messages"])[0])
    assert told["ok"] is False
    assert "query" in told["error"]
    assert result["answer"] == "In the chloroplast."


def test_arguments_that_could_not_be_parsed_are_reported_and_the_tool_does_not_run(doc, monkeypatch):
    seen = []
    monkeypatch.setattr(extras, "generate_flashcards", lambda *args: seen.append(args) or [CARD])
    script_agent(
        monkeypatch,
        [
            tool_reply(tool_call("make_flashcards", error="arguments are not valid JSON: '{oops'")),
            text_reply("ok"),
        ],
    )

    (step,) = run_agent(DOC, "x")["steps"]

    assert step["ok"] is False
    assert "not valid JSON" in step["error"]
    assert seen == []


def test_a_tool_that_fails_because_the_llm_is_down_is_reported_not_raised(doc, monkeypatch):
    install_llm(monkeypatch, generate=LLMError("OpenRouter trả lỗi 429: slow down"))
    script_agent(
        monkeypatch,
        [tool_reply(tool_call("make_flashcards", {"num_cards": 1})), text_reply("I could not make flashcards.")],
    )

    result = run_agent(DOC, "flashcards please")

    (step,) = result["steps"]
    assert step["ok"] is False
    assert "429" in step["error"]
    assert result["answer"] == "I could not make flashcards."


def test_a_bug_inside_a_tool_is_not_hidden_as_a_tool_error(doc, monkeypatch):
    def broken(doc_id, num_cards):
        raise KeyError("a real bug")

    monkeypatch.setattr(extras, "generate_flashcards", broken)
    script_agent(monkeypatch, [tool_reply(tool_call("make_flashcards")), text_reply("x")])

    with pytest.raises(KeyError):
        run_agent(DOC, "x")


def test_a_document_that_is_gone_raises_file_not_found_for_the_api_to_turn_into_a_404(monkeypatch):
    script_agent(monkeypatch, [tool_reply(SEARCH_MOON), text_reply("x")])

    with pytest.raises(FileNotFoundError):
        run_agent(DOC, "x")


# ---------- limits ----------


def test_the_number_of_tool_runs_is_limited_but_every_call_still_gets_an_answer(doc, monkeypatch):
    many = [tool_call("search_document", {"query": "moon"}, call_id=f"c{i}") for i in range(MAX_TOOL_CALLS + 2)]
    calls = script_agent(monkeypatch, [tool_reply(*many), text_reply("done")])

    result = run_agent(DOC, "x")

    assert [s["ok"] for s in result["steps"]] == [True] * MAX_TOOL_CALLS + [False, False]
    assert "Too many" in result["steps"][-1]["error"]
    assert [m["tool_call_id"] for m in tool_messages(calls[1]["messages"])] == [c.id for c in many]


def test_a_huge_tool_result_is_cut_for_the_model_but_kept_whole_in_the_steps(doc, monkeypatch):
    monkeypatch.setattr(extras, "summarize_document", lambda doc_id: {"summary": "x" * 20000, "section_summaries": None})
    calls = script_agent(monkeypatch, [tool_reply(tool_call("summarize")), text_reply("done")])

    result = run_agent(DOC, "summary")

    assert result["steps"][0]["output"] == {"summary": "x" * 20000}
    content = tool_messages(calls[1]["messages"])[0]["content"]
    assert len(content) < agent.MAX_RESULT_CHARS + 50
    assert content.endswith("...[truncated]")


def test_the_last_turn_may_not_call_tools(doc, monkeypatch):
    calls = script_agent(monkeypatch, [tool_reply(SEARCH_MOON), text_reply("Answer from what I found.")])

    result = run_agent(DOC, "x", max_steps=2)

    assert [c["tool_choice"] for c in calls] == ["auto", "none"]
    assert result["answer"] == "Answer from what I found."


def test_with_one_step_the_model_answers_without_tools(doc, monkeypatch):
    calls = script_agent(monkeypatch, [text_reply("Direct answer.")])

    result = run_agent(DOC, "x", max_steps=1)

    assert [c["tool_choice"] for c in calls] == ["none"]
    assert result["answer"] == "Direct answer."


def test_a_model_that_never_stops_asking_for_tools_gets_exactly_max_steps_calls(doc, monkeypatch):
    calls = script_agent(monkeypatch, [tool_reply(SEARCH_MOON)])  # the same reply, forever

    with pytest.raises(AgentError):
        run_agent(DOC, "x")

    assert len(calls) == agent.MAX_STEPS
    assert calls[-1]["tool_choice"] == "none"


def test_an_agent_error_is_an_llm_error_so_the_api_answers_502():
    assert issubclass(AgentError, LLMError)


def test_max_steps_below_one_is_a_programming_error(doc):
    with pytest.raises(ValueError):
        run_agent(DOC, "x", max_steps=0)


def test_an_llm_failure_between_turns_is_not_swallowed(doc, monkeypatch):
    script_agent(monkeypatch, [tool_reply(SEARCH_MOON), LLMError("OpenRouter trả lỗi 502: bad gateway")])

    with pytest.raises(LLMError, match="502"):
        run_agent(DOC, "x")




# ---------- the last turn: tools are gone, the model must really answer ----------


def test_the_last_turn_tells_the_model_it_can_no_longer_use_tools(doc, monkeypatch):
    calls = script_agent(monkeypatch, [tool_reply(SEARCH_MOON), text_reply("Answer from what I found.")])

    run_agent(DOC, "x", max_steps=2)

    assert calls[-1]["messages"][-1] == {"role": "user", "content": agent.FINAL_TURN_NOTICE}


def test_the_notice_is_also_sent_when_there_is_only_one_step(doc, monkeypatch):
    calls = script_agent(monkeypatch, [text_reply("Direct answer.")])

    run_agent(DOC, "x", max_steps=1)

    assert [m["role"] for m in calls[0]["messages"]] == ["system", "user", "user"]
    assert calls[0]["messages"][-1]["content"] == agent.FINAL_TURN_NOTICE


def test_the_notice_is_not_sent_while_the_model_may_still_use_tools(doc, monkeypatch):
    calls = script_agent(
        monkeypatch,
        [tool_reply(SEARCH_MOON), tool_reply(SEARCH_MOON), text_reply("done")],
    )

    run_agent(DOC, "x", max_steps=3)

    for call in calls[:-1]:
        assert all(m.get("content") != agent.FINAL_TURN_NOTICE for m in call["messages"])


# ---------- a tool call written as text is not an answer ----------

WRITTEN_AS_TEXT = {
    "search call": 'search_document(query="photosynthesis")',
    "call with spaces around it": '  \n make_flashcards(num_cards=2)\n',
    "call without arguments": "summarize()",
}


@pytest.mark.parametrize("text", WRITTEN_AS_TEXT.values(), ids=WRITTEN_AS_TEXT.keys())
def test_a_last_turn_answer_that_is_a_tool_call_written_as_text_is_an_agent_error(doc, monkeypatch, text):
    script_agent(monkeypatch, [text_reply(text)])

    with pytest.raises(AgentError, match="test/agent"):
        run_agent(DOC, "x", max_steps=1)


def test_the_same_goes_for_an_answer_on_a_turn_where_tools_were_allowed(doc, monkeypatch):
    script_agent(monkeypatch, [text_reply('search_document(query="x")')])

    with pytest.raises(AgentError):
        run_agent(DOC, "x", max_steps=3)


def test_an_answer_that_only_mentions_a_tool_name_is_a_normal_answer(doc, monkeypatch):
    script_agent(monkeypatch, [text_reply("search_document found it: the chloroplast (p. 1).")])

    result = run_agent(DOC, "x")

    assert result["answer"] == "search_document found it: the chloroplast (p. 1)."