"""Generation across batches: fair sharing, tolerance of one bad batch, and error reporting."""
import json

import pytest
from pydantic import BaseModel

from app.services import extras
from app.services.llm_client import LLMError
from app.services.structured import StructuredOutputError
from tests.helpers import script_llm


class Card(BaseModel):
    question: str


def make_chunks(*sizes):
    """One chunk per size (in characters), one page per chunk."""
    return [{"chunk_id": i, "page": i + 1, "text": "x" * size} for i, size in enumerate(sizes)]


def build_messages(text, share, page_start, page_end):
    return [{"role": "user", "content": f"share={share} pages={page_start}-{page_end}"}]


def run(chunks, generate_total=6):
    return extras._generate_across_batches(
        chunks, generate_total, build_messages, max_tokens=100, item_type=Card
    )


def cards(*names):
    return json.dumps([{"question": name} for name in names])


def test_candidates_are_interleaved_across_batches(monkeypatch):
    script_llm(monkeypatch, [cards("A1", "A2", "A3"), cards("B1", "B2")])
    result = run(make_chunks(4000, 4000))  # two batches of one chunk each
    assert [c["question"] for c in result] == ["A1", "B1", "A2", "B2", "A3"]


def test_share_of_each_batch_is_proportional_to_its_size(monkeypatch):
    calls = script_llm(monkeypatch, ["[]", "[]"])
    run(make_chunks(4000, 5000, 1000), generate_total=6)  # batches of 4000 and 6000 characters
    assert [m[0]["content"] for m in calls] == ["share=2 pages=1-1", "share=4 pages=2-3"]


def test_one_failing_batch_does_not_lose_the_others(monkeypatch):
    script_llm(monkeypatch, [LLMError("boom"), cards("B1"), "not json at all"])
    result = run(make_chunks(4000, 4000, 4000))
    assert [c["question"] for c in result] == ["B1"]


def test_a_batch_that_keeps_answering_in_the_wrong_format_contributes_nothing(monkeypatch):
    # The second batch gets an object instead of an array on every attempt (the last reply repeats).
    script_llm(monkeypatch, [cards("A1"), '{"question": "not a list"}'])
    result = run(make_chunks(4000, 4000))
    assert [c["question"] for c in result] == ["A1"]


def test_empty_lists_from_every_batch_are_not_an_error(monkeypatch):
    script_llm(monkeypatch, ["[]", "[]"])
    assert run(make_chunks(4000, 4000)) == []


def test_when_every_batch_fails_the_llm_error_is_raised(monkeypatch):
    script_llm(monkeypatch, [LLMError("OpenRouter 504"), LLMError("OpenRouter 504")])
    with pytest.raises(LLMError, match="504"):
        run(make_chunks(4000, 4000))


def test_when_every_batch_keeps_returning_invalid_json_a_structured_output_error_is_raised(monkeypatch):
    script_llm(monkeypatch, ["nope", "still nope"])
    with pytest.raises(StructuredOutputError):
        run(make_chunks(4000, 4000))