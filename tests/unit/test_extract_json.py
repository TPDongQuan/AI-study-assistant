"""_extract_json must return the first complete JSON value of a messy LLM reply."""
import pytest

from app.services import extras

CASES = {
    "two objects": ('Here: {"a": 1} and also {"b": 2}', {"a": 1}),
    "two arrays": ('Cards: [{"q": "Q1"}] Want more? [{"q": "Q2"}]', [{"q": "Q1"}]),
    "braces in the prose before the json": ('Use {braces} sparingly: [{"q": 1}]', [{"q": 1}]),
    "closing brace inside a string": ('Answer: {"text": "a } b"} (see {note})', {"text": "a } b"}),
    "fenced json with a closing remark": ('```json\n[{"q": 1}]\n```\nHope {this} helps', [{"q": 1}]),
}


@pytest.mark.parametrize("raw, expected", CASES.values(), ids=CASES.keys())
def test_the_first_complete_json_value_is_returned(raw, expected):
    assert extras._extract_json(raw) == expected


def test_a_reply_without_any_json_is_a_value_error():
    with pytest.raises(ValueError):
        extras._extract_json("Sorry {not json} and [also not]")