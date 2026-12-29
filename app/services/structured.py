"""Reading structured data out of LLM replies, and asking again when the format is wrong."""
import json
import re
from typing import Any, Iterator, List, Optional, Tuple

from pydantic import TypeAdapter, ValidationError

from app.services import llm_client
from app.services.llm_client import LLMError

MAX_PROBLEM_CHARS = 300
RETRY_PROMPT = (
    "Câu trả lời trước không dùng được: {problem}.\n"
    "Hãy trả lời lại, CHỈ gồm một mảng JSON hợp lệ đúng định dạng đã yêu cầu, không thêm chữ nào khác."
)


class StructuredOutputError(LLMError):
    """The LLM kept answering in the wrong format after every retry (an LLMError, so the API answers 502)."""


def iter_json_blocks(raw: str) -> Iterator:
    """Yield every complete JSON object or array found in `raw`, in order of appearance.

    LLMs wrap JSON in prose, so a reply can hold braces that are not JSON, or several JSON values.
    Each candidate start (`{` or `[`) is decoded with `raw_decode`, which stops where the value ends.
    A start that does not decode is skipped.
    """
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        starts = [i for i in (raw.find("[", pos), raw.find("{", pos)) if i != -1]
        if not starts:
            return
        start = min(starts)
        try:
            value, end = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        yield value
        pos = end


def extract_json(raw: str):
    """Return the first JSON value of an LLM reply (markdown fences and extra text are ignored)."""
    raw = raw.strip()
    raw = re.sub(r"^```(json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    for block in iter_json_blocks(raw):
        return block
    raise ValueError(f"Không parse được JSON:\n{raw[:400]}")



def _describe(error: ValidationError) -> str:
    """Short text for the first problems of one element, e.g. "answer: Field required"."""
    parts = []
    for err in error.errors()[:2]:
        where = ".".join(str(part) for part in err["loc"])
        parts.append(f"{where}: {err['msg']}" if where else err["msg"])
    return ", ".join(parts)


def _read_items(raw: str, adapter: TypeAdapter) -> Tuple[list, Optional[str]]:
    """Return (valid_items, problem). `problem` is None when the reply is acceptable."""
    problem = "không thấy mảng JSON nào trong câu trả lời"
    saw_empty_array = False
    for block in iter_json_blocks(raw):
        if not isinstance(block, list):
            continue
        if not block:
            saw_empty_array = True  # well formed: the model chose to return nothing
            continue
        items, problems = [], []
        for index, element in enumerate(block):
            try:
                items.append(adapter.validate_python(element))
            except ValidationError as e:
                problems.append(f"phần tử {index}: {_describe(e)}")
        if items:
            return items, None
        problem = "; ".join(problems[:3])
    if saw_empty_array:
        return [], None
    return [], problem


def complete_structured(
    messages: List[dict],
    item_type: Any,
    *,
    max_retries: int = 2,
    temperature: float = 0.3,
    max_tokens: int = 1024,
) -> list:
    """Ask the LLM for a JSON array and return its elements as validated `item_type` objects.

    - Each element is validated on its own. Invalid elements are dropped, so one bad card does
      not throw away the good ones.
    - If the reply has no JSON array, or no valid element, the problem is sent back to the model
      and it is asked again, up to `max_retries` more times.
    - A failing LLM call (network, HTTP status) is not retried here: it raises LLMError as before.
    - After the last attempt it raises StructuredOutputError.
    """
    adapter = TypeAdapter(item_type)
    conversation = list(messages)
    problem = ""
    for _ in range(max_retries + 1):
        raw = llm_client.chat_completion(conversation, temperature=temperature, max_tokens=max_tokens)
        items, found = _read_items(raw, adapter)
        if found is None:
            return items
        problem = found[:MAX_PROBLEM_CHARS]
        conversation = conversation + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": RETRY_PROMPT.format(problem=problem)},
        ]
    raise StructuredOutputError(f"LLM trả về sai định dạng sau {max_retries + 1} lần thử: {problem}")