"""Reading structured data out of LLM replies."""
import json
import re
from typing import Iterator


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