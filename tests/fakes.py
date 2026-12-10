"""Test doubles used across the test suite.
- Mục đích: model thật (MiniLM trên torch) nặng, chậm và cần tải về. 
Test dùng một bộ mã hóa giả nhẹ nhưng vẫn có ý nghĩa: các văn bản dùng chung từ thì có vector gần nhau
"""
import json
import re
import zlib

import numpy as np
import requests

DIM = 64


class FakeEncoder:
    """Deterministic stand-in for SentenceTransformer.

    Each text becomes a hashed bag of words: every word adds 1 to one of DIM slots,
    chosen with crc32 (stable across runs, unlike Python's built-in hash()).
    Vectors are L2-normalised, so texts that share words score as similar.
    """

    def __init__(self):
        self.calls: list[list[str]] = []  # every batch of texts that was encoded

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        **kwargs,
    ):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), DIM), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode("utf-8")) % DIM] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0  # empty text: avoid dividing by zero
            vectors = vectors / norms
        return vectors



# ---------- fake LLM provider (OpenRouter over HTTP) ----------


def make_response(status=200, body=None, *, text=None) -> requests.Response:
    """A real requests.Response, so .json() fails exactly like it does in production."""
    response = requests.Response()
    response.status_code = status
    response._content = (json.dumps(body) if text is None else text).encode("utf-8")
    response.encoding = "utf-8"
    return response


def ok_body(content="Hello!", finish_reason="stop", model="test/primary") -> dict:
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}


class FakeHTTP:
    """Stands in for requests.post and records every call.

    Set `reply` for a fixed answer, or fill `queue` to answer call 1, call 2, ... in order.
    A reply that is an Exception is raised instead of returned.
    """

    def __init__(self):
        self.reply = make_response(body=ok_body())
        self.queue = []
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        reply = self.queue.pop(0) if self.queue else self.reply
        if isinstance(reply, Exception):
            raise reply
        return reply