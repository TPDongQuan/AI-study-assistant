"""Test doubles used across the test suite.
- Mục đích: model thật (MiniLM trên torch) nặng, chậm và cần tải về. 
Test dùng một bộ mã hóa giả nhẹ nhưng vẫn có ý nghĩa: các văn bản dùng chung từ thì có vector gần nhau
"""
import re
import zlib

import numpy as np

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