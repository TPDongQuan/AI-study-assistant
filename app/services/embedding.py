"""
Bước 2 (phần a) — Embedding: encode text thành vector bằng model nhỏ `all-MiniLM-L6-v2`.

Model được load 1 lần duy nhất (singleton) để tránh tốn RAM/thời gian load lại mỗi request.
"""
from functools import lru_cache
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import settings


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Trả về instance model đã load, cache lại để dùng xuyên suốt vòng đời app.
    """
    return SentenceTransformer(settings.EMBEDDING_MODEL)


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Encode danh sách text thành ma trận vector đã chuẩn hoá L2 (để dùng
    cosine similarity thông qua inner product trong FAISS).
    """
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,  # chuẩn hoá sẵn -> inner product = cosine similarity
        show_progress_bar=False,
    )
    return vectors.astype("float32")


def embed_query(text: str) -> np.ndarray:
    """
    Encode 1 câu hỏi -> vector 2D shape (1, dim) để đưa vào FAISS search.
    """
    return embed_texts([text])
