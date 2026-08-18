"""
Bước 2 (phần b) — Lưu trữ vector: mỗi tài liệu upload có 1 FAISS index riêng (IndexFlatIP trên vector đã normalize = cosine similarity), chạy hoàn toàn
trong RAM. Đồng thời ghi ra đĩa (storage/{doc_id}/) để không mất dữ liệu khi
restart server.

Cấu trúc lưu trên đĩa cho mỗi doc_id:
storage/{doc_id}/index.faiss -> FAISS index nhị phân
storage/{doc_id}/meta.pkl -> list[dict] metadata từng chunk (text, page, chunk_id)
storage/{doc_id}/info.json -> thông tin tổng quan (filename, số trang, thời gian upload...)
"""
import json
import os
import pickle
from datetime import datetime
from typing import Dict, List, Optional

import faiss
import numpy as np

from app.config import settings
from app.services.chunking import Chunk

# Cache trong RAM: doc_id -> {"index": faiss.Index, "meta": List[dict]}
_CACHE: Dict[str, Dict] = {}


def _doc_dir(doc_id: str) -> str:
    return os.path.join(settings.STORAGE_DIR, doc_id)


def create_index(
    doc_id: str,
    filename: str,
    chunks: List[Chunk],
    vectors: np.ndarray,
    num_pages: int,
) -> None:
    """
    Tạo mới FAISS index cho 1 tài liệu, lưu cả vào RAM cache và xuống đĩa.
    """
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product trên vector đã normalize = cosine similarity
    index.add(vectors)

    meta = [
        {"chunk_id": c.chunk_id, "page": c.page, "text": c.text} for c in chunks
    ]

    doc_dir = _doc_dir(doc_id)
    os.makedirs(doc_dir, exist_ok=True)

    faiss.write_index(index, os.path.join(doc_dir, "index.faiss"))
    with open(os.path.join(doc_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    info = {
        "doc_id": doc_id,
        "filename": filename,
        "num_pages": num_pages,
        "num_chunks": len(chunks),
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(doc_dir, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    _CACHE[doc_id] = {"index": index, "meta": meta}


def _load_from_disk(doc_id: str) -> Optional[Dict]:
    doc_dir = _doc_dir(doc_id)
    index_path = os.path.join(doc_dir, "index.faiss")
    meta_path = os.path.join(doc_dir, "meta.pkl")

    if not (os.path.exists(index_path) and os.path.exists(meta_path)):
        return None

    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    data = {"index": index, "meta": meta}
    _CACHE[doc_id] = data
    return data


def get_store(doc_id: str) -> Optional[Dict]:
    """
    Lấy index + metadata của 1 doc_id, ưu tiên RAM cache, fallback đọc từ đĩa.
    """
    if doc_id in _CACHE:
        return _CACHE[doc_id]
    return _load_from_disk(doc_id)


def search(doc_id: str, query_vector: np.ndarray, top_k: int) -> List[Dict]:
    """
    Tìm top_k chunk gần nhất với query_vector trong index của doc_id.
    Trả về list dict: {chunk_id, page, text, score}
    """
    store = get_store(doc_id)
    if store is None:
        raise FileNotFoundError(f"Không tìm thấy tài liệu với doc_id={doc_id}")

    index = store["index"]
    meta = store["meta"]

    top_k = min(top_k, index.ntotal)
    scores, indices = index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        item = dict(meta[idx])
        item["score"] = float(score)
        results.append(item)
    return results


def get_all_chunks(doc_id: str) -> List[Dict]:
    """
    Lấy toàn bộ chunk (dùng cho summary/flashcard/quiz - cần đọc hết tài liệu).
    """
    store = get_store(doc_id)
    if store is None:
        raise FileNotFoundError(f"Không tìm thấy tài liệu với doc_id={doc_id}")
    return store["meta"]


def get_info(doc_id: str) -> Optional[Dict]:
    info_path = os.path.join(_doc_dir(doc_id), "info.json")
    if not os.path.exists(info_path):
        return None
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_documents() -> List[Dict]:
    if not os.path.isdir(settings.STORAGE_DIR):
        return []
    docs = []
    for doc_id in os.listdir(settings.STORAGE_DIR):
        info = get_info(doc_id)
        if info:
            docs.append(info)
    docs.sort(key=lambda d: d["uploaded_at"], reverse=True)
    return docs


def delete_document(doc_id: str) -> bool:
    import shutil

    doc_dir = _doc_dir(doc_id)
    if not os.path.isdir(doc_dir):
        return False
    shutil.rmtree(doc_dir)
    _CACHE.pop(doc_id, None)
    return True
