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
import re
from datetime import datetime
from typing import Dict, List, Optional

import faiss
import numpy as np

from app.config import settings
from app.services.chunking import Chunk

# Cache trong RAM: doc_id -> {"index": faiss.Index, "meta": List[dict]}
_CACHE: Dict[str, Dict] = {}


# generate_doc_id() tạo đúng 12 ký tự hex thường. Chỉ nhận đúng dạng đó (allowlist).
_DOC_ID_RE = re.compile(r"[0-9a-f]{12}")


def is_valid_doc_id(doc_id: object) -> bool:
    """
    Làm gì: kiểm tra doc_id có đúng dạng do hệ thống tạo ra hay không.
    doc_id đến từ URL / body request nên KHÔNG được đưa thẳng vào đường dẫn file
    (".." hoặc đường dẫn tuyệt đối sẽ thoát khỏi STORAGE_DIR).
    Dùng fullmatch (không dùng "^...$" vì "$" chấp nhận thêm 1 ký tự xuống dòng ở cuối).
    """
    return isinstance(doc_id, str) and _DOC_ID_RE.fullmatch(doc_id) is not None


def _doc_dir(doc_id: str) -> str:
    """
    Làm gì: trả về đường dẫn thư mục của 1 tài liệu (STORAGE_DIR/doc_id).
    - Input: doc_id. Output: str. Raise ValueError nếu doc_id không hợp lệ.
    """
    if not is_valid_doc_id(doc_id):
        raise ValueError(f"doc_id không hợp lệ: {doc_id!r}")
    return os.path.join(settings.STORAGE_DIR, doc_id)
"""
- Làm gì: tạo index cho tài liệu mới, rồi lưu vào RAM và xuống đĩa.
- Input: doc_id, tên file, list Chunk, ma trận vector (số chunk, dim), số trang. Output: không có (None).
"""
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

    #IndexFlatIP đo độ giống bằng tích vô hướng (inner product). Vì vector đã được normalize, tích vô hướng chính là cosine similarity. “Flat” nghĩa là so sánh với toàn bộ vector, nên kết quả chính xác và phù hợp khi mỗi tài liệu chỉ có vài trăm chunk.
    index = faiss.IndexFlatIP(dim)  # inner product trên vector đã normalize = cosine similarity
    index.add(vectors)

    # FAISS chỉ lưu vector, không lưu text. Vì vậy phải giữ meta riêng. Vị trí i trong meta khớp với vector thứ i trong index.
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

    # Lưu vào RAM ngay để lần tìm kiếm đầu không phải đọc đĩa.
    _CACHE[doc_id] = {"index": index, "meta": meta}

"""
- Làm gì: đọc index và meta từ đĩa lên RAM.
Input: doc_id. Output: dict {index, meta} hoặc None nếu thiếu file.
"""
def _load_from_disk(doc_id: str) -> Optional[Dict]:
    doc_dir = _doc_dir(doc_id)
    index_path = os.path.join(doc_dir, "index.faiss")
    meta_path = os.path.join(doc_dir, "meta.pkl")

    if not (os.path.exists(index_path) and os.path.exists(meta_path)): # Thiếu 1 trong 2 file thì coi như tài liệu không tồn tại.
        return None

    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)

    data = {"index": index, "meta": meta}
    _CACHE[doc_id] = data # Sau lần đọc đầu thì các lần sau lấy từ RAM. Đây là lý do server restart vẫn dùng được tài liệu cũ.
    return data


def get_store(doc_id: str) -> Optional[Dict]:
    """
    Lấy index + metadata của 1 doc_id, ưu tiên RAM cache, fallback đọc từ đĩa.
    - Làm gì: lấy index và meta của 1 tài liệu.
        Input: doc_id. Output: dict hoặc None.

        Thứ tự: RAM → đĩa → None. Hầu hết hàm bên dưới đều gọi hàm này thay vì tự đọc _CACHE.
    """
    if not is_valid_doc_id(doc_id):
        return None
    if doc_id in _CACHE:
        return _CACHE[doc_id]
    return _load_from_disk(doc_id)

"""
- Làm gì: tìm top_k chunk giống câu hỏi nhất. Đây là hàm quan trọng nhất của file.
Input: doc_id, vector câu hỏi (shape (1, dim)), top_k. Output: list dict {chunk_id, page, text, score}, xếp theo độ giống giảm dần.
"""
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

    top_k = min(top_k, index.ntotal) # Không cho top_k vượt số vector đang có. Tài liệu ngắn chỉ có 3 chunk mà đòi 5 thì FAISS sẽ trả về các vị trí rỗng -1.
    scores, indices = index.search(query_vector, top_k) #FAISS trả về 2 mảng: scores (độ giống) và indices (vị trí chunk). Cả hai đều có shape (1, top_k), nên bên dưới dùng [0].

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
    - Làm gì: trả về toàn bộ chunk của tài liệu.
    Input: doc_id. Output: list dict {chunk_id, page, text}.
    """
    """
    Lấy toàn bộ chunk (dùng cho summary/flashcard/quiz - cần đọc hết tài liệu).
    """
    store = get_store(doc_id)
    if store is None:
        raise FileNotFoundError(f"Không tìm thấy tài liệu với doc_id={doc_id}")
    return store["meta"]


def get_info(doc_id: str) -> Optional[Dict]:
    """
    - Làm gì: đọc info.json (tên file, số trang, ngày upload).
    Input: doc_id. Output: dict hoặc None.
    """
    if not is_valid_doc_id(doc_id):
        return None
    info_path = os.path.join(_doc_dir(doc_id), "info.json")
    if not os.path.exists(info_path):
        return None
    with open(info_path, "r", encoding="utf-8") as f:
        return json.load(f)


def list_documents() -> List[Dict]:
    """
    - Làm gì: liệt kê mọi tài liệu đã upload.
    Input: không có. Output: list info, mới nhất lên đầu.   
    """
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
    """
    - Làm gì: xóa tài liệu khỏi đĩa và RAM.
    Input: doc_id. Output: True nếu xóa được, False nếu không tồn tại.
    """
    import shutil

    if not is_valid_doc_id(doc_id):
        return False
    doc_dir = _doc_dir(doc_id)
    if not os.path.isdir(doc_dir):
        return False
    shutil.rmtree(doc_dir)
    _CACHE.pop(doc_id, None)
    return True


"""
Tóm tắt luồng dữ liệu
Tình huống	Hàm chạy	Dữ liệu đi đâu
Upload tài liệu	create_index	Ghi đĩa và RAM
Hỏi đáp	search → get_store	RAM (hoặc đĩa nếu mới restart)
Tóm tắt, flashcard, quiz	get_all_chunks	RAM
Hiển thị danh sách	list_documents → get_info	Chỉ đọc info.json
Xóa	delete_document	Xóa đĩa và RAM

"""