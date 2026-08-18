"""
Bước 1 (phần b) — Chia nhỏ text thành các chunk ~500-800 ký tự, overlap ~100 ký tự.
"""
import re
from dataclasses import dataclass
from typing import List

from app.services.document_loader import PageText


@dataclass
class Chunk:
    chunk_id: int
    page: int
    text: str


def _find_break_point(text: str, ideal_end: int) -> int:
    """
    Tìm điểm ngắt gần `ideal_end` nhất (lùi về trước tối đa 80 ký tự) tại
    dấu câu hoặc khoảng trắng, để tránh cắt ngang từ.
    """
    if ideal_end >= len(text):
        return len(text)

    window_start = max(0, ideal_end - 80)
    window = text[window_start:ideal_end]

    # Ưu tiên cắt sau dấu câu kết thúc câu
    matches = list(re.finditer(r"[.!?\n]", window))
    if matches:
        return window_start + matches[-1].end()

    # Không có thì cắt tại khoảng trắng gần nhất
    space_idx = window.rfind(" ")
    if space_idx != -1:
        return window_start + space_idx + 1

    return ideal_end


def chunk_pages(
    pages: List[PageText],
    chunk_size: int = 700,
    overlap: int = 100,
) -> List[Chunk]:
    """
    Chia danh sách các trang thành các chunk có overlap.
    Mỗi chunk giữ nguyên số trang gốc để phục vụ trích dẫn nguồn.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap phải nhỏ hơn chunk_size")

    chunks: List[Chunk] = []
    chunk_id = 0

    for page in pages:
        text = page.text
        n = len(text)

        if n <= chunk_size:
            chunks.append(Chunk(chunk_id=chunk_id, page=page.page, text=text))
            chunk_id += 1
            continue

        start = 0
        while start < n:
            ideal_end = start + chunk_size
            end = _find_break_point(text, min(ideal_end, n))
            if end <= start:
                end = min(ideal_end, n)

            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(chunk_id=chunk_id, page=page.page, text=piece))
                chunk_id += 1

            if end >= n:
                break
            start = max(end - overlap, start + 1)  # đảm bảo luôn tiến về phía trước

    return chunks
