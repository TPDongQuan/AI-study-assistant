"""
Các hàm tiện ích liên quan tới file: lưu file upload, sinh ID, kiểm tra định dạng.
"""
import os
import uuid
from pathlib import Path
from fastapi import UploadFile

ALLOWED_EXTENSIONS = {
    # Văn bản
    ".pdf", ".docx", ".txt", ".md",
    # Bảng tính
    ".xlsx", ".xls", ".csv",
    # Trình chiếu
    ".pptx",
    # Web / Ebook
    ".html", ".htm", ".epub",
}

EXTENSION_LABELS = {
    ".pdf":  "PDF",
    ".docx": "Word",
    ".txt":  "Text",
    ".md":   "Markdown",
    ".xlsx": "Excel",
    ".xls":  "Excel (cũ)",
    ".csv":  "CSV",
    ".pptx": "PowerPoint",
    ".html": "HTML",
    ".htm":  "HTML",
    ".epub": "EPUB",
}


def get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def is_allowed_file(filename: str) -> bool:
    return get_extension(filename) in ALLOWED_EXTENSIONS


def get_allowed_extensions_str() -> str:
    """Trả về chuỗi mô tả các định dạng được hỗ trợ, dùng cho thông báo lỗi."""
    return ", ".join(sorted(ALLOWED_EXTENSIONS))


def generate_doc_id() -> str:
    return uuid.uuid4().hex[:12]


async def save_upload_file(upload_file: UploadFile, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    ext = get_extension(upload_file.filename)
    dest_path = os.path.join(dest_dir, f"raw{ext}")
    content = await upload_file.read()
    with open(dest_path, "wb") as f:
        f.write(content)
    await upload_file.seek(0)
    return dest_path