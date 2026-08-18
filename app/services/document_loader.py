"""
Bước 1 (phần a) — Ingest tài liệu: đọc file và extract text theo từng "trang".

Định dạng hỗ trợ:
  .pdf   — pdfplumber, mỗi trang PDF = 1 PageText (số trang thật)
  .docx  — python-docx, chia trang ảo ~1800 ký tự
  .txt   — built-in, chia trang ảo
  .md    — built-in (markdown = text thuần), chia trang ảo
  .xlsx  — openpyxl, mỗi sheet = 1 "trang", cell → text có cấu trúc
  .xls   — xlrd (Excel cũ), mỗi sheet = 1 "trang"
  .csv   — csv built-in, toàn bộ bảng → text, chia trang ảo
  .pptx  — python-pptx, mỗi slide = 1 "trang"
  .html/.htm — BeautifulSoup strip tags, chia trang ảo
  .epub  — EbookLib, mỗi chapter = 1 "trang"

Với tất cả loại không có trang vật lý rõ ràng, ta dùng "trang ảo"
(gộp ~VIRTUAL_PAGE_CHARS ký tự mỗi trang) để vẫn có số liệu trích dẫn tương đối.
"""
import csv
import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

VIRTUAL_PAGE_CHARS = 1800  # ký tự mỗi "trang ảo" cho DOCX/TXT/CSV/...


@dataclass
class PageText:
    page: int   # số trang thật (PDF/PPTX) hoặc trang ảo
    text: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _split_into_virtual_pages(full_text: str) -> List[PageText]:
    """Chia text dài thành các trang ảo ~VIRTUAL_PAGE_CHARS ký tự."""
    full_text = full_text.strip()
    if not full_text:
        return []
    pages = []
    for i in range(0, len(full_text), VIRTUAL_PAGE_CHARS):
        chunk = full_text[i: i + VIRTUAL_PAGE_CHARS].strip()
        if chunk:
            pages.append(PageText(page=len(pages) + 1, text=chunk))
    return pages


def _clean(text: str) -> str:
    """Bỏ khoảng trắng thừa, giữ newline đơn."""
    import re
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# ── Extractors ────────────────────────────────────────────────────────────────

def extract_pdf(path: str) -> List[PageText]:
    import pdfplumber
    pages: List[PageText] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = _clean(text)
            if text:
                pages.append(PageText(page=i, text=text))
    return pages


def extract_docx(path: str) -> List[PageText]:
    from docx import Document as DocxDocument
    doc = DocxDocument(path)
    parts = []
    for para in doc.paragraphs:
        t = para.text.strip()
        if t:
            parts.append(t)
    # Bảng trong DOCX
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    full_text = _clean("\n".join(parts))
    return _split_into_virtual_pages(full_text)


def extract_txt(path: str) -> List[PageText]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read()
    return _split_into_virtual_pages(_clean(full_text))


def extract_md(path: str) -> List[PageText]:
    """Markdown = text thuần, xử lý như TXT."""
    return extract_txt(path)


def extract_xlsx(path: str) -> List[PageText]:
    """
    Excel .xlsx — mỗi sheet thành 1 "trang".
    Mỗi dòng → "Cột1: giá trị | Cột2: giá trị | ..." để giữ ngữ cảnh header.
    """
    import openpyxl
    pages: List[PageText] = []
    wb = openpyxl.load_workbook(path, data_only=True)
    for sheet_idx, ws in enumerate(wb.worksheets, start=1):
        rows_text = []
        headers = []
        for row_idx, row in enumerate(ws.iter_rows(values_only=True)):
            # Lấy hàng đầu tiên có dữ liệu làm header
            if row_idx == 0:
                headers = [str(c) if c is not None else f"Cột{i+1}"
                           for i, c in enumerate(row)]
                rows_text.append("  |  ".join(headers))
                continue
            cells = [str(c) if c is not None else "" for c in row]
            if any(c for c in cells):  # bỏ dòng trắng hoàn toàn
                if headers:
                    line = "  |  ".join(
                        f"{h}: {v}" for h, v in zip(headers, cells) if v
                    )
                else:
                    line = "  |  ".join(c for c in cells if c)
                if line:
                    rows_text.append(line)

        if rows_text:
            sheet_name = ws.title or f"Sheet{sheet_idx}"
            text = _clean(f"[Sheet: {sheet_name}]\n" + "\n".join(rows_text))
            # Nếu sheet dài, chia trang ảo; nếu không thì 1 trang
            sub_pages = _split_into_virtual_pages(text)
            for sp in sub_pages:
                pages.append(PageText(
                    page=len(pages) + 1,
                    text=f"[Sheet: {sheet_name}] " + sp.text,
                ))
    return pages


def extract_xls(path: str) -> List[PageText]:
    """Excel .xls (định dạng cũ trước 2007) dùng xlrd."""
    import xlrd
    pages: List[PageText] = []
    wb = xlrd.open_workbook(path)
    for sheet_idx in range(wb.nsheets):
        ws = wb.sheet_by_index(sheet_idx)
        rows_text = []
        headers = []
        for row_idx in range(ws.nrows):
            row = [str(ws.cell_value(row_idx, col)) for col in range(ws.ncols)]
            if row_idx == 0:
                headers = row
                rows_text.append("  |  ".join(headers))
                continue
            if any(c.strip() for c in row):
                if headers:
                    line = "  |  ".join(
                        f"{h}: {v}" for h, v in zip(headers, row) if v.strip()
                    )
                else:
                    line = "  |  ".join(c for c in row if c.strip())
                if line:
                    rows_text.append(line)

        if rows_text:
            sheet_name = ws.name or f"Sheet{sheet_idx+1}"
            text = _clean(f"[Sheet: {sheet_name}]\n" + "\n".join(rows_text))
            sub_pages = _split_into_virtual_pages(text)
            for sp in sub_pages:
                pages.append(PageText(page=len(pages) + 1,
                                      text=f"[Sheet: {sheet_name}] " + sp.text))
    return pages


def extract_csv(path: str) -> List[PageText]:
    """
    CSV — đọc bằng csv.DictReader để giữ header làm ngữ cảnh.
    Mỗi dòng → "Cột1: val | Cột2: val | ..."
    """
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        # Sniff delimiter tự động
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
        except csv.Error:
            dialect = csv.excel  # fallback comma

        reader = csv.DictReader(f, dialect=dialect)
        rows_text = []
        if reader.fieldnames:
            rows_text.append("  |  ".join(str(h) for h in reader.fieldnames))
        for row in reader:
            line = "  |  ".join(
                f"{k}: {v}" for k, v in row.items() if v and str(v).strip()
            )
            if line:
                rows_text.append(line)

    full_text = _clean("\n".join(rows_text))
    return _split_into_virtual_pages(full_text)


def extract_pptx(path: str) -> List[PageText]:
    """
    PowerPoint — mỗi slide = 1 trang.
    Đọc title + body text của tất cả shape trên mỗi slide.
    """
    from pptx import Presentation
    from pptx.util import Pt

    prs = Presentation(path)
    pages: List[PageText] = []
    for slide_idx, slide in enumerate(prs.slides, start=1):
        parts = []
        # Ưu tiên title trước
        title_shape = slide.shapes.title
        if title_shape and title_shape.has_text_frame:
            title = title_shape.text_frame.text.strip()
            if title:
                parts.append(f"[Slide {slide_idx} — {title}]")

        for shape in slide.shapes:
            if shape == title_shape:
                continue
            if shape.has_text_frame:
                for para in shape.text_frame.paragraphs:
                    t = para.text.strip()
                    if t:
                        parts.append(t)
            # Bảng trong slide
            if shape.has_table:
                for row in shape.table.rows:
                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    )
                    if row_text:
                        parts.append(row_text)

        text = _clean("\n".join(parts))
        if text:
            pages.append(PageText(page=slide_idx, text=text))
    return pages


def extract_html(path: str) -> List[PageText]:
    """HTML/HTM — dùng BeautifulSoup để strip tags, giữ text có nghĩa."""
    from bs4 import BeautifulSoup
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    soup = BeautifulSoup(raw, "lxml")
    # Xoá script, style, nav, footer
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    text = _clean(soup.get_text(separator="\n"))
    return _split_into_virtual_pages(text)


def extract_epub(path: str) -> List[PageText]:
    """EPUB — dùng EbookLib, mỗi chapter/item có text = 1 "trang"."""
    import ebooklib
    from ebooklib import epub
    from bs4 import BeautifulSoup

    warnings.filterwarnings("ignore", category=UserWarning, module="ebooklib")
    book = epub.read_epub(path, options={"ignore_ncx": True})
    pages: List[PageText] = []
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        raw = item.get_content().decode("utf-8", errors="ignore")
        soup = BeautifulSoup(raw, "lxml")
        text = _clean(soup.get_text(separator="\n"))
        if len(text) > 50:  # bỏ qua chapter quá ngắn (nav, cover...)
            sub_pages = _split_into_virtual_pages(text)
            for sp in sub_pages:
                pages.append(PageText(page=len(pages) + 1, text=sp.text))
    return pages


# ── Entry point ───────────────────────────────────────────────────────────────

EXTRACTOR_MAP = {
    ".pdf":  extract_pdf,
    ".docx": extract_docx,
    ".txt":  extract_txt,
    ".md":   extract_md,
    ".xlsx": extract_xlsx,
    ".xls":  extract_xls,
    ".csv":  extract_csv,
    ".pptx": extract_pptx,
    ".html": extract_html,
    ".htm":  extract_html,
    ".epub": extract_epub,
}


def load_document(path: str, ext: str) -> List[PageText]:
    """
    Điểm vào chung: chọn extractor theo phần mở rộng file.
    Raise ValueError nếu định dạng không được hỗ trợ.
    """
    ext = ext.lower()
    extractor = EXTRACTOR_MAP.get(ext)
    if not extractor:
        supported = ", ".join(sorted(EXTRACTOR_MAP.keys()))
        raise ValueError(
            f"Định dạng '{ext}' chưa được hỗ trợ. "
            f"Các định dạng hỗ trợ: {supported}"
        )
    return extractor(path)