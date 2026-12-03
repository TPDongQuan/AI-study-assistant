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

Đọc file & trích xuất text từ nhiều định dạng tài liệu:
Đây là bước đầu tiên trong toàn bộ pipeline trước cả chunking.py:
- chịu trách nhiệm đọc file đó ra text thô, bất kể định dạng gốc là gì. 
Output của file này (List[PageText]) chính là input mà chunk_pages() (đã phân tích ở lượt trước) nhận vào để cắt nhỏ tiếp.
"""
import csv
import io
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

'''
Chỉ có PDF và PPTX có khái niệm "trang" vật lý rõ ràng
Nhưng file .txt, .docx, .csv... vốn dĩ là một khối text liên tục, không có ranh giới trang tự nhiên
Nếu không xử lý gì, sẽ không có số trang nào để đưa ra.
-> Giải pháp: tự tạo ra "trang ảo" — cứ mỗi 1800 ký tự thì coi là hết 1 "trang".
đủ dài để mang thông tin ý nghĩa cho 1 lần trích dẫn, nhưng không quá dài
'''
VIRTUAL_PAGE_CHARS = 1800  # ký tự mỗi "trang ảo" cho DOCX/TXT/CSV/...


@dataclass
class PageText: # đơn vị dữ liệu đầu ra chung
    page: int   # số trang thật (PDF/PPTX) hoặc trang ảo
    text: str # nội dung text của trang/slide/sheet đó, đã được làm sạch.


# ── Helpers ───────────────────────────────────────────────────────────────────
# Hai hàm helper dùng chung
'''
_clean(text) — làm sạch text thô:
- Xử lý "rác định dạng": xuống dòng kiểu Windows (\r\n) lẫn Unix (\n), 
nhiều dòng trống liên tiếp do lỗi format gốc, nhiều khoảng trắng/tab thừa do căn lề trong bảng biểu.
làm sạch trước khi đưa vào chunking
- Logic từng bước: (1) chuẩn hóa mọi kiểu xuống dòng về \n; 
(2) nếu có từ 3 dòng trống liên tiếp trở lên, gộp lại còn tối đa 2 (giữ đoạn văn tách biệt nhưng không lãng phí); 
(3) nhiều khoảng trắng/tab liên tiếp gộp về 1 khoảng trắng; (4) cắt khoảng trắng thừa ở đầu/cuối toàn bộ text.
'''
# hàm chia trang ảo
def _split_into_virtual_pages(full_text: str) -> List[PageText]: 
    # Input/Output: text: str (thô) 1 chuỗi text dài liên tục -> str (đã chuẩn hóa) danh sách các trang ảo, mỗi trang có page tăng dần từ 1.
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

'''
Extract pdf:
- Logic: dùng pdfplumber mở PDF, lặp qua từng trang thật (enumerate(..., start=1) để đánh số từ 1 thay vì 0), 
extract text, làm sạch, chỉ giữ lại nếu có nội dung.
- Vì sao giữ số trang thật (page=i) thay vì đánh số lại từ đầu: 
người dùng có thể mở đúng trang đó trong file gốc để kiểm chứng
dù có trang bị bỏ qua (không có text), số trang được citation vẫn là số trang thật trong file gốc, không phải số thứ tự sau khi lọc.
'''

def extract_pdf(path: str) -> List[PageText]:
    import pdfplumber
    pages: List[PageText] = []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            # 1 dòng phòng thủ (defensive coding). có thể trả về None nếu trang đó không có text layer (ví dụ trang scan từ ảnh, không có chữ nhận dạng được)
            text = page.extract_text() or "" 
            text = _clean(text) 
            if text:
                pages.append(PageText(page=i, text=text))
    return pages

'''
Extract docxs:
- Logic: đọc riêng 2 loại nội dung — đoạn văn (doc.paragraphs) và bảng (doc.tables) — 
vì thư viện python-docx cung cấp chúng dưới dạng 2 collection tách biệt trong object model.
- Với bảng: mỗi hàng được join thành "cell1 | cell2 | ...", giữ được cấu trúc dạng bảng ở mức tối thiểu dưới dạng text tuyến tính.
- Ghép tất cả parts (đoạn văn + hàng bảng) lại, làm sạch, rồi chia trang ảo
- Điểm cần lưu ý (hạn chế thực tế của cách làm này): vì doc.paragraphs và doc.tables là 2 collection tách rời nhau, 
thứ tự xuất hiện thật trong tài liệu gốc (ví dụ: đoạn văn A → bảng → đoạn văn B) không được giữ nguyên
'''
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

'''
- errors="ignore": nếu file có byte không hợp lệ với UTF-8 (ví dụ file gõ bằng encoding khác), thay vì crash toàn bộ, các byte lỗi sẽ bị bỏ qua thầm lặng. 
Đây là lựa chọn ưu tiên "cố gắng đọc được càng nhiều càng tốt" hơn là "thất bại hoàn toàn".
'''
def extract_txt(path: str) -> List[PageText]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        full_text = f.read()
    return _split_into_virtual_pages(_clean(full_text))


def extract_md(path: str) -> List[PageText]:
    """Markdown = text thuần, xử lý như TXT."""
    return extract_txt(path)

'''
Extract xlsx:
Logic cốt lõi — tại sao không dump thẳng bảng ra text: LLM và embedding model đọc text theo dòng tuyến tính (linear), 
không hiểu được cấu trúc lưới 2 chiều của bảng. Nếu chỉ nối các ô lại ("A B C"), 
model sẽ không biết B là giá trị của cột nào. Giải pháp ở đây: lấy dòng đầu tiên làm header, 
sau đó với mỗi dòng dữ liệu, build chuỗi dạng 
"TênCột: giá_trị" — cách này giữ được ngữ cảnh cột-giá trị ngay trong text, giúp model hiểu đúng ý nghĩa dữ liệu (ví dụ "Điểm: 8.5" rõ nghĩa hơn nhiều so với chỉ "8.5" đứng một mình).
'''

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

'''
Extract csv:
- csv.Sniffer().sniff(sample): tự động phát hiện ký tự phân cách (delimiter) 
— vì không phải mọi CSV đều dùng dấu phẩy (,); nhiều file xuất từ Excel ở khu vực châu Âu dùng dấu chấm phẩy (;). 
Đọc trước 4096 byte đầu để "đánh hơi" định dạng, sau đó seek(0) để quay lại đầu file, 
đọc lại từ đầu bằng DictReader với dialect đã phát hiện.
'''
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

'''
Extract pptx:
- Logic: với mỗi slide, ưu tiên đọc tiêu đề (title) trước, gắn nhãn [Slide N — Tiêu đề] 
— cho model biết ngay slide này nói về chủ đề gì trước khi đọc phần nội dung chi tiết. 
Sau đó lặp các shape còn lại (bỏ qua title đã xử lý, tránh lặp lại), đọc text từ text box và bảng (nếu có).
'''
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

'''
Extract html (xóa các thẻ html):
Vì sao chủ động xóa các tag script/style/nav/footer/header/aside trước khi lấy text: 
đây là các phần không thuộc nội dung chính của trang — menu điều hướng, footer bản quyền, sidebar quảng cáo... 
Nếu không loại bỏ, text trích xuất sẽ lẫn rất nhiều "rác" lặp đi lặp lại (menu giống nhau ở mọi trang của cùng 1 website), 
làm loãng nội dung thật sự cần cho RAG.
'''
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

'''
Extract epub:
Logic: EPUB về bản chất là 1 tập hợp file HTML/XHTML đóng gói lại (mỗi "chapter" là 1 file riêng) — 
nên cách xử lý bên trong mỗi item khá giống extract_html (dùng BeautifulSoup strip tag).
- if len(text) > 50: đây là 1 heuristic filter: các "chapter" quá ngắn (dưới 50 ký tự) thường không phải nội dung thật, 
mà là các trang phụ trợ như bìa sách (cover), mục lục điều hướng (nav), trang bản quyền...
'''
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

'''
EXTRACTOR_MAP — dùng dict thay vì chuỗi if/elif: đây là kỹ thuật gọi là dispatch table (bảng điều phối). 
Trong Python, hàm là "công dân hạng nhất" (first-class object) — có thể gán hàm làm giá trị trong dict, 
sau đó gọi qua biến tham chiếu (extractor(path))
cách dùng dict ngắn gọn hơn, tra cứu O(1) (không cần so sánh tuần tự từng điều kiện), và dễ mở rộng 
— thêm định dạng mới chỉ cần thêm 1 dòng vào dict, không cần sửa logic điều kiện.
'''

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
    ext = ext.lower() # chuẩn hóa chữ hoa/thường trước khi tra dict
    extractor = EXTRACTOR_MAP.get(ext)
    if not extractor:
        supported = ", ".join(sorted(EXTRACTOR_MAP.keys()))
        raise ValueError(
            f"Định dạng '{ext}' chưa được hỗ trợ. "
            f"Các định dạng hỗ trợ: {supported}"
        )
    return extractor(path)