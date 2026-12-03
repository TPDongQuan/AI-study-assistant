"""
Bước 1 (phần b) — Chia nhỏ text thành các chunk ~500-800 ký tự, overlap ~100 ký tự.
chunking.py: Chia nhỏ tài liệu thành các đoạn để phục vụ RAG
- Đây là tầng xử lý dữ liệu (data processing layer), 
nằm ở bước rất sớm trong pipeline: ngay sau khi tài liệu được đọc ra text thô (document_loader.py trả về PageText)
- trước khi tính embedding, lưu vào vector_store
- "băm nhỏ tài liệu" để chuẩn bị cho việc tìm kiếm (retrieve) 
sau này khi người dùng đặt câu hỏi ở chat.py hoặc yêu cầu tóm tắt/quiz ở study.py.
Mục đích: chia tài liệu thành các đoạn nhỏ (chunk), mỗi chunk được tính 1 embedding riêng. 
Khi người dùng hỏi "Định nghĩa X là gì trong chương 2?", hệ thống chỉ cần tìm đúng vài chunk liên quan nhất (thay vì cả tài liệu) để đưa vào prompt cho LLM trả lời
"""
import re # Dùng regex để tìm dấu câu kết thúc câu (., !, ?, xuống dòng)
from dataclasses import dataclass # Định nghĩa nhanh class Chunk chỉ để chứa dữ liệu, không cần logic phức tạp
from typing import List # 

# # Kiểu dữ liệu đầu vào — đại diện cho 1 trang tài liệu đã được extract text (ví dụ: trang 5 của file PDF sinh viên vừa upload)
from app.services.document_loader import PageText 


@dataclass 
class Chunk: 
    chunk_id: int # số thứ tự định danh
    page: int #số trang gốc
    text: str # nội dung text thật sự của đoạn đó (khoảng 500-800 ký tự)

# Hàm tìm điểm cắt "thông minh":
'''
Để Giải quyết bài toán: nếu cắt chunk đúng chính xác tại vị trí ký tự thứ 700 (theo chunk_size), rất có thể sẽ cắt ngang giữa 1 từ hoặc giữa 1 câu
Input: text (toàn bộ nội dung 1 trang), ideal_end (vị trí ký tự muốn cắt tới, tính theo chunk_size)
Output: int — vị trí ký tự thực tế nên cắt (đã được "làm tròn" tới ranh giới câu/từ gần nhất).
- Nếu điểm cắt lý tưởng (ideal_end) đã vượt quá độ dài text → cắt tại cuối văn bản luôn (không còn gì để tìm).
- Mở 1 "cửa sổ" (window) lùi về trước tối đa 80 ký tự tính từ điểm cắt lý tưởng
- Ưu tiên 1: tìm dấu kết thúc câu (., !, ?, xuống dòng) gần điểm cắt lý tưởng nhất
- Ưu tiên 2: nếu trong cửa sổ không có dấu câu nào (ví dụ đoạn văn quá dài không chấm câu)
- Phương án cuối: nếu không tìm được cả 2, đành chấp nhận cắt đúng tại điểm lý tưởng
'''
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

# hàm chính, điều phối toàn bộ quá trình
'''
- hàm được document_loader.py hoặc pipeline upload gọi ngay sau khi 1 file (PDF/DOCX sinh viên upload lên) 
được đọc thành danh sách các trang text (List[PageText])
- Hàm này duyệt qua từng trang một, cắt trang đó thành nhiều chunk nhỏ nếu trang quá dài, 
và trả về toàn bộ danh sách chunk của cả tài liệu để bước tiếp theo (tính embedding, lưu vào vector_store) sử dụng.
Input: 
- pages: List[PageText]: tài liệu 20 trang sinh viên upload lên, mỗi phần tử là 1 trang đã được OCR/extract text kèm số trang gốc.
- chunk_size: int = 700: giới hạn ~700 ký tự mỗi chunk (tương đương khoảng 150-200 từ tiếng Việt). giữ trọn ngữ cảnh 1 ý 
(không tốn quá nhiều token vẫn embedding chính xác)
- overlap: int = 100: mỗi chunk "lấn" lại 100 ký tự cuối của chunk trước đó.
overlap đảm bảo phần cuối chunk trước lặp lại ở đầu chunk sau, giảm rủi ro mất ngữ cảnh ở ranh giới cắt.
Nếu cắt chunk nguy cơ 1 ý quan trọng nằm đúng ngay ranh giới giữa 2 chunk bị "xé đôi" — nửa đầu ở chunk A, nửa sau ở chunk B
retrieve không chunk nào chứa đủ thông tin trọn vẹn để trả lời câu hỏi
'''
def chunk_pages(
    pages: List[PageText],
    chunk_size: int = 700,
    overlap: int = 100,
) -> List[Chunk]:
    """
    Chia danh sách các trang thành các chunk có overlap.
    Mỗi chunk giữ nguyên số trang gốc để phục vụ trích dẫn nguồn.
    """
    if overlap >= chunk_size: # vòng lặp cắt chunk phía dưới sẽ không bao giờ tiến về phía trước. Gây vòng lặp vô hạn
        raise ValueError("overlap phải nhỏ hơn chunk_size")

    chunks: List[Chunk] = []
    chunk_id = 0

    # Duyệt từng trang: nếu trang đó ngắn hơn hoặc bằng chunk_size (ví dụ trang chỉ có 1 đoạn ngắn, 1 tiêu đề)
    # không cần cắt nhỏ thêm, giữ nguyên cả trang thành 1 chunk.
    for page in pages: # 
        text = page.text
        n = len(text)

        if n <= chunk_size:
            chunks.append(Chunk(chunk_id=chunk_id, page=page.page, text=text))
            chunk_id += 1
            continue

        start = 0

        # vòng lặp while sẽ cắt trang đó thành nhiều chunk liên tiếp:
        while start < n:
            ideal_end = start + chunk_size # Tính điểm cắt lý tưởng 
            end = _find_break_point(text, min(ideal_end, n)) # và tìm điểm cắt "thông minh" gần đó
            if end <= start: # Dòng phòng lỗi: điểm cắt tìm được lại nhỏ hơn hoặc bằng điểm bắt đầu
                end = min(ideal_end, n)

            # để loại khoảng trắng thừa ở đầu/cuối, chỉ thêm vào danh sách nếu đoạn đó không rỗng (tránh chunk rỗng vô nghĩa)
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(chunk_id=chunk_id, page=page.page, text=piece))
                chunk_id += 1

            # dừng vòng lặp cho trang này, chuyển sang trang tiếp theo.
            if end >= n:
                break

            # điểm bắt đầu của chunk kế tiếp = điểm kết thúc chunk vừa rồi lùi lại overlap ký tự (tạo phần chồng lấn).
            start = max(end - overlap, start + 1)  # đảm bảo luôn tiến về phía trước

    return chunks # Output cuối cùng: List[Chunk] — toàn bộ danh sách các đoạn nhỏ của cả tài liệu (không chỉ 1 trang), mỗi chunk đã gắn sẵn số trang gốc
