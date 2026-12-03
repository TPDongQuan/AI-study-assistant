"""
Router: /documents
- POST   /documents/upload  -> chạy toàn bộ pipeline ingest (extract -> chunk -> embed -> lưu FAISS)
- GET    /documents         -> liệt kê tài liệu đã upload
- DELETE /documents/{doc_id}-> xoá tài liệu

Phân tích documents.py: Router xử lý upload / liệt kê / xoá tài liệu:
- tầng router
- nhưng khác biệt quan trọng: endpoint upload_document ở đây chứa cả một pipeline xử lý nhiều bước 
(extract → chunk → embed → lưu) ngay trong hàm, chứ không tách hết ra service như chat.py
- 

"""
import os
import tempfile
 
from fastapi import APIRouter, HTTPException, UploadFile, File 
from app.config import settings # settings: Đọc cấu hình CHUNK_SIZE, CHUNK_OVERLAP
from app.models.schemas import DocumentListResponse, UploadResponse
from app.services import vector_store # Gọi create_index, list_documents, delete_document
from app.services.chunking import chunk_pages # Cắt nội dung tài liệu thành từng đoạn nhỏ (chunk). RAG cần chunk nhỏ để embedding chính xác hơn và retrieve đúng phần liên quan, thay vì nhét cả tài liệu dài vào 1 vector
from app.services.document_loader import load_document # Trích xuất text thô từ file (PDF, DOCX...)
from app.services.embedding import embed_texts # Convert text → vector số (embedding) bắt buộc để có thể tìm kiếm ngữ nghĩa (semantic search) trong FAISS
from app.utils.file_utils import ( 
    generate_doc_id,
    get_extension,
    get_allowed_extensions_str,
    is_allowed_file,
) # Các hàm tiện ích: validate định dạng, sinh ID, lấy extension. Tách logic "vặt" (không phải nghiệp vụ RAG) ra khỏi router, giữ hàm chính gọn
 
router = APIRouter(prefix="/documents", tags=["documents"]) # Khai báo router. bên dưới tự động có tiền tố /documents.
 
# Hàm upload_document()
# Chức năng: Nhận 1 file upload, chạy toàn bộ pipeline 4 bước (extract → chunk → embed → lưu FAISS), trả về thông tin tổng quan (ID, số trang, số chunk)
# Output: UploadResponse gồm doc_id, filename, num_pages, num_chunks.
@router.post("/upload", response_model=UploadResponse) # 
async def upload_document(file: UploadFile = File(...)):

    # Bước 0: Kiểm tra định dạng file trước tiên. kiểm tra đuôi file (.pdf, .docx...) được phép hay không
    # Guard clause — kiểm tra điều kiện rẻ tiền nhất (so sánh string) trước khi làm bất cứ điều gì tốn kém (đọc file, ghi đĩa, gọi embedding)
    if not is_allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Định dạng file không được hỗ trợ. "
                f"Các định dạng hỗ trợ: {get_allowed_extensions_str()}"
            ),
        )

    # Bước 1: Chuẩn bị định danh và ghi file tạm
    ext = get_extension(file.filename)
    doc_id = generate_doc_id()
 
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, f"upload{ext}")
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)
 
        try:
            # Bước 1a: extract text
            # Logic: đọc file, trả về pages — danh sách nội dung text theo từng trang (hoặc từng phần, tuỳ định dạng).
            # Guard clause tiếp theo: nếu pages rỗng (list trống), nghĩa là không trích xuất được chữ nào — dừng lại và báo lỗi rõ ràng, kèm giải thích các nguyên nhân thường gặp
            pages = load_document(tmp_path, ext)
            if not pages:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Không đọc được nội dung text nào từ file. "
                        "Nguyên nhân có thể: file rỗng, PDF chỉ gồm ảnh scan (không có text layer), "
                        "hoặc Excel/PowerPoint không có nội dung văn bản."
                    ),
                )
 
            # Bước 1b: chunking
            # Logic: cắt nội dung pages thành các đoạn nhỏ hơn (chunk), có overlap (phần chồng lấp) giữa các chunk liên tiếp.
            # Vì sao cần chunking (và vì sao cần overlap): LLM và embedding model có giới hạn độ dài input, và retrieve theo chunk nhỏ giúp tìm đúng đoạn liên quan hơn là cả 1 tài liệu dài. overlap giúp tránh trường hợp 1 ý quan trọng bị cắt đứt ngay ranh giới giữa 2 chunk, làm mất ngữ cảnh.
            chunks = chunk_pages(
                pages,
                chunk_size=settings.CHUNK_SIZE,
                overlap=settings.CHUNK_OVERLAP,
            )
            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail="Không tạo được chunk nào từ tài liệu."
                )
 
            # Bước 2a: embedding
            # Logic: lấy phần text thuần từ mỗi object chunk (list comprehension), rồi gọi embed_texts() để convert toàn bộ list text thành list vector số.
            texts = [c.text for c in chunks]
            vectors = embed_texts(texts)
 
            # Bước 2b: lưu FAISS + metadata
            # Logic: đây là bước "chốt hạ" — ghi toàn bộ thông tin (ID, tên file, các chunk, vector tương ứng, số trang) vào vector store để sau này chat.py có thể tìm kiếm và trả lời câu hỏi dựa trên tài liệu này.
            vector_store.create_index(
                doc_id=doc_id,
                filename=file.filename,
                chunks=chunks,
                vectors=vectors,
                num_pages=len(pages),
            )
 
        except HTTPException:
            raise
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Lỗi khi xử lý tài liệu ({ext}): {e}"
            ) from e
 
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        num_pages=len(pages),
        num_chunks=len(chunks),
    )
 
# Hàm list_documents(): 
# Chức năng: Trả về danh sách toàn bộ tài liệu đã upload.
# Input: không có tham số nào — endpoint không cần dữ liệu đầu vào. Output: DocumentListResponse bọc quanh field documents.
# Logic: đơn giản — gọi thẳng vector_store.list_documents() rồi đóng gói kết quả vào schema chuẩn
@router.get("", response_model=DocumentListResponse)
def list_documents():
    docs = vector_store.list_documents()
    return DocumentListResponse(documents=docs)
 
# Hàm delete_document(): Chức năng: Xoá 1 tài liệu theo doc_id.
# Input: doc_id: str — đây là path parameter. Cú pháp {doc_id} trong @router.delete("/{doc_id}") báo cho FastAPI biết cần lấy phần này từ URL (ví dụ DELETE /documents/abc123 → doc_id = "abc123")
# Output: 1 dict message xác nhận (không có schema Pydantic nào bọc quanh).
# Logic: vector_store.delete_document(doc_id) trả về boolean (True/False) thay vì tự raise exception khi không tìm thấy.
@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    ok = vector_store.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return {"message": f"Đã xoá tài liệu {doc_id}."}