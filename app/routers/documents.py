"""
Router: /documents
- POST   /documents/upload  -> chạy toàn bộ pipeline ingest (extract -> chunk -> embed -> lưu FAISS)
- GET    /documents         -> liệt kê tài liệu đã upload
- DELETE /documents/{doc_id}-> xoá tài liệu
"""
import os
import tempfile
 
from fastapi import APIRouter, HTTPException, UploadFile, File
 
from app.config import settings
from app.models.schemas import DocumentListResponse, UploadResponse
from app.services import vector_store
from app.services.chunking import chunk_pages
from app.services.document_loader import load_document
from app.services.embedding import embed_texts
from app.utils.file_utils import (
    generate_doc_id,
    get_extension,
    get_allowed_extensions_str,
    is_allowed_file,
)
 
router = APIRouter(prefix="/documents", tags=["documents"])
 
 
@router.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    if not is_allowed_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Định dạng file không được hỗ trợ. "
                f"Các định dạng hỗ trợ: {get_allowed_extensions_str()}"
            ),
        )
 
    ext = get_extension(file.filename)
    doc_id = generate_doc_id()
 
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = os.path.join(tmp_dir, f"upload{ext}")
        content = await file.read()
        with open(tmp_path, "wb") as f:
            f.write(content)
 
        try:
            # Bước 1a: extract text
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
            texts = [c.text for c in chunks]
            vectors = embed_texts(texts)
 
            # Bước 2b: lưu FAISS + metadata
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
 
 
@router.get("", response_model=DocumentListResponse)
def list_documents():
    docs = vector_store.list_documents()
    return DocumentListResponse(documents=docs)
 
 
@router.delete("/{doc_id}")
def delete_document(doc_id: str):
    ok = vector_store.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu.")
    return {"message": f"Đã xoá tài liệu {doc_id}."}