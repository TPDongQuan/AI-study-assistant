"""
Router: /study
- POST /study/summary     -> tóm tắt tài liệu
- POST /study/flashcards  -> sinh flashcard Q&A
- POST /study/quiz        -> sinh quiz trắc nghiệm
- API Router: 6 Pydantic model — 3 cặp input/output cho 3 tính năng
(summary trả về text, quiz trả về list câu hỏi trắc nghiệm) nên cần schema riêng
"""
from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    FlashcardRequest,
    FlashcardResponse,
    QuizRequest,
    QuizResponse,
    SummaryRequest,
    SummaryResponse,
)
from app.services import extras, vector_store
from app.services.llm_client import LLMError

# Khai báo router: mọi route bên dưới tự động có tiền tố, tránh lặp path;
router = APIRouter(prefix="/study", tags=["study-tools"])

# Hàm dùng chung _ensure_doc_exists() — guard clause tái sử dụng
# Dấu _ ở đầu tên hàm: Convention của Python là hàm "private" theo quy ước, chỉ dùng nội bộ trong file này, không export ra ngoài
# Input: doc_id: str. Output: không trả gì nếu hợp lệ (None); ném HTTPException 404 nếu không hợp lệ
def _ensure_doc_exists(doc_id: str):
    if vector_store.get_info(doc_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu, hãy upload trước.")

'''
Khuôn xử lý chung của cả 3 endpoint (summarize, flashcards, quiz):
Bước 1 — Guard clause: gọi _ensure_doc_exists(payload.doc_id) để fail fast, tránh tốn chi phí gọi LLM cho request chắc chắn thất bại
Bước 2 — Gọi service tương ứng trong try/except: mỗi endpoint gọi đúng 1 hàm bên extras.py (summarize_document, generate_flashcards, generate_quiz)

'''
@router.post("/summary", response_model=SummaryResponse)
def summarize(payload: SummaryRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        result = extras.summarize_document(payload.doc_id, payload.by_page_group) # doc_id, by_page_group (bool)
    except LLMError as e: # Gọi LLM thất bại: timeout, hết quota, model lỗi
        raise HTTPException(status_code=502, detail=str(e)) from e

    return SummaryResponse( # summary (str), section_summaries
        doc_id=payload.doc_id,
        summary=result["summary"],
        section_summaries=result["section_summaries"],
    )


@router.post("/flashcards", response_model=FlashcardResponse)
def flashcards(payload: FlashcardRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        cards = extras.generate_flashcards(payload.doc_id, payload.num_cards) # Input: doc_id, num_cards (int)	
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e: # LLM trả về text không đúng định dạng JSON kỳ vọng
        raise HTTPException(status_code=502, detail=f"LLM trả về dữ liệu không hợp lệ: {e}") from e

    return FlashcardResponse(doc_id=payload.doc_id, flashcards=cards) #Output: flashcards (list Q&A)


@router.post("/quiz", response_model=QuizResponse) 
def quiz(payload: QuizRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        questions = extras.generate_quiz(payload.doc_id, payload.num_questions, payload.num_choices) # Input: doc_id, num_questions, num_choices (int)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"LLM trả về dữ liệu không hợp lệ: {e}") from e

    return QuizResponse(doc_id=payload.doc_id, questions=questions) # Output: questions (list câu hỏi trắc nghiệm)
