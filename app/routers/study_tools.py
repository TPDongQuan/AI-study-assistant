"""
Router: /study
- POST /study/summary     -> tóm tắt tài liệu
- POST /study/flashcards  -> sinh flashcard Q&A
- POST /study/quiz        -> sinh quiz trắc nghiệm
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

router = APIRouter(prefix="/study", tags=["study-tools"])


def _ensure_doc_exists(doc_id: str):
    if vector_store.get_info(doc_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu, hãy upload trước.")


@router.post("/summary", response_model=SummaryResponse)
def summarize(payload: SummaryRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        result = extras.summarize_document(payload.doc_id, payload.by_page_group)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    return SummaryResponse(
        doc_id=payload.doc_id,
        summary=result["summary"],
        section_summaries=result["section_summaries"],
    )


@router.post("/flashcards", response_model=FlashcardResponse)
def flashcards(payload: FlashcardRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        cards = extras.generate_flashcards(payload.doc_id, payload.num_cards)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"LLM trả về dữ liệu không hợp lệ: {e}") from e

    return FlashcardResponse(doc_id=payload.doc_id, flashcards=cards)


@router.post("/quiz", response_model=QuizResponse)
def quiz(payload: QuizRequest):
    _ensure_doc_exists(payload.doc_id)
    try:
        questions = extras.generate_quiz(payload.doc_id, payload.num_questions, payload.num_choices)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=502, detail=f"LLM trả về dữ liệu không hợp lệ: {e}") from e

    return QuizResponse(doc_id=payload.doc_id, questions=questions)
