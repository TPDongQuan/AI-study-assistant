"""
Router: /chat
- POST /chat/ask -> nhận câu hỏi + doc_id, chạy pipeline RAG, trả lời kèm trích nguồn
"""
from fastapi import APIRouter, HTTPException

from app.models.schemas import AskRequest, AskResponse
from app.services import vector_store
from app.services.llm_client import LLMError
from app.services.rag_pipeline import answer_question

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if vector_store.get_info(payload.doc_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu, hãy upload trước.")

    history = [m.model_dump() for m in payload.history]

    try:
        result = answer_question(payload.doc_id, payload.question, payload.top_k, history)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    return AskResponse(**result)