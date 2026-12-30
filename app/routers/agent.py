"""
Router: /agent
- POST /agent/ask -> the model decides which tools to use (search, flashcards, quiz, summary) and answers
"""
from fastapi import APIRouter, HTTPException

from app.models.schemas import AgentRequest, AgentResponse
from app.services import vector_store
from app.services.agent import run_agent
from app.services.llm_client import LLMError

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/ask", response_model=AgentResponse)
def ask(payload: AgentRequest):
    # Guard clause first: do not spend any LLM call on a document that does not exist.
    if vector_store.get_info(payload.doc_id) is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài liệu, hãy upload trước.")

    try:
        result = run_agent(payload.doc_id, payload.question)
    except FileNotFoundError as e:  # the document was deleted while the agent was working
        raise HTTPException(status_code=404, detail=str(e)) from e
    except LLMError as e:  # the provider failed, or the model never gave an answer (AgentError)
        raise HTTPException(status_code=502, detail=str(e)) from e

    return AgentResponse(**result)