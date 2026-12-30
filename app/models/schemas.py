"""
Định nghĩa các Pydantic model (request/response schema) dùng cho API.
"""
from typing import Any, List, Optional
from pydantic import BaseModel, Field, model_validator


# Documents
class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    uploaded_at: str


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    message: str = "Tài liệu đã được xử lý và lưu vào vector store."


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


# Chat / ask 
class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' hoặc 'assistant'")
    content: str


class AskRequest(BaseModel):
    doc_id: str = Field(..., description="ID tài liệu đã upload")
    question: str = Field(..., min_length=1, description="Câu hỏi của người dùng")
    top_k: Optional[int] = Field(None, description="Số chunk liên quan lấy ra, mặc định lấy theo config")
    history: List[ChatMessage] = Field(
        default_factory=list,
        description="Lịch sử hội thoại trước đó (không bao gồm câu hỏi hiện tại), dùng để hiểu câu hỏi nối tiếp",
    )


class SourceChunk(BaseModel):
    chunk_id: int
    page: Optional[int] = None
    score: float
    text_preview: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    condensed_question: Optional[str] = Field(
        None, description="Câu hỏi đã được viết lại độc lập từ lịch sử hội thoại (nếu có)"
    )


# Study tools
class SummaryRequest(BaseModel):
    doc_id: str
    by_page_group: Optional[int] = Field(
        None, description="Nếu có, tóm tắt theo từng nhóm N trang (VD: mỗi 10 trang 1 bản tóm tắt)"
    )


class SummaryResponse(BaseModel):
    doc_id: str
    summary: str
    section_summaries: Optional[List[str]] = None


class FlashcardItem(BaseModel):
    question: str
    answer: str


class FlashcardRequest(BaseModel):
    doc_id: str
    num_cards: int = Field(10, ge=1, le=50)


class FlashcardResponse(BaseModel):
    doc_id: str
    flashcards: List[FlashcardItem]


class QuizChoice(BaseModel):
    label: str  # A, B, C, D
    text: str


class QuizQuestion(BaseModel):
    question: str
    choices: List[QuizChoice]
    correct_label: str
    explanation: Optional[str] = None


class QuizCandidate(QuizQuestion):
    """A quiz question as the LLM wrote it. Stricter than the API model: it needs at least two
    choices, and the correct label must be the label of one of them."""

    choices: List[QuizChoice] = Field(min_length=2)

    @model_validator(mode="after")
    def _correct_label_is_one_of_the_choices(self):
        if self.correct_label not in {choice.label for choice in self.choices}:
            raise ValueError("correct_label must be the label of one of the choices")
        return self


class QuizRequest(BaseModel):
    doc_id: str
    num_questions: int = Field(5, ge=1, le=30)
    num_choices: int = Field(4, ge=2, le=6)


class QuizResponse(BaseModel):
    doc_id: str
    questions: List[QuizQuestion]

# Agent
class AgentRequest(BaseModel):
    doc_id: str = Field(..., description="ID tài liệu đã upload")
    question: str = Field(..., min_length=1, max_length=2000, description="Câu hỏi hoặc yêu cầu của người dùng")


class AgentStep(BaseModel):
    tool: str = Field(..., description="Tên tool mà model đã gọi")
    arguments: dict = Field(..., description="Tham số model đã gửi cho tool")
    ok: bool = Field(..., description="False nếu tool báo lỗi (khi đó xem `error`)")
    output: Any = Field(None, description="Dữ liệu tool trả về (đoạn văn, flashcard, câu quiz, bản tóm tắt)")
    error: Optional[str] = None


class AgentResponse(BaseModel):
    answer: str
    steps: List[AgentStep] = Field(..., description="Mọi lần gọi tool, theo thứ tự")
    model: str = Field(..., description="Model đã thực sự trả lời")