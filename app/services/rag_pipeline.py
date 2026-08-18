"""
Bước 3 + Bước 4 — Pipeline RAG hoàn chỉnh, hỗ trợ hội thoại nhiều lượt (multi-turn):
  1. Nếu có lịch sử hội thoại: viết lại câu hỏi hiện tại thành 1 câu hỏi độc lập
     dựa trên lịch sử -> gọi là "condense question". Việc này giúp bước retrieval
     bên dưới tìm đúng chunk liên quan dù câu hỏi gốc rất ngắn/phụ thuộc ngữ cảnh.
  2. Encode câu hỏi độc lập -> vector, tìm top-k chunk liên quan nhất trong FAISS.
  3. Ghép: system prompt + vài lượt hội thoại gần nhất + (context tài liệu + câu hỏi gốc) -> gửi LLM (OpenRouter) sinh câu trả lời, kèm trích nguồn.
"""
from typing import List, Optional

from app.config import settings
from app.services import llm_client, vector_store
from app.services.embedding import embed_query

SYSTEM_PROMPT = (
    "Bạn là trợ lý học tập AI, đang trò chuyện nhiều lượt với người dùng về MỘT "
    "tài liệu cụ thể. Bạn PHẢI trả lời CHỈ dựa trên phần NGỮ CẢNH TÀI LIỆU được "
    "cung cấp ở mỗi lượt hỏi (được trích từ tài liệu của người dùng), kết hợp với "
    "lịch sử hội thoại để hiểu câu hỏi nối tiếp (câu hỏi có thể tham chiếu tới nội "
    "dung đã hỏi/trả lời trước đó).\n"
    "Quy tắc bắt buộc:\n"
    "- Nếu ngữ cảnh tài liệu không chứa thông tin liên quan để trả lời, hãy nói rõ "
    "\"Tài liệu không đề cập đến nội dung này\" — TUYỆT ĐỐI không bịa thông tin.\n"
    "- Khi trả lời, hãy trích dẫn nguồn theo dạng (Trang X, đoạn #Y) ngay sau ý "
    "được lấy từ đoạn đó.\n"
    "- Được phép tham chiếu lại những gì đã trao đổi trước đó trong hội thoại để "
    "câu trả lời liền mạch, nhưng thông tin thực tế vẫn phải lấy từ NGỮ CẢNH TÀI LIỆU.\n"
    "- Trả lời ngắn gọn, rõ ràng, đúng trọng tâm câu hỏi.\n"
    "- Trả lời bằng cùng ngôn ngữ với câu hỏi của người dùng."
)

MAX_HISTORY_TURNS_FOR_GENERATION = 6  # số lượt (user+assistant) gần nhất đưa vào prompt sinh câu trả lời
MAX_HISTORY_TURNS_FOR_CONDENSE = 6    # số lượt gần nhất dùng để viết lại câu hỏi độc lập


def _build_context(chunks: List[dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[Đoạn #{c['chunk_id']} - Trang {c['page']}]\n{c['text']}")
    return "\n\n".join(parts)


def _history_to_text(history: List[dict]) -> str:
    lines = []
    for m in history[-MAX_HISTORY_TURNS_FOR_CONDENSE:]:
        speaker = "Người dùng" if m["role"] == "user" else "Trợ lý"
        lines.append(f"{speaker}: {m['content']}")
    return "\n".join(lines)


def condense_question(question: str, history: List[dict]) -> str:
    """
    Nếu có lịch sử hội thoại, viết lại câu hỏi hiện tại thành 1 câu hỏi độc lập,
    đầy đủ ngữ cảnh, để bước retrieval tìm đúng chunk liên quan. Nếu không có
    lịch sử (lượt hỏi đầu tiên), trả về nguyên câu hỏi gốc.
    """
    if not history:
        return question

    history_text = _history_to_text(history)
    messages = [
        {
            "role": "system",
            "content": (
                "Nhiệm vụ của bạn: viết lại CÂU HỎI MỚI của người dùng thành một câu hỏi "
                "độc lập, đầy đủ ý nghĩa, KHÔNG phụ thuộc vào lịch sử hội thoại (thay thế "
                "các đại từ/tham chiếu mơ hồ như 'nó', 'cái đó', 'phần vừa nói' bằng nội "
                "dung cụ thể suy ra từ lịch sử). Nếu câu hỏi mới đã độc lập sẵn, giữ nguyên. "
                "CHỈ trả về câu hỏi đã viết lại, không thêm giải thích hay ký tự nào khác."
            ),
        },
        {
            "role": "user",
            "content": f"Lịch sử hội thoại:\n{history_text}\n\nCâu hỏi mới: {question}\n\nCâu hỏi độc lập:",
        },
    ]

    try:
        condensed = llm_client.chat_completion(messages, temperature=0.0, max_tokens=150)
        return condensed.strip().strip('"') or question
    except llm_client.LLMError:
        # Nếu bước condense lỗi, vẫn tiếp tục với câu hỏi gốc thay vì chặn cả pipeline
        return question


def answer_question(
    doc_id: str,
    question: str,
    top_k: Optional[int] = None,
    history: Optional[List[dict]] = None,
) -> dict:
    """
    Trả về dict: {"answer": str, "sources": List[dict], "condensed_question": Optional[str]}

    `history` là list[{"role": "user"|"assistant", "content": str}] của các lượt
    TRƯỚC câu hỏi hiện tại (không bao gồm câu hỏi hiện tại).
    """
    top_k = top_k or settings.TOP_K
    history = history or []

    # Bước "condense": biến câu hỏi nối tiếp thành câu hỏi độc lập để retrieval chuẩn hơn 
    standalone_question = condense_question(question, history)

    # Bước 3: retrieval
    query_vector = embed_query(standalone_question)
    retrieved = vector_store.search(doc_id, query_vector, top_k)

    if not retrieved:
        return {
            "answer": "Không tìm thấy nội dung liên quan trong tài liệu để trả lời câu hỏi này.",
            "sources": [],
            "condensed_question": standalone_question if history else None,
        }

    context = _build_context(retrieved)

    # Bước 4: build prompt gồm system + lịch sử gần nhất + (context + câu hỏi gốc) 
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history[-MAX_HISTORY_TURNS_FOR_GENERATION:]:
        messages.append({"role": m["role"], "content": m["content"]})

    user_prompt = (
        f"NGỮ CẢNH TÀI LIỆU:\n{context}\n\n"
        f"CÂU HỎI: {question}\n\n"
        "Hãy trả lời dựa trên NGỮ CẢNH TÀI LIỆU ở trên (kết hợp lịch sử hội thoại nếu "
        "câu hỏi có tham chiếu), nhớ trích nguồn (Trang X, đoạn #Y)."
    )
    messages.append({"role": "user", "content": user_prompt})

    answer = llm_client.chat_completion(messages, temperature=0.2, max_tokens=800)

    sources = [
        {
            "chunk_id": c["chunk_id"],
            "page": c["page"],
            "score": round(c["score"], 4),
            "text_preview": (c["text"][:180] + "...") if len(c["text"]) > 180 else c["text"],
        }
        for c in retrieved
    ]

    return {
        "answer": answer,
        "sources": sources,
        "condensed_question": standalone_question if history else None,
    }