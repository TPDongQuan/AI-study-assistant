"""
Bước 3 + Bước 4 — Pipeline RAG hoàn chỉnh, hỗ trợ hội thoại nhiều lượt (multi-turn):
  1. Nếu có lịch sử hội thoại: viết lại câu hỏi hiện tại thành 1 câu hỏi độc lập
     dựa trên lịch sử -> gọi là "condense question". Việc này giúp bước retrieval
     bên dưới tìm đúng chunk liên quan dù câu hỏi gốc rất ngắn/phụ thuộc ngữ cảnh.
  2. Encode câu hỏi độc lập -> vector, tìm top-k chunk liên quan nhất trong FAISS.
  3. Ghép: system prompt + vài lượt hội thoại gần nhất + (context tài liệu + câu hỏi gốc) -> gửi LLM (OpenRouter) sinh câu trả lời, kèm trích nguồn.

Mục đích: File này xử lý hỏi đáp nhiều lượt trên một tài liệu theo kiểu RAG:
Câu hỏi + lịch sử
   → (1) viết lại thành câu hỏi độc lập
   → (2) tìm top-k chunk trong FAISS
   → (3) ghép prompt (system + lịch sử + context + câu hỏi)
   → (4) LLM trả lời kèm trích nguồn
  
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


def _build_context(chunks: List[dict]) -> str: # In: list chunk (chunk_id, page, text). Out: 1 chuỗi context
    # Việc làm: biến list chunk lấy từ FAISS thành một chuỗi văn bản để nhét vào prompt.
    # Input: list dict, mỗi dict có chunk_id, page, text.
    #Output: một chuỗi str.
    """
    Kết quả có dạng:

    [Đoạn #12 - Trang 3]
    Nội dung chunk 12...

    [Đoạn #15 - Trang 4]
    Nội dung chunk 15...

    LLM chỉ đọc được text, không đọc được list dict.
    Nhãn [Đoạn #id - Trang X] để LLM biết đoạn nào thuộc trang nào. SYSTEM_PROMPT yêu cầu trích nguồn dạng (Trang X, đoạn #Y), nên nhãn này chính là “nguyên liệu” để LLM trích.
    "\n\n" (dòng trống) giúp LLM phân biệt ranh giới giữa các chunk.
    """

    parts = []
    for c in chunks:
        parts.append(f"[Đoạn #{c['chunk_id']} - Trang {c['page']}]\n{c['text']}")
    return "\n\n".join(parts)


def _history_to_text(history: List[dict]) -> str: # 
    """
    - Việc làm: biến lịch sử chat thành một đoạn text dạng kịch bản hội thoại.
    - Input: list {"role": "user"|"assistant", "content": ...}.
    - Output: chuỗi nhiều dòng.
    - Kết quả:
    Người dùng: RBF output layer là gì?
    Trợ lý: RBF output layer là lớp đầu ra dùng hàm cơ sở bán kính...

    - Prompt của bước condense là một tin nhắn duy nhất (xem hàm dưới), nên lịch sử phải được gộp thành text thay vì truyền dạng list message.
    [-6:] chỉ lấy phần gần nhất. Lịch sử dài sẽ tốn token và làm LLM bị phân tâm, trong khi câu hỏi nối tiếp thường chỉ liên quan 1 đến 2 lượt trước.
    Đổi user/assistant sang tiếng Việt cho khớp với ngôn ngữ của prompt.
    """

    lines = []
    for m in history[-MAX_HISTORY_TURNS_FOR_CONDENSE:]:
        speaker = "Người dùng" if m["role"] == "user" else "Trợ lý"
        lines.append(f"{speaker}: {m['content']}")
    return "\n".join(lines)


def condense_question(question: str, history: List[dict]) -> str:
    """
    - Việc làm: viết lại câu hỏi nối tiếp thành câu hỏi độc lập, hiểu được mà không cần đọc lịch sử.
    - Input: câu hỏi hiện tại (str), history (list).
    - Output: một câu hỏi (str).
    - Vấn đề nó giải quyết: vector search chỉ nhìn vào nội dung câu hỏi. 
    Câu “Nó có nhược điểm gì?” không có từ khóa nào, nên embedding của nó không gần chunk nào đúng cả. 
    Sau khi viết lại thành “RBF output layer có nhược điểm gì?” thì retrieval mới tìm được chunk cần thiết.
    """
    if not history:
        return question # Lượt hỏi đầu tiên chưa có ngữ cảnh để phụ thuộc, nên trả về luôn. 
        #Cách này tiết kiệm một lần gọi LLM (chi phí và độ trễ).

    history_text = _history_to_text(history)

    """
    - System prompt dặn 3 điều: thay đại từ mơ hồ (“nó”, “cái đó”) bằng nội dung cụ thể, 
    giữ nguyên nếu câu đã độc lập, và chỉ trả về câu hỏi (không giải thích).
    - Kết thúc user prompt bằng Câu hỏi độc lập: để LLM viết tiếp đúng vào chỗ đó.
    """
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
        """
        - temperature=0.0: viết lại có đáp án gần như duy nhất, không cần sáng tạo, nên kết quả cần ổn định.
        - max_tokens=150: một câu hỏi không cần dài hơn.
        - .strip().strip('"'): bỏ khoảng trắng và dấu ngoặc kép mà LLM hay tự thêm quanh câu.
        - or question: nếu LLM trả chuỗi rỗng thì dùng câu gốc.
        """
        condensed = llm_client.chat_completion(messages, temperature=0.0, max_tokens=150)
        return condensed.strip().strip('"') or question
    except llm_client.LLMError:
        # Nếu bước condense lỗi, vẫn tiếp tục với câu hỏi gốc thay vì chặn cả pipeline
        return question

"""
Làm gì: hàm chính, chạy cả pipeline RAG.
Input: doc_id, câu hỏi, top_k, history.
Output: dict gồm answer, sources, condensed_question.
"""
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
    standalone_question = condense_question(question, history) #Tìm chunk bằng câu đã viết lại, để từ khóa đầy đủ thì tìm mới đúng.

    # Bước 3: retrieval
    query_vector = embed_query(standalone_question)
    retrieved = vector_store.search(doc_id, query_vector, top_k)

    if not retrieved: # Không có chunk thì trả lời luôn, không gọi LLM. Cách này tiết kiệm chi phí và tránh để LLM bịa.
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

    user_prompt = ( # Sinh câu trả lời bằng câu gốc vì LLM đã thấy lịch sử nên hiểu được “nó” là gì. Context chỉ nằm trong tin nhắn hiện tại, không lưu vào lịch sử, nên prompt không phình to qua các lượt.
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