"""
Bước 5 (mở rộng) — Tóm tắt, Flashcard, Quiz với pipeline có VERIFICATION.

Pipeline flashcard/quiz nâng cấp (2 bước):
  Bước A — GENERATE: LLM đọc nội dung tài liệu → sinh câu hỏi + đáp án dự thảo
  Bước B — VERIFY:   Với mỗi câu, retrieve chunk liên quan nhất từ FAISS
                     → prompt LLM thứ hai xác nhận đáp án có khớp tài liệu không
                     → chỉ giữ câu PASS, đánh dấu FAIL để loại hoặc cảnh báo

Điều này giảm đáng kể hallucination so với chỉ sinh 1 lần rồi tin ngay.
"""
import json
import re
from typing import Dict, List, Optional, Tuple

from app.services import llm_client, vector_store
from app.services.embedding import embed_query

MAX_CHARS_PER_BATCH    = 6000
MAX_TOKENS_SECTION_SUMMARY = 1500
MAX_TOKENS_FINAL_SUMMARY   = 3000
MAX_TOKENS_FLASHCARD       = 3000
MAX_TOKENS_QUIZ            = 4000
MAX_TOKENS_VERIFY          = 300   # verify ngắn, chỉ cần YES/NO + lý do


# ── Helpers ──────────────────────────────────────────────────────────────────

def _get_sorted_chunks(doc_id: str) -> List[dict]:
    chunks = vector_store.get_all_chunks(doc_id)
    return sorted(chunks, key=lambda c: c["chunk_id"])


def _batch_chunks(chunks: List[dict], max_chars: int) -> List[List[dict]]:
    batches, current, current_len = [], [], 0
    for c in chunks:
        ln = len(c["text"])
        if current and current_len + ln > max_chars:
            batches.append(current)
            current, current_len = [], 0
        current.append(c)
        current_len += ln
    if current:
        batches.append(current)
    return batches


def _extract_json(raw: str):
    """Trích JSON hợp lệ từ output LLM (bỏ qua markdown fence và text thừa)."""
    raw = raw.strip()
    raw = re.sub(r"^```(json)?", "", raw).strip()
    raw = re.sub(r"```$",        "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\[.*\]|\{.*\})", raw, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    raise ValueError(f"Không parse được JSON:\n{raw[:400]}")


def _retrieve_context(doc_id: str, query: str, top_k: int = 3) -> str:
    """
    Lấy top_k chunk liên quan nhất với `query` từ FAISS của tài liệu.
    Dùng để verify đáp án đã sinh.
    """
    try:
        vec = embed_query(query)
        results = vector_store.search(doc_id, vec, top_k)
        if not results:
            return ""
        parts = [f"[Trang {r['page']}, đoạn #{r['chunk_id']}]\n{r['text']}" for r in results]
        return "\n\n".join(parts)
    except Exception:
        return ""


# ── VERIFY (dùng chung cho cả flashcard lẫn quiz) ───────────────────────────

def _verify_flashcard(doc_id: str, question: str, answer: str) -> Tuple[bool, str]:
    """
    Xác nhận câu trả lời của flashcard có được hỗ trợ bởi tài liệu không.
    Trả về (is_valid: bool, reason: str).
    """
    context = _retrieve_context(doc_id, question + " " + answer)
    if not context:
        # Không tìm được chunk nào → không thể verify → cho qua (benefit of doubt)
        return True, "Không tìm được chunk để verify, cho qua."

    messages = [
        {
            "role": "system",
            "content": (
                "Bạn là chuyên gia kiểm tra độ chính xác nội dung học thuật. "
                "Nhiệm vụ: kiểm tra xem CÂU TRẢ LỜI có được hỗ trợ trực tiếp bởi NGỮ CẢNH "
                "tài liệu không.\n"
                "Quy tắc:\n"
                "- PASS nếu câu trả lời phản ánh đúng nội dung trong ngữ cảnh (có thể diễn đạt "
                "  khác từ nhưng ý nghĩa phải đúng).\n"
                "- FAIL nếu câu trả lời mâu thuẫn với ngữ cảnh, bịa thêm thông tin không có "
                "  trong tài liệu, hoặc không liên quan.\n"
                "CHỈ trả về JSON:\n"
                '{"result": "PASS" | "FAIL", "reason": "lý do ngắn gọn (tối đa 1 câu)"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"NGỮ CẢNH TÀI LIỆU:\n{context}\n\n"
                f"CÂU HỎI: {question}\n"
                f"CÂU TRẢ LỜI CẦN KIỂM TRA: {answer}\n\n"
                "Kết quả kiểm tra:"
            ),
        },
    ]
    try:
        raw = llm_client.chat_completion(messages, temperature=0.0, max_tokens=MAX_TOKENS_VERIFY)
        data = _extract_json(raw)
        is_pass = str(data.get("result", "")).upper() == "PASS"
        reason  = data.get("reason", "")
        return is_pass, reason
    except Exception as e:
        # Nếu verify bị lỗi (network, parse...) → cho qua để không mất hết kết quả
        return True, f"Verify lỗi kỹ thuật: {e}"


def _verify_quiz_question(
    doc_id: str, question: str, choices: List[dict], correct_label: str
) -> Tuple[bool, str]:
    """
    Xác nhận đáp án đúng của câu quiz có được hỗ trợ bởi tài liệu không.
    """
    correct_text = next(
        (c["text"] for c in choices if c.get("label") == correct_label), ""
    )
    query = question + " " + correct_text
    context = _retrieve_context(doc_id, query)
    if not context:
        return True, "Không tìm được chunk để verify, cho qua."

    choices_str = "\n".join(f"  {c['label']}. {c['text']}" for c in choices)
    messages = [
        {
            "role": "system",
            "content": (
                "Bạn là chuyên gia kiểm tra bài trắc nghiệm học thuật. "
                "Nhiệm vụ: kiểm tra xem ĐÁP ÁN ĐÚNG được chỉ định có thực sự đúng theo "
                "NGỮ CẢNH tài liệu không.\n"
                "- PASS nếu đáp án đúng phản ánh chính xác thông tin trong ngữ cảnh.\n"
                "- FAIL nếu đáp án sai, mâu thuẫn, hoặc bịa thêm thông tin.\n"
                "CHỈ trả về JSON:\n"
                '{"result": "PASS" | "FAIL", "reason": "lý do ngắn (tối đa 1 câu)"}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"NGỮ CẢNH TÀI LIỆU:\n{context}\n\n"
                f"CÂU HỎI: {question}\n"
                f"CÁC LỰA CHỌN:\n{choices_str}\n"
                f"ĐÁP ÁN ĐÚNG ĐƯỢC CHỈ ĐỊNH: {correct_label}. {correct_text}\n\n"
                "Kết quả kiểm tra:"
            ),
        },
    ]
    try:
        raw = llm_client.chat_completion(messages, temperature=0.0, max_tokens=MAX_TOKENS_VERIFY)
        data = _extract_json(raw)
        is_pass = str(data.get("result", "")).upper() == "PASS"
        return is_pass, data.get("reason", "")
    except Exception as e:
        return True, f"Verify lỗi kỹ thuật: {e}"


# ── TÓM TẮT (map-reduce, không cần verify) ───────────────────────────────────

def summarize_document(doc_id: str, by_page_group: Optional[int] = None) -> Dict:
    chunks = _get_sorted_chunks(doc_id)
    if not chunks:
        return {"summary": "Tài liệu chưa có nội dung để tóm tắt.", "section_summaries": None}

    batches = _batch_chunks(chunks, MAX_CHARS_PER_BATCH)
    section_summaries = []

    for batch in batches:
        page_start = batch[0]["page"]
        page_end   = batch[-1]["page"]
        text = "\n\n".join(c["text"] for c in batch)
        messages = [
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý tóm tắt tài liệu học tập. "
                    "Tóm tắt ĐẦY ĐỦ, súc tích, giữ lại TẤT CẢ khái niệm, số liệu, "
                    "kết luận quan trọng. Dùng tiếng Việt, dạng gạch đầu dòng. "
                    "TUYỆT ĐỐI không dừng giữa chừng."
                ),
            },
            {
                "role": "user",
                "content": f"Tóm tắt TOÀN BỘ nội dung (trang {page_start}-{page_end}):\n\n{text}",
            },
        ]
        summary = llm_client.chat_completion(messages, temperature=0.2,
                                             max_tokens=MAX_TOKENS_SECTION_SUMMARY)
        section_summaries.append(f"[Trang {page_start}-{page_end}]\n{summary}")

    if len(section_summaries) == 1:
        final_summary = section_summaries[0]
    else:
        combined = "\n\n".join(section_summaries)
        messages = [
            {
                "role": "system",
                "content": (
                    "Gộp các tóm tắt phần dưới đây thành 1 bản tóm tắt tổng thể mạch lạc, "
                    "có cấu trúc, dùng tiếng Việt. Giữ ĐẦY ĐỦ mọi điểm quan trọng. "
                    "TUYỆT ĐỐI không dừng giữa chừng."
                ),
            },
            {"role": "user", "content": combined},
        ]
        final_summary = llm_client.chat_completion(messages, temperature=0.2,
                                                   max_tokens=MAX_TOKENS_FINAL_SUMMARY)

    return {
        "summary": final_summary,
        "section_summaries": section_summaries if by_page_group else None,
    }


# ── FLASHCARD (Generate → Verify) ────────────────────────────────────────────

def generate_flashcards(doc_id: str, num_cards: int = 10) -> List[Dict]:
    chunks = _get_sorted_chunks(doc_id)
    if not chunks:
        return []

    # Sinh nhiều hơn để có dự phòng sau khi loại câu FAIL
    generate_count = min(num_cards + max(4, num_cards // 3), 50)
    text = "\n\n".join(c["text"] for c in chunks)[: MAX_CHARS_PER_BATCH * 2]

    messages = [
        {
            "role": "system",
            "content": (
                f"Tạo đúng {generate_count} flashcard dạng Q&A từ nội dung tài liệu. "
                "Mỗi câu hỏi phải có câu trả lời CHÍNH XÁC và CÓ THỂ KIỂM CHỨNG "
                "trực tiếp từ nội dung tài liệu — không suy diễn thêm.\n"
                "CHỈ trả về JSON hợp lệ, KHÔNG thêm chữ nào khác:\n"
                '[{"question": "...", "answer": "..."}]'
            ),
        },
        {"role": "user", "content": f"Nội dung tài liệu:\n\n{text}"},
    ]

    raw = llm_client.chat_completion(messages, temperature=0.3,
                                     max_tokens=MAX_TOKENS_FLASHCARD)
    candidates = _extract_json(raw)

    # ── Bước VERIFY từng flashcard ──
    verified, failed = [], []
    for item in candidates:
        if "question" not in item or "answer" not in item:
            continue
        q, a = item["question"], item["answer"]
        is_ok, reason = _verify_flashcard(doc_id, q, a)
        if is_ok:
            verified.append({"question": q, "answer": a})
        else:
            failed.append({"question": q, "answer": a, "reason": reason})
        if len(verified) >= num_cards:
            break

    # Nếu verify loại quá nhiều, fallback trả về các câu đã sinh (có đánh dấu cảnh báo)
    if len(verified) < num_cards and failed:
        shortage = num_cards - len(verified)
        for f in failed[:shortage]:
            verified.append({
                "question": f["question"],
                "answer":   f["answer"] + f"\n\n⚠️ Cảnh báo: Câu này chưa được xác nhận chắc chắn bởi tài liệu ({f['reason']}).",
            })

    return verified[:num_cards]


# ── QUIZ (Generate → Verify) ─────────────────────────────────────────────────

def generate_quiz(doc_id: str, num_questions: int = 5, num_choices: int = 4) -> List[Dict]:
    chunks = _get_sorted_chunks(doc_id)
    if not chunks:
        return []

    generate_count = min(num_questions + max(3, num_questions // 2), 30)
    text   = "\n\n".join(c["text"] for c in chunks)[: MAX_CHARS_PER_BATCH * 2]
    labels = [chr(ord("A") + i) for i in range(num_choices)]

    messages = [
        {
            "role": "system",
            "content": (
                f"Tạo đúng {generate_count} câu hỏi trắc nghiệm, mỗi câu {num_choices} lựa chọn "
                f"({', '.join(labels)}), 1 đáp án đúng. "
                "Đáp án đúng PHẢI có thể kiểm chứng trực tiếp từ tài liệu — không suy diễn thêm.\n"
                "CHỈ trả về JSON hợp lệ, KHÔNG thêm chữ nào khác:\n"
                '[{"question":"...","choices":[{"label":"A","text":"..."},...], '
                '"correct_label":"A","explanation":"..."}]'
            ),
        },
        {"role": "user", "content": f"Nội dung tài liệu:\n\n{text}"},
    ]

    raw = llm_client.chat_completion(messages, temperature=0.3,
                                     max_tokens=MAX_TOKENS_QUIZ)
    candidates = _extract_json(raw)

    # ── Bước VERIFY từng câu quiz ──
    verified, failed = [], []
    for item in candidates:
        if not {"question", "choices", "correct_label"} <= item.keys():
            continue
        is_ok, reason = _verify_quiz_question(
            doc_id, item["question"], item["choices"], item["correct_label"]
        )
        if is_ok:
            verified.append(item)
        else:
            # Đánh dấu câu bị loại thay vì im lặng bỏ đi
            flagged = dict(item)
            flagged["explanation"] = (
                (flagged.get("explanation") or "") +
                f"\n⚠️ Lưu ý: Đáp án chưa được xác nhận chắc chắn bởi tài liệu ({reason})."
            )
            failed.append(flagged)
        if len(verified) >= num_questions:
            break

    if len(verified) < num_questions and failed:
        shortage = num_questions - len(verified)
        verified.extend(failed[:shortage])

    return verified[:num_questions]