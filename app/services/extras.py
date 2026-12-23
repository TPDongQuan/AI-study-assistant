"""
Bước 5 (mở rộng) — Tóm tắt, Flashcard, Quiz với pipeline có VERIFICATION.

Pipeline flashcard/quiz nâng cấp (2 bước):
  Bước A — GENERATE: LLM đọc nội dung tài liệu (theo từng batch, rải đều toàn
                     bộ tài liệu) → sinh câu hỏi + đáp án dự thảo
  Bước B — VERIFY:   Với mỗi câu, retrieve chunk liên quan nhất từ FAISS
                     (chỉ dựa vào câu hỏi, không dùng đáp án để tránh verify
                     "tự chứng minh chính mình") → prompt LLM thứ hai xác
                     nhận đáp án có khớp tài liệu không → chỉ giữ câu PASS,
                     đánh dấu FAIL để loại hoặc cảnh báo

"""
import itertools
import json
import random
import re
from typing import Callable, Dict, List, Optional, Tuple

from app.services import llm_client, vector_store
from app.services.embedding import embed_query

MAX_CHARS_PER_BATCH        = 6000
MAX_TOKENS_SECTION_SUMMARY = 2200
MAX_TOKENS_FINAL_SUMMARY   = 4000
MAX_TOKENS_FLASHCARD       = 3000
MAX_TOKENS_QUIZ            = 4000
MAX_TOKENS_VERIFY          = 300   # verify ngắn, chỉ cần YES/NO + lý do
VERIFY_TOP_K               = 5     # số chunk retrieve khi verify 1 câu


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


def _retrieve_context(doc_id: str, query: str, top_k: int = VERIFY_TOP_K) -> str:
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


# ── GENERATE theo batch (dùng chung cho flashcard lẫn quiz) ────────────────

def _generate_across_batches(
    chunks: List[dict],
    generate_total: int,
    build_messages: Callable[[str, int, int, int], List[dict]],
    max_tokens: int,
) -> List[dict]:
    """
    Sinh candidate theo từng batch (số lượng phân bổ theo tỉ lệ độ dài batch,
    không cắt cứng đầu tài liệu), rồi ROUND-ROBIN candidate giữa các batch —
    để vòng verify dừng sớm (đủ số lượng cần) vẫn lấy đều từ mọi phần tài
    liệu thay vì luôn ưu tiên batch đầu.

    build_messages(text, share, page_start, page_end) -> messages
        `share` là số câu nên sinh cho batch đó.

    1 batch lỗi (JSON hỏng, lỗi mạng...) không làm mất candidate của các
    batch khác — batch đó chỉ đơn giản đóng góp danh sách rỗng.
    Nhưng nếu MỌI batch đều lỗi, ném lại lỗi đầu tiên: trả danh sách rỗng sẽ
    che giấu việc LLM đang sập, và API không thể trả 502.
    """
    batches = _batch_chunks(chunks, MAX_CHARS_PER_BATCH)
    total_chars = sum(len(c["text"]) for c in chunks) or 1

    per_batch: List[List[dict]] = []
    errors: List[Exception] = []
    for batch in batches:
        batch_chars = sum(len(c["text"]) for c in batch)
        share = max(1, round(generate_total * batch_chars / total_chars))
        text = "\n\n".join(c["text"] for c in batch)
        messages = build_messages(text, share, batch[0]["page"], batch[-1]["page"])
        try:
            raw = llm_client.chat_completion(messages, temperature=0.3, max_tokens=max_tokens)
            items = _extract_json(raw)
            per_batch.append(items if isinstance(items, list) else [])
        except Exception as e:
            errors.append(e)
            per_batch.append([])
    # Every batch failed: tell the caller instead of returning [] (hides an LLM outage).
    if errors and len(errors) == len(batches):
        raise errors[0]
    # Round-robin: lấy lần lượt 1 câu mỗi batch, xoay vòng, thay vì nối tuần tự
    return [
        item for group in itertools.zip_longest(*per_batch)
        for item in group if item is not None
    ]


# ── VERIFY (dùng chung cho cả flashcard lẫn quiz) ───────────────────────────

def _is_flashcard(item) -> bool:
    """Candidate từ LLM có đúng dạng {"question": str, "answer": str} không."""
    return (
        isinstance(item, dict)
        and isinstance(item.get("question"), str)
        and isinstance(item.get("answer"), str)
    )


def _is_quiz_question(item) -> bool:
    """Candidate từ LLM có đủ để verify, xáo và hiển thị không: câu hỏi, các lựa chọn có nhãn và đáp án đúng nằm trong đó."""
    if not isinstance(item, dict) or not isinstance(item.get("question"), str):
        return False
    choices = item.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    if not all(isinstance(c, dict) and "label" in c and "text" in c for c in choices):
        return False
    return any(c["label"] == item.get("correct_label") for c in choices)


def _judge(messages: List[dict]) -> Tuple[Optional[bool], str]:
    """
    Chạy 1 prompt verify. Trả về (verdict, reason):
      True  = PASS, False = FAIL,
      None  = KHÔNG verify được (LLM lỗi, JSON hỏng, kết quả không hiểu được).
    None khác False: người dùng cần được báo "chưa kiểm chứng", không phải "sai".
    """
    try:
        raw = llm_client.chat_completion(messages, temperature=0.0, max_tokens=MAX_TOKENS_VERIFY)
        data = _extract_json(raw)
    except Exception as e:
        return None, f"Verify lỗi kỹ thuật: {e}"
    if not isinstance(data, dict):
        return None, "Verify trả về dữ liệu không đúng định dạng."
    verdict = str(data.get("result", "")).strip().upper()
    reason = str(data.get("reason", ""))
    if verdict == "PASS":
        return True, reason
    if verdict == "FAIL":
        return False, reason
    return None, f"Verify trả về kết quả không hiểu được: {verdict or 'trống'}."


def _verify_flashcard(doc_id: str, question: str, answer: str) -> Tuple[Optional[bool], str]:
    """
    Xác nhận câu trả lời của flashcard có được hỗ trợ bởi tài liệu không.
    Chỉ dùng CÂU HỎI để retrieve (không dùng answer) — nếu dùng cả answer,
    một đáp án bịa nhưng dùng đúng từ vựng chuyên ngành có thể "tự kéo" ra
    chunk giống về mặt từ ngữ và khiến verify PASS nhầm.
    Trả về (is_valid: bool, reason: str).
    """
    context = _retrieve_context(doc_id, question)
    if not context:
         # Không tìm được chunk nào → không thể verify → trả None để nơi gọi đánh dấu "chưa kiểm chứng"
        return None, "Không tìm được chunk để verify."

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
    return _judge(messages)


def _verify_quiz_question(
    doc_id: str, question: str, choices: List[dict], correct_label: str
) -> Tuple[Optional[bool], str]:
    """
    Xác nhận đáp án đúng của câu quiz có được hỗ trợ bởi tài liệu không.
    Cũng chỉ dùng CÂU HỎI để retrieve, cùng lý do như _verify_flashcard.
    """
    correct_text = next(
        (c["text"] for c in choices if c.get("label") == correct_label), ""
    )
    context = _retrieve_context(doc_id, question)
    if not context:
        return None, "Không tìm được chunk để verify."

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
    return _judge(messages)


def _shuffle_choices(item: dict) -> dict:
    """
    Xáo vị trí đáp án (giữ nguyên bộ nhãn A/B/C/D...), tránh LLM thiên lệch
    đặt đáp án đúng luôn ở cùng 1 vị trí — người học có thể vô tình học
    "mẹo vị trí" thay vì học nội dung.
    """
    choices = item.get("choices", [])
    correct_text = next(
        (c["text"] for c in choices if c.get("label") == item.get("correct_label")), None
    )
    if correct_text is None:
        return item  # dữ liệu thiếu correct_label khớp — giữ nguyên, không đoán

    labels = [c["label"] for c in choices]
    texts = [c["text"] for c in choices]
    random.shuffle(texts)

    new_item = dict(item)
    new_item["choices"] = [{"label": label, "text": t} for label, t in zip(labels, texts)]
    new_item["correct_label"] = next(
        c["label"] for c in new_item["choices"] if c["text"] == correct_text
    )
    return new_item


# ── TÓM TẮT (map-reduce, không cần verify) ───────────────────────────────────

def _is_truncated(raw: str, finish_reason: str = "unknown") -> bool:
    """Ưu tiên finish_reason từ API; chỉ đoán qua dấu câu khi provider không trả field này."""
    if finish_reason == "length":
        return True
    if finish_reason not in ("unknown", None):
        return False  # 'stop', 'content_filter'... → model tự dừng, không phải hết token
    tail = raw.strip()[-1:]
    return tail not in ".!?…\"”)»:"


def _chat_with_continuation(
    messages: List[dict],
    temperature: float,
    max_tokens: int,
    max_rounds: int = 3,
) -> str:
    """
    Gọi LLM; nếu output bị cắt vì hết max_tokens, tự động gọi tiếp để nối
    phần còn thiếu thay vì trả kết quả dang dở.
    """
    full_text = ""
    convo = list(messages)
    for _ in range(max_rounds):
        raw, finish_reason = llm_client.chat_completion_with_finish_reason(
            convo, temperature=temperature, max_tokens=max_tokens
        )
        full_text += raw
        if not _is_truncated(raw, finish_reason):
            break
        convo = convo + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": (
                "Nội dung bị ngắt giữa chừng. Viết tiếp CHÍNH XÁC từ chỗ bị ngắt, "
                "không lặp lại phần đã viết, không thêm lời dẫn hay tiêu đề mới."
            )},
        ]
    return full_text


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
        summary = _chat_with_continuation(messages, temperature=0.2, max_tokens=MAX_TOKENS_SECTION_SUMMARY)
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
        final_summary = _chat_with_continuation(messages, temperature=0.2, max_tokens=MAX_TOKENS_FINAL_SUMMARY)

    return {
        "summary": final_summary,
        "section_summaries": section_summaries if by_page_group else None,
    }


# ── FLASHCARD (Generate theo batch → Verify) ─────────────────────────────────

def generate_flashcards(doc_id: str, num_cards: int = 10) -> List[Dict]:
    chunks = _get_sorted_chunks(doc_id)
    if not chunks:
        return []

    # Sinh nhiều hơn để có dự phòng sau khi loại câu FAIL
    generate_total = min(num_cards + max(4, num_cards // 3), 50)

    def build_messages(text: str, share: int, page_start: int, page_end: int) -> List[dict]:
        return [
            {
                "role": "system",
                "content": (
                    f"Tạo đúng {share} flashcard dạng Q&A từ nội dung tài liệu bên dưới. "
                    "Mỗi câu hỏi phải có câu trả lời CHÍNH XÁC và CÓ THỂ KIỂM CHỨNG "
                    "trực tiếp từ nội dung tài liệu — không suy diễn thêm.\n"
                    "CHỈ trả về JSON hợp lệ, KHÔNG thêm chữ nào khác:\n"
                    '[{"question": "...", "answer": "..."}]'
                ),
            },
            {
                "role": "user",
                "content": f"Nội dung tài liệu (trang {page_start}-{page_end}):\n\n{text}",
            },
        ]

    candidates = _generate_across_batches(
        chunks, generate_total, build_messages, MAX_TOKENS_FLASHCARD
    )

    # ── Bước VERIFY từng flashcard (candidate đã round-robin đều theo tài liệu) ──
    verified, failed = [], []
    for item in candidates:
        if not _is_flashcard(item):
            continue  # candidate dị dạng từ LLM: bỏ qua thay vì làm sập cả request
        q, a = item["question"], item["answer"]
        verdict, reason = _verify_flashcard(doc_id, q, a)
        if verdict is True:
            verified.append({"question": q, "answer": a})
        elif verdict is None:
            # Không verify được (LLM lỗi, thiếu context, kết quả khó hiểu): vẫn giữ thẻ
            # (benefit of the doubt) nhưng nói rõ, thay vì để nó lọt qua như đã được kiểm tra.
            verified.append({
                "question": q,
                "answer": a + f"\n\n⚠️ Chưa kiểm chứng: không đối chiếu được câu này với tài liệu ({reason}).",
            })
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


# ── QUIZ (Generate theo batch → Verify) ──────────────────────────────────────

def generate_quiz(doc_id: str, num_questions: int = 5, num_choices: int = 4) -> List[Dict]:
    chunks = _get_sorted_chunks(doc_id)
    if not chunks:
        return []

    generate_total = min(num_questions + max(3, num_questions // 2), 30)
    labels = [chr(ord("A") + i) for i in range(num_choices)]

    def build_messages(text: str, share: int, page_start: int, page_end: int) -> List[dict]:
        return [
            {
                "role": "system",
                "content": (
                    f"Tạo đúng {share} câu hỏi trắc nghiệm, mỗi câu {num_choices} lựa chọn "
                    f"({', '.join(labels)}), 1 đáp án đúng. "
                    "Đáp án đúng PHẢI có thể kiểm chứng trực tiếp từ tài liệu — không suy diễn thêm.\n"
                    "CHỈ trả về JSON hợp lệ, KHÔNG thêm chữ nào khác:\n"
                    '[{"question":"...","choices":[{"label":"A","text":"..."},...], '
                    '"correct_label":"A","explanation":"..."}]'
                ),
            },
            {
                "role": "user",
                "content": f"Nội dung tài liệu (trang {page_start}-{page_end}):\n\n{text}",
            },
        ]

    candidates = _generate_across_batches(
        chunks, generate_total, build_messages, MAX_TOKENS_QUIZ
    )

    # ── Bước VERIFY từng câu quiz (candidate đã round-robin đều theo tài liệu) ──
    verified, failed = [], []
    for item in candidates:
        if not _is_quiz_question(item):
            continue  # candidate dị dạng từ LLM: bỏ qua thay vì làm sập cả request
        verdict, reason = _verify_quiz_question(
            doc_id, item["question"], item["choices"], item["correct_label"]
        )
        if verdict is True:
            verified.append(item)
        elif verdict is None:
            unverified = dict(item)
            unverified["explanation"] = (
                (unverified.get("explanation") or "") +
                f"\n⚠️ Chưa kiểm chứng: không đối chiếu được đáp án với tài liệu ({reason})."
            )
            verified.append(unverified)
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

    result = verified[:num_questions]
    return [_shuffle_choices(item) for item in result]