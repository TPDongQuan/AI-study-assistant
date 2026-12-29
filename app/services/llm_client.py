"""
Bước 4 (phần LLM) — Client gọi OpenRouter (https://openrouter.ai).

File này là lớp giao tiếp duy nhất với LLM của project.
Các service như tóm tắt, flashcard, quiz và verify không tự gọi HTTP. Chúng chỉ gọi chat_completion(...) và nhận về text.
Tách riêng như vậy có 3 lợi ích:
Đổi provider hoặc model chỉ sửa một nơi.
Xử lý lỗi, header, fallback model nằm tập trung.
Các file khác không cần biết OpenRouter hoạt động thế nào.

"""
import json
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import requests

from app.config import settings


class LLMError(Exception):
    # Exception riêng của tầng LLM.
    # VÌ SAO CẦN: mọi lỗi (mất mạng, HTTP lỗi, content rỗng, thiếu key) đều
    # quy về 1 loại lỗi. Nơi gọi chỉ cần `except LLMError`, không phải đoán
    # requests.Timeout hay KeyError...
    pass


def _finish_reason(data: dict) -> str:
    """Lấy finish_reason của lựa chọn đầu tiên. Phản hồi dị dạng thì trả "unknown" thay vì nổ lỗi."""
    try:
        return data["choices"][0].get("finish_reason", "unknown")
    except (KeyError, IndexError, TypeError, AttributeError):
        return "unknown"


def _post_chat(payload: dict) -> dict:
    """
    POST `payload` to OpenRouter's chat/completions and return the parsed JSON body (always a dict).

    Every call to the provider (plain text and tool calling) goes through here, so the key check,
    headers, timeout and error handling live in one place. Every failure becomes an LLMError.
    """
    # ── 1. Kiểm tra cấu hình trước khi gọi mạng ──
    # Fail sớm: không có key thì gọi API chắc chắn lỗi 401. Báo thẳng nguyên
    # nhân (kèm link lấy key) dễ debug hơn một lỗi HTTP khó hiểu.
    if not settings.OPENROUTER_API_KEY:
        raise LLMError(
            "Chưa cấu hình OPENROUTER_API_KEY trong file .env. "
            "Lấy key miễn phí tại https://openrouter.ai/keys"
        )

    # ── 2. Dựng URL và header ──
    url = f"{settings.OPENROUTER_BASE_URL}/chat/completions"  # endpoint chuẩn OpenAI-compatible
    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",  # xác thực
        "Content-Type": "application/json",  # body gửi là JSON
        "HTTP-Referer": settings.APP_URL,  # tùy chọn: OpenRouter dùng để nhận diện app
        "X-Title": settings.APP_NAME,  # tùy chọn: tên app hiển thị trên dashboard
    }

    # ── 3. Gọi API, bắt lỗi mạng ──
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        # timeout=60: không có timeout thì request có thể treo vô hạn và làm
        # đứng luôn cả server khi người dùng bấm "tạo quiz".

    except requests.RequestException as e:
        # `from e` giữ lại lỗi gốc trong traceback để debug, nhưng bên ngoài
        # chỉ thấy LLMError với thông báo tiếng Việt dễ hiểu.
        raise LLMError(f"Không thể kết nối tới OpenRouter: {e}") from e

    # ── 4. Kiểm tra HTTP status ──
    # Khác 200 (401 sai key, 402 hết credit, 429 rate limit, 5xx...) → báo lỗi
    # kèm tối đa 500 ký tự body để thấy lý do mà không in cả đoạn dài.
    if resp.status_code != 200:
        raise LLMError(f"OpenRouter trả lỗi {resp.status_code}: {resp.text[:500]}")

    try:
        data = resp.json()
    except ValueError as e:  # JSONDecodeError của requests là một ValueError
        raise LLMError(
            f"Phản hồi OpenRouter không phải JSON hợp lệ: {resp.text[:200]!r}"
        ) from e
    if not isinstance(data, dict):
        raise LLMError(f"Phản hồi OpenRouter không đúng định dạng: {str(data)[:500]}")
    return data


def _log_used_model(requested: str, actual: str, finish_reason: str) -> None:
    # Useful with fallbacks: shows which model really answered and whether the reply was cut off.
    print(f"[OpenRouter] requested='{requested}', used='{actual}', finish_reason='{finish_reason}'")


def _chat_completion_raw(
    # """
    # Hàm LÕI (tiền tố _ = nội bộ). Thực sự gọi API, trả về (content, finish_reason).
    # Hai hàm public bên dưới đều dựa vào hàm này, nên logic gọi API chỉ viết 1 lần.
    # """

    messages: List[dict],
    temperature: float,
    max_tokens: int,
    model: Optional[str],
) -> Tuple[str, str]:
    # ── 1. Chọn model chính và danh sách model dự phòng ──
    # `model or ...`: nếu nơi gọi truyền model cụ thể thì dùng, không thì dùng
    # model mặc định trong config.
    primary_model = model or settings.OPENROUTER_MODEL

    # OPENROUTER_FALLBACK_MODELS là 1 chuỗi ngăn cách bằng dấu phẩy
    # ("modelA, modelB"). Tách thành list, strip khoảng trắng, bỏ phần tử rỗng.
    fallback_models = [
        m.strip()
        for m in settings.OPENROUTER_FALLBACK_MODELS.split(",")
        if m.strip()
    ]

    # ── 2. Body request ──
    payload = {
        "model": primary_model,
        "messages": messages,  # list {"role": ..., "content": ...}
        "temperature": temperature,  # 0.0 = ổn định/ít sáng tạo (verify); 0.3 = sinh nội dung
        "max_tokens": max_tokens,  # giới hạn độ dài output
    }

    # Chỉ gửi "models" khi có fallback. Đây là cơ chế của OpenRouter: model
    # chính lỗi/rate-limit thì tự chuyển sang model kế tiếp. Rất hữu ích khi
    # dùng model free vì chúng hay bị giới hạn.
    if fallback_models:
        payload["models"] = fallback_models

    # ── 3. Gọi API (key, header, mạng, HTTP status, JSON: xem _post_chat) ──
    data = _post_chat(payload)

    # ── 4. Lấy metadata ──
    # `model` trong response là model THỰC SỰ trả lời (có thể là fallback, khác
    # model đã yêu cầu) → dùng để log.
    actual_model = data.get("model", "unknown")

    # finish_reason cho biết VÌ SAO model dừng:
    #   "stop"   = tự kết thúc bình thường
    #   "length" = bị cắt do hết max_tokens
    finish_reason = _finish_reason(data)

    # ── 5. Trích nội dung câu trả lời ──
    # Tách riêng khỏi bước trên để lỗi "sai định dạng" báo rõ ràng, kèm toàn bộ
    # `data` để xem provider trả gì.
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Phản hồi OpenRouter không đúng định dạng: {data}") from e

    # ── 6. Xử lý content = null ──
    # Có thể xảy ra khi model bị rate-limit, không tìm được model free, hoặc
    # prompt bị từ chối. Nếu không chặn ở đây, `content.strip()` bên dưới sẽ
    # ném AttributeError khó hiểu. Thông báo kèm model đã dùng để biết model
    # nào gây ra.
    if content is None:
        raise LLMError(
            f"Model trả về nội dung rỗng "
            f"(finish_reason='{finish_reason}', "
            f"actual_model='{actual_model}'). "
            f"Primary='{primary_model}', "
            f"fallbacks={fallback_models}"
        )

    # ── 7. Log để theo dõi ──
    _log_used_model(primary_model, actual_model, finish_reason)

    # strip() bỏ khoảng trắng/xuống dòng thừa đầu cuối.
    if not isinstance(content, str):
        raise LLMError(
            f"Model trả về content không phải chuỗi ({type(content).__name__}): {str(content)[:200]}"
        )

    return content.strip(), finish_reason


def chat_completion(
    messages: List[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: Optional[str] = None,
) -> str:
    """Giữ nguyên chữ ký cũ — chỉ trả về text, cho mọi chỗ gọi hiện có."""
    content, _ = _chat_completion_raw(messages, temperature, max_tokens, model)
    return content

"""
    Hàm công khai chính: chỉ trả về TEXT.
    Giữ nguyên chữ ký cũ (backward compatible) → các chỗ đã gọi
    `llm_client.chat_completion(...)` (generate, verify) không phải sửa.
    `_` ở `content, _` nghĩa là bỏ finish_reason vì không cần.
"""
def chat_completion_with_finish_reason(

    messages: List[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Giống chat_completion() nhưng trả kèm finish_reason — dùng cho các chỗ
    cần biết chắc output có bị cắt vì hết max_tokens hay không (vd: nối
    tiếp bản tóm tắt bị ngắt giữa chừng), thay vì đoán qua dấu câu cuối.
    """
    return _chat_completion_raw(messages, temperature, max_tokens, model)

# ───────────────────────── Tool calling ─────────────────────────
# For the agent: send a list of tools along with the messages. The model answers with text, with tool
# calls, or with both.


@dataclass(frozen=True)
class ToolCall:
    """One tool the model asked for. `error` explains why the arguments are unusable (else None)."""

    id: str
    name: str
    arguments: dict
    error: Optional[str] = None


@dataclass(frozen=True)
class ToolReply:
    """What the model answered: text, tool calls, or both. `model` is the model that really answered."""

    content: str
    tool_calls: List[ToolCall]
    finish_reason: str
    model: str

    def assistant_message(self) -> dict:
        """The assistant turn to append to `messages` before the tool results.

        Arguments are written back as valid JSON text (an unusable call becomes {}), so the next request
        is never rejected because of something the model sent earlier.
        """
        message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments, ensure_ascii=False)},
                }
                for call in self.tool_calls
            ]
        return message


def _parse_arguments(raw: Any) -> Tuple[dict, Optional[str]]:
    """Turn the `arguments` of a tool call into a dict. Returns (arguments, None) or ({}, reason).

    Per the API it is a JSON string, but models also send a dict, an empty string or null for a call
    without arguments. The reason is written for the model, which sees it in the tool result and can retry.
    """
    if raw is None:
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return {}, f"arguments must be a JSON object, got {type(raw).__name__}"
    if not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}, f"arguments are not valid JSON: {raw[:100]!r}"
    if not isinstance(parsed, dict):
        return {}, f"arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, None


def _parse_tool_call(raw: Any) -> ToolCall:
    # Without an id there is no way to send a tool result back, so this is a provider failure (LLMError).
    # Broken arguments are different: they go into ToolCall.error so the agent can tell the model.
    try:
        call_id = raw["id"]
        function = raw["function"]
        name = function["name"]
    except (KeyError, TypeError) as e:
        raise LLMError(f"Tool call sai định dạng: {str(raw)[:200]}") from e
    if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
        raise LLMError(f"Tool call thiếu id hoặc tên tool: {str(raw)[:200]}")
    arguments, error = _parse_arguments(function.get("arguments"))
    return ToolCall(call_id, name, arguments, error)


def chat_with_tools(
    messages: List[dict],
    tools: List[dict],
    *,
    tool_choice: Any = "auto",
    temperature: float = 0.0,
    max_tokens: int = 2000,
    model: Optional[str] = None,
    strict_routing: bool = True,
) -> ToolReply:
    """
    Send `messages` together with `tools` (OpenAI format: {"type": "function", "function": {...}}).

    Model: `model`, else OPENROUTER_AGENT_MODEL, else OPENROUTER_MODEL.
    No fallback list is sent: a fallback model without tool support would silently turn the agent into a
    plain chatbot. strict_routing=True sends provider.require_parameters so OpenRouter only picks providers
    that support `tools` (404 if there is none; `python -m scripts.probe_tool_calling --no-strict` compares).
    """
    if not tools:
        raise ValueError("chat_with_tools needs at least one tool; use chat_completion for plain text")

    used_model = model or settings.OPENROUTER_AGENT_MODEL or settings.OPENROUTER_MODEL
    payload = {
        "model": used_model,
        "messages": messages,
        "tools": tools,
        "tool_choice": tool_choice,
        "temperature": temperature,
        "max_tokens": max_tokens,  # reasoning models spend tokens thinking before they call the tool
    }
    if strict_routing:
        payload["provider"] = {"require_parameters": True}

    data = _post_chat(payload)

    actual_model = data.get("model", "unknown")
    finish_reason = _finish_reason(data)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Phản hồi OpenRouter không đúng định dạng: {data}") from e
    if not isinstance(message, dict):
        raise LLMError(f"Phản hồi OpenRouter không đúng định dạng: {data}")

    # When a model calls tools its `content` is usually null. Unlike in chat_completion, that is not an error.
    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise LLMError(f"tool_calls không phải danh sách: {str(raw_calls)[:200]}")
    tool_calls = [_parse_tool_call(raw) for raw in raw_calls]

    content = message.get("content")
    if content is None:
        content = ""
    if not isinstance(content, str):
        raise LLMError(f"Model trả về content không phải chuỗi ({type(content).__name__}): {str(content)[:200]}")
    content = content.strip()

    if not tool_calls and not content:
        raise LLMError(
            f"Model không trả về tool call cũng không có nội dung "
            f"(finish_reason='{finish_reason}', actual_model='{actual_model}')"
        )

    _log_used_model(used_model, actual_model, finish_reason)
    return ToolReply(content, tool_calls, finish_reason, actual_model)