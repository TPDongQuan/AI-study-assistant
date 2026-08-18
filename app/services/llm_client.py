"""
Bước 4 (phần LLM) — Client gọi OpenRouter (https://openrouter.ai).
"""
from typing import List, Optional

import requests

from app.config import settings


class LLMError(Exception):
    pass


def chat_completion(
    messages: List[dict],
    temperature: float = 0.3,
    max_tokens: int = 1024,
    model: Optional[str] = None,
) -> str:
    """
    Gọi OpenRouter chat completions, trả về nội dung text của câu trả lời.
    Raises LLMError cho mọi trường hợp thất bại (kết nối, HTTP, content rỗng).
    """
    if not settings.OPENROUTER_API_KEY:
        raise LLMError(
            "Chưa cấu hình OPENROUTER_API_KEY trong file .env. "
            "Lấy key miễn phí tại https://openrouter.ai/keys"
        )

    url = f"{settings.OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": settings.APP_URL,
        "X-Title": settings.APP_NAME,
    }

    primary_model = model or settings.OPENROUTER_MODEL

    fallback_models = [
        m.strip()
        for m in settings.OPENROUTER_FALLBACK_MODELS.split(",")
        if m.strip()
    ]

    payload = {
        "model": primary_model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    if fallback_models:
        payload["models"] = fallback_models

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as e:
        raise LLMError(f"Không thể kết nối tới OpenRouter: {e}") from e

    if resp.status_code != 200:
        raise LLMError(f"OpenRouter trả lỗi {resp.status_code}: {resp.text[:500]}")

    data = resp.json()

    actual_model = data.get("model", "unknown")


    # Trích nội dung — tách 2 bước để lỗi rõ hơn
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Phản hồi OpenRouter không đúng định dạng: {data}") from e

    # content=null xảy ra khi: auto-router không tìm được model free, model bị
    # rate-limit, hoặc prompt bị từ chối. Cần raise LLMError thay vì AttributeError.
    if content is None:
        finish_reason = (data.get("choices") or [{}])[0].get("finish_reason", "unknown")
        raise LLMError(
            f"Model trả về nội dung rỗng "
            f"(finish_reason='{finish_reason}', "
            f"actual_model='{actual_model}'). "
            f"Primary='{primary_model}', "
            f"fallbacks={fallback_models}"
        )

    print(
        f"[OpenRouter] "
        f"requested='{primary_model}', "
        f"used='{actual_model}'"
    )

    return content.strip()