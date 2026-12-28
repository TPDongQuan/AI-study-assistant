"""Manual check: does an OpenRouter model handle tool calling well enough for the agent?

Run it from the repo root with the virtual environment active and OPENROUTER_API_KEY in .env:

    python -m scripts.probe_tool_calling --model <model-id> --runs 3

Each run sends two real requests:
  1. a question that needs the `search_document` tool. The reply must contain a tool call
     with the right name and arguments that parse as JSON.
  2. the tool result sent back. The reply must be a plain text answer, not another tool call.

This is not a test: it uses the network, so pytest never collects it. Free models may be rate limited.
"""
import argparse
import json
import sys

import requests

from app.config import settings

TOOL = {
    "type": "function",
    "function": {
        "name": "search_document",
        "description": "Search the uploaded document and return the passages most relevant to the query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for in the document."}},
            "required": ["query"],
        },
    },
}
PROMPT = (
    "Use the search_document tool to find out where photosynthesis takes place, "
    "then answer in one sentence."
)
TOOL_RESULT = "Photosynthesis takes place in the chloroplast. (page 1)"


def post(payload: dict) -> dict:
    """POST to chat/completions. Any failure becomes a RuntimeError with a readable message."""
    url = f"{settings.OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
    except requests.RequestException as e:
        raise RuntimeError(f"network error: {e}") from e
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    try:
        data = resp.json()
        message = data["choices"][0]["message"]
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise RuntimeError(f"unexpected reply shape: {resp.text[:300]}") from e
    if not isinstance(message, dict):
        raise RuntimeError(f"unexpected reply shape: {resp.text[:300]}")
    return data


def request_body(model: str, messages: list, strict: bool) -> dict:
    body = {
        "model": model,  # no fallback "models" list: we want to test exactly this model
        "messages": messages,
        "tools": [TOOL],
        "tool_choice": "auto",
        "temperature": 0,
        # Reasoning models spend tokens thinking before they answer. A small limit would cut the reply
        # and look like a tool-calling failure, so leave room.
        "max_tokens": 2000,
    }
    if strict:
        # Only route to providers that support every parameter we send (including tools).
        body["provider"] = {"require_parameters": True}
    return body


def probe_once(model: str, strict: bool) -> tuple[bool, str]:
    """One full round trip. Returns (ok, short explanation)."""
    messages = [{"role": "user", "content": PROMPT}]
    data = post(request_body(model, messages, strict))
    used = data.get("model", "unknown")
    message = data["choices"][0]["message"]

    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return False, f"no tool call (answered in text instead). used={used}"
    call = tool_calls[0]
    try:
        name = call["function"]["name"]
        raw_args = call["function"]["arguments"]
        call_id = call["id"]
    except (KeyError, TypeError):
        return False, f"malformed tool call: {str(call)[:200]}"
    if name != "search_document":
        return False, f"called an unknown tool {name!r}. used={used}"
    if not isinstance(raw_args, str):
        return False, f"arguments is not a JSON string (got {type(raw_args).__name__}). used={used}"
    try:
        args = json.loads(raw_args)
    except ValueError:
        return False, f"arguments are not valid JSON: {raw_args[:120]!r}. used={used}"
    if not isinstance(args, dict) or not isinstance(args.get("query"), str) or not args["query"].strip():
        return False, f"arguments have no usable 'query': {raw_args[:120]!r}. used={used}"

    # Round trip: send the tool result back and expect a plain text answer.
    messages += [
        {"role": "assistant", "content": message.get("content") or "", "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": call_id, "content": TOOL_RESULT},
    ]
    data2 = post(request_body(model, messages, strict))
    message2 = data2["choices"][0]["message"]
    if message2.get("tool_calls"):
        return False, "after the tool result it asked for another tool call instead of answering"
    answer = message2.get("content")
    if not isinstance(answer, str) or not answer.strip():
        return False, "after the tool result the answer was empty"
    if "chloroplast" not in answer.lower():
        return False, f"the answer ignored the tool result: {answer[:120]!r}"
    return True, f"query={args['query']!r}; answer={answer.strip()[:80]!r}; used={used}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe a model for tool-calling support.")
    parser.add_argument(
        "--model",
        default=settings.OPENROUTER_AGENT_MODEL or settings.OPENROUTER_MODEL,
        help="OpenRouter model id (default: OPENROUTER_AGENT_MODEL, else OPENROUTER_MODEL)",
    )
    parser.add_argument("--runs", type=int, default=3, help="how many full round trips to try")
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="do not require providers that support tools (a model may then silently ignore them)",
    )
    args = parser.parse_args()

    if not settings.OPENROUTER_API_KEY:
        print("OPENROUTER_API_KEY is empty. Put your key in .env first.")
        return 2

    print(f"Model: {args.model}   runs: {args.runs}   strict routing: {not args.no_strict}")
    passed = 0
    for i in range(1, args.runs + 1):
        try:
            ok, detail = probe_once(args.model, strict=not args.no_strict)
        except RuntimeError as e:
            ok, detail = False, str(e)
        passed += ok
        print(f"  run {i}: {'OK  ' if ok else 'FAIL'} {detail}")
    print(f"Result: {passed}/{args.runs} runs OK")
    return 0 if passed == args.runs else 1


if __name__ == "__main__":
    sys.exit(main())