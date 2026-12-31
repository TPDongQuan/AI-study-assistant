"""The study agent: a question goes in, the model decides which tools to call, an answer comes out.

The loop: ask the model. If it asks for tools, run them and show it the results, then ask again. It ends
when the model answers in plain text. Three limits keep a confused or looping model cheap:
  - MAX_STEPS: calls to the model per question. The last call may not use tools (tool_choice="none"),
    so the model has to answer with what it has.
  - MAX_TOOL_CALLS: tool runs per question. Each flashcard or quiz tool costs several LLM calls.
  - MAX_RESULT_CHARS: size of one tool result shown to the model. The client still gets the full output.
"""
import json
from typing import Any, List, Optional, Tuple

from app.services import agent_tools, llm_client
from app.services.agent_tools import ToolError
from app.services.llm_client import LLMError

MAX_STEPS = 5
MAX_TOOL_CALLS = 6
MAX_RESULT_CHARS = 8000

SYSTEM_PROMPT = (
    "You are a study assistant for ONE uploaded document. You work through tools. The document is already "
    "chosen, so no tool asks for a document id.\n"
    "- To answer a question about the document, call search_document first and answer ONLY from the passages "
    "it returns. Cite pages like (p. 3). If the passages do not contain the answer, say that the document "
    "does not mention it. Never invent facts.\n"
    "- Call make_flashcards, make_quiz or summarize only when the user asks for flashcards, a quiz or a "
    "summary of the whole document.\n"
    "- Flashcards and quiz questions are shown to the user separately: say briefly what you made and do not "
    "copy them into your answer. For a summary, write the summary in your answer.\n"
    "- If a tool returns an error, read it: fix the arguments and try again, or tell the user what went wrong.\n"
    "- Answer in the language of the user's question and keep the answer short."
)

# Sent before the last call, which may not use tools. Without it a model that was told "call search_document first"
# sometimes writes the call as text instead of answering.
FINAL_TURN_NOTICE = (
    "You cannot call tools any more. Write your final answer now, in plain text, using only what you have "
    "already found. If that is not enough to answer, say so."
)


class AgentError(LLMError):
    """The model never gave an answer. It is an LLMError, so the API answers 502."""


def _run_tool(call: llm_client.ToolCall, doc_id: str) -> Tuple[Any, Optional[str]]:
    """Run one tool call. Returns (output, None) or (None, an error message written for the model).

    Only expected failures are caught: bad arguments, nothing to work on, the LLM failing inside a tool.
    A bug (KeyError, ...) is not hidden as a tool error, it crashes the request.
    """
    tool = agent_tools.TOOLS.get(call.name)
    if tool is None:
        return None, f"Unknown tool {call.name!r}. Available tools: {', '.join(agent_tools.TOOLS)}."
    if call.error:
        return None, f"Could not read the arguments of {call.name}: {call.error}"
    try:
        return tool.call(doc_id, call.arguments), None
    except (ToolError, LLMError) as e:
        return None, str(e)


def _tool_message(call_id: str, output: Any, error: Optional[str]) -> dict:
    """What the model sees: {"ok": true, "result": ...} or {"ok": false, "error": "..."}."""
    payload = {"ok": False, "error": error} if error is not None else {"ok": True, "result": output}
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _written_as_a_tool_call(text: str) -> bool:
    """True for an 'answer' like search_document(query="x"): a model that may not call a tool can write the call as text."""
    start = text.lstrip()
    return any(start.startswith(f"{name}(") for name in agent_tools.TOOLS)


def _result(reply: llm_client.ToolReply, steps: List[dict]) -> dict:
    if _written_as_a_tool_call(reply.content):
        raise AgentError(f"Model viết lời gọi tool thành chữ thay vì trả lời (model='{reply.model}')")
    return {"answer": reply.content, "steps": steps, "model": reply.model}


def run_agent(doc_id: str, question: str, max_steps: int = MAX_STEPS) -> dict:
    """Answer `question` about the document, using tools when the model asks for them.

    Returns {"answer": str, "steps": [{"tool", "arguments", "ok", "output", "error"}, ...], "model": str}.
    `steps` records every tool call, in order, with the full output of the tool.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    definitions = agent_tools.tool_definitions()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    steps: List[dict] = []
    tool_runs = 0

    for _ in range(max_steps - 1):  # the turns in which the model may use tools
        reply = llm_client.chat_with_tools(messages, definitions, tool_choice="auto")
        if not reply.tool_calls:
            return _result(reply, steps)

        messages.append(reply.assistant_message())
        for call in reply.tool_calls:
            # Every tool call must get an answer, even one we refuse to run: the API rejects the next
            # request when a tool_call_id has no matching tool message.
            if tool_runs >= MAX_TOOL_CALLS:
                output, error = None, "Too many tool calls for one question. Answer with what you already have."
            else:
                tool_runs += 1
                output, error = _run_tool(call, doc_id)
            messages.append(_tool_message(call.id, output, error))
            steps.append(
                {"tool": call.name, "arguments": call.arguments, "ok": error is None, "output": output, "error": error}
            )

    # Last turn: no tools allowed, the model must answer with what it has.
    messages.append({"role": "user", "content": FINAL_TURN_NOTICE})
    reply = llm_client.chat_with_tools(messages, definitions, tool_choice="none")
    if reply.tool_calls:
        raise AgentError(f"Model vẫn đòi gọi tool ở lượt cuối thay vì trả lời (model='{reply.model}')")
    return _result(reply, steps)