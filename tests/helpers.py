"""Small builders shared by several test files."""
from typing import List

from app.services import extras, llm_client, vector_store
from app.services.chunking import Chunk
from app.services.embedding import embed_texts
from app.services.llm_client import ToolCall, ToolReply
from tests.fakes import PASS, FakeLLM


def add_doc(doc_id: str, texts: List[str], filename: str = "notes.txt", page: int = 1) -> List[Chunk]:
    """Store a document made of `texts` (one chunk each) using the fake encoder."""
    chunks = [Chunk(chunk_id=i, page=page, text=t) for i, t in enumerate(texts)]
    vector_store.create_index(
        doc_id=doc_id,
        filename=filename,
        chunks=chunks,
        vectors=embed_texts(texts),
        num_pages=page,
    )
    return chunks

def install_llm(monkeypatch, generate, verify=None, verify_default=PASS) -> FakeLLM:
    """Route every chat_completion call of the study tools to a FakeLLM and return it."""
    llm = FakeLLM(generate, verify, verify_default)
    monkeypatch.setattr(extras.llm_client, "chat_completion", llm)
    return llm



def script_llm(monkeypatch, replies) -> list:
    """Make llm_client.chat_completion answer from `replies`, in call order.

    A reply may be an Exception to raise. When the list runs out, the last reply repeats.
    Returns the list of message lists that were sent, one per call.
    """
    calls = []

    def fake_chat_completion(messages, temperature=0.7, max_tokens=1000, **kwargs):
        calls.append(messages)
        reply = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(extras.llm_client, "chat_completion", fake_chat_completion)
    return calls

# ---------- scripted model for the tool-calling agent ----------


def tool_call(name: str, arguments=None, *, call_id: str = "call_1", error=None) -> ToolCall:
    """One tool the scripted model asks for. `error` mimics arguments that could not be parsed."""
    return ToolCall(call_id, name, {} if arguments is None else arguments, error)


def tool_reply(*calls: ToolCall, model: str = "test/agent") -> ToolReply:
    """A model reply that asks for tools and says nothing else."""
    return ToolReply("", list(calls), "tool_calls", model)


def text_reply(content: str, model: str = "test/agent") -> ToolReply:
    """A model reply that is a plain answer."""
    return ToolReply(content, [], "stop", model)


def script_agent(monkeypatch, replies) -> list:
    """Make llm_client.chat_with_tools answer from `replies`, in call order. The last reply repeats.

    A reply may be an Exception to raise. Returns one dict per call, in order:
    {"messages": the messages as they were sent, "tools": ..., "tool_choice": ...}.
    """
    calls = []

    def fake_chat_with_tools(messages, tools, *, tool_choice="auto", **kwargs):
        calls.append({"messages": list(messages), "tools": tools, "tool_choice": tool_choice})
        reply = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(llm_client, "chat_with_tools", fake_chat_with_tools)
    return calls