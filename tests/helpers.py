"""Small builders shared by several test files."""
from typing import List

from app.services import extras, vector_store
from app.services.chunking import Chunk
from app.services.embedding import embed_texts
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