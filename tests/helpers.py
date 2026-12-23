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