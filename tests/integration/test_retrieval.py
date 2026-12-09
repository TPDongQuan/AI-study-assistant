"""Whole ingest path with real code: loader -> chunker -> (fake) encoder -> FAISS -> search.

The fake encoder is lexical (shared words = similar vectors), so these tests prove the
plumbing is wired correctly: chunk i is found by its own words and carries its own page
and text. They say nothing about semantic quality: that needs a real model and evals.

Test này dùng loader, chunker, FAISS thật, chỉ model embedding là giả (so khớp theo từ chung). 
Vì vậy nó chứng minh các khâu nối đúng với nhau (vector hàng i khớp metadata hàng i), 
không chứng minh chất lượng tìm kiếm ngữ nghĩa. Phần đó thuộc về bước evals sau này. Bạn nên nói rõ giới hạn này.
"""
import os
import tempfile

from app.services import vector_store
from app.services.chunking import chunk_pages
from app.services.document_loader import load_document
from app.services.embedding import embed_query, embed_texts

DOC = "0123456789ab"

PHOTOSYNTHESIS = (
    "Photosynthesis takes place in the chloroplast of a plant cell. Chlorophyll absorbs sunlight "
    "and the plant uses the energy to turn carbon dioxide and water into glucose and oxygen."
)
REVOLUTION = (
    "The French Revolution began in 1789 with the storming of the Bastille. The monarchy was "
    "abolished and the republic proclaimed, while the Estates General gave way to a national assembly."
)
RESPIRATION = (
    "Cellular respiration happens in the mitochondria. Glucose is broken down with oxygen to "
    "release ATP, the molecule that cells use as their everyday energy currency."
)


def ingest(text: str, ext: str = ".txt", chunk_size: int = 250, overlap: int = 20) -> int:
    """Run the same steps as POST /documents/upload, without HTTP. Returns the chunk count."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"upload{ext}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        pages = load_document(path, ext)
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    vector_store.create_index(
        doc_id=DOC,
        filename=f"upload{ext}",
        chunks=chunks,
        vectors=embed_texts([c.text for c in chunks]),
        num_pages=len(pages),
    )
    return len(chunks)


def best_chunk(question: str) -> dict:
    return vector_store.search(DOC, embed_query(question), top_k=1)[0]


def test_each_question_finds_the_chunk_that_talks_about_it():
    count = ingest("\n\n".join([PHOTOSYNTHESIS, REVOLUTION, RESPIRATION]))
    assert count >= 3  # the document really was split, otherwise this test proves nothing

    assert "chloroplast" in best_chunk("photosynthesis chloroplast chlorophyll sunlight")["text"]
    assert "Bastille" in best_chunk("french revolution bastille monarchy")["text"]
    assert "mitochondria" in best_chunk("mitochondria respiration atp energy")["text"]


def test_a_chunk_found_by_search_is_the_same_chunk_stored_in_the_index():
    ingest("\n\n".join([PHOTOSYNTHESIS, REVOLUTION, RESPIRATION]))
    stored = {c["chunk_id"]: c["text"] for c in vector_store.get_all_chunks(DOC)}

    for question in ("chlorophyll sunlight glucose", "monarchy republic assembly", "ATP energy currency"):
        hit = best_chunk(question)
        assert stored[hit["chunk_id"]] == hit["text"]  # vector row i still maps to meta row i


def test_retrieval_survives_a_restart():
    ingest("\n\n".join([PHOTOSYNTHESIS, REVOLUTION, RESPIRATION]))
    before = best_chunk("monarchy republic national assembly")

    vector_store._CACHE.clear()

    assert best_chunk("monarchy republic national assembly") == before