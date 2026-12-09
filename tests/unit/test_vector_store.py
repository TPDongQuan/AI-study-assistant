"""vector_store: one FAISS index per document, kept in RAM and mirrored on disk."""
import json
from datetime import datetime, timedelta

import pytest

from app.services import vector_store
from app.services.embedding import embed_query
from tests.helpers import add_doc

DOC = "0123456789ab"
OTHER = "ba9876543210"

TEXTS = [
    "photosynthesis converts sunlight into chemical energy inside the chloroplast",
    "mitochondria release energy from glucose during cellular respiration",
    "the french revolution began in 1789 and ended the monarchy",
]


def test_create_index_writes_three_files_and_info(hermetic_settings):
    add_doc(DOC, TEXTS, filename="biology.txt")

    folder = hermetic_settings / DOC
    assert sorted(p.name for p in folder.iterdir()) == ["index.faiss", "info.json", "meta.pkl"]
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    assert info["doc_id"] == DOC
    assert info["filename"] == "biology.txt"
    assert info["num_chunks"] == 3


def test_search_returns_the_most_similar_chunk_first():
    add_doc(DOC, TEXTS)

    results = vector_store.search(DOC, embed_query("chloroplast sunlight photosynthesis"), top_k=3)

    assert results[0]["chunk_id"] == 0
    assert results[0]["text"] == TEXTS[0]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert set(results[0]) == {"chunk_id", "page", "text", "score"}


def test_search_asking_for_more_chunks_than_exist_returns_what_exists():
    add_doc(DOC, TEXTS[:2])

    results = vector_store.search(DOC, embed_query("energy"), top_k=10)

    assert len(results) == 2  # no crash and no -1 placeholder rows


def test_search_after_a_restart_reloads_from_disk():
    add_doc(DOC, TEXTS)
    before = vector_store.search(DOC, embed_query("french revolution"), top_k=2)

    vector_store._CACHE.clear()  # what a server restart does to the RAM cache
    assert DOC not in vector_store._CACHE
    after = vector_store.search(DOC, embed_query("french revolution"), top_k=2)

    assert after == before
    assert DOC in vector_store._CACHE  # the disk read refilled the cache


def test_missing_document_is_reported_clearly():
    assert vector_store.get_store(DOC) is None
    assert vector_store.get_info(DOC) is None
    with pytest.raises(FileNotFoundError):
        vector_store.search(DOC, embed_query("anything"), top_k=3)
    with pytest.raises(FileNotFoundError):
        vector_store.get_all_chunks(DOC)


def test_a_half_written_document_counts_as_missing(hermetic_settings):
    add_doc(DOC, TEXTS)
    (hermetic_settings / DOC / "meta.pkl").unlink()
    vector_store._CACHE.clear()

    assert vector_store.get_store(DOC) is None


def test_get_all_chunks_keeps_the_original_order():
    add_doc(DOC, TEXTS)
    assert [c["text"] for c in vector_store.get_all_chunks(DOC)] == TEXTS


def test_list_documents_is_empty_before_the_first_upload():
    assert vector_store.list_documents() == []


def test_list_documents_puts_the_newest_first_and_skips_stray_entries(hermetic_settings, monkeypatch):
    class Clock:  # every call to now() is one minute later, so the order is deterministic
        current = datetime(2026, 1, 1, 12, 0, 0)

        def now(self):
            self.current += timedelta(minutes=1)
            return self.current

    monkeypatch.setattr(vector_store, "datetime", Clock())
    add_doc(DOC, TEXTS[:1], filename="older.txt")
    add_doc(OTHER, TEXTS[1:2], filename="newer.txt")
    (hermetic_settings / "not-a-document").mkdir()  # folder without info.json
    (hermetic_settings / ".gitkeep").write_text("")  # plain file

    assert [d["filename"] for d in vector_store.list_documents()] == ["newer.txt", "older.txt"]


def test_delete_removes_disk_and_cache_and_leaves_other_documents_alone(hermetic_settings):
    add_doc(DOC, TEXTS)
    add_doc(OTHER, TEXTS)

    assert vector_store.delete_document(DOC) is True

    assert not (hermetic_settings / DOC).exists()
    assert DOC not in vector_store._CACHE
    assert vector_store.get_info(DOC) is None
    assert vector_store.get_info(OTHER) is not None
    assert (hermetic_settings / OTHER / "index.faiss").exists()


def test_deleting_twice_is_safe():
    add_doc(DOC, TEXTS)
    assert vector_store.delete_document(DOC) is True
    assert vector_store.delete_document(DOC) is False