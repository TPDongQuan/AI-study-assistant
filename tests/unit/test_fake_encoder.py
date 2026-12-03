"""The fake encoder must behave like the real one in the ways the app relies on."""
import sys

import numpy as np

from app.services.embedding import embed_query, embed_texts


def test_embed_texts_returns_normalised_float32_matrix():
    vectors = embed_texts(["hello world", "xin chào thế giới"])
    assert vectors.shape == (2, 64)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embedding_is_deterministic():
    assert np.array_equal(embed_texts(["the same text"]), embed_texts(["the same text"]))


def test_embed_query_has_shape_1_by_dim():
    assert embed_query("one question").shape == (1, 64)


def test_texts_sharing_words_are_more_similar():
    query, related, unrelated = embed_texts([
        "photosynthesis converts light into chemical energy",
        "plants use light for photosynthesis",
        "the stock market closed lower on tuesday",
    ])
    assert query @ related > query @ unrelated


def test_encoder_records_what_it_was_given(fake_encoder):
    embed_texts(["anything"])
    assert fake_encoder.calls == [["anything"]]


def test_sentence_transformers_is_not_imported():
    # Regression guard for the lazy import: tests and CI must not need torch.
    assert "sentence_transformers" not in sys.modules