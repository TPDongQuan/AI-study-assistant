"""Chunking: size limits, overlap and page attribution."""
import pytest

from app.services.chunking import _find_break_point, chunk_pages
from app.services.document_loader import PageText

LONG_TEXT = " ".join(f"Sentence number {i} ends here." for i in range(100))


def make_page(number: int, text: str) -> PageText:
    return PageText(page=number, text=text)


def test_short_page_becomes_a_single_chunk():
    chunks = chunk_pages([make_page(1, "A short page.")])
    assert [(c.chunk_id, c.page, c.text) for c in chunks] == [(0, 1, "A short page.")]


def test_ids_are_contiguous_across_pages_and_page_numbers_are_kept():
    pages = [make_page(3, "First page text."), make_page(7, "Second page text.")]
    chunks = chunk_pages(pages)
    assert [c.chunk_id for c in chunks] == [0, 1]
    assert [c.page for c in chunks] == [3, 7]


def test_no_pages_gives_no_chunks():
    assert chunk_pages([]) == []


@pytest.mark.parametrize("overlap", [100, 150])
def test_overlap_must_be_smaller_than_chunk_size(overlap):
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages([make_page(1, "text")], chunk_size=100, overlap=overlap)


def test_page_of_exactly_chunk_size_is_not_split():
    assert len(chunk_pages([make_page(1, "a" * 700)])) == 1
    assert len(chunk_pages([make_page(1, "a" * 701)])) == 2


@pytest.mark.parametrize(
    ("text", "ideal_end", "expected"),
    [
        ("short", 100, 5),  # beyond the end: cut at the end of the text
        ("Hello world. Another sentence here", 20, 12),  # just after the sentence end
        ("One. Two. Three. Four five six", 20, 16),  # the last sentence end in the window
        ("line one\nline two continues", 15, 9),  # a newline counts as a break
        ("word word word word", 12, 10),  # no punctuation: just after the last space
        ("x" * 200, 100, 100),  # nothing to break on: hard cut
    ],
    ids=["past-end", "sentence", "last-sentence", "newline", "space", "hard-cut"],
)
def test_find_break_point(text, ideal_end, expected):
    assert _find_break_point(text, ideal_end) == expected


def test_long_page_is_split_with_overlap_and_no_gaps():
    chunks = chunk_pages([make_page(1, LONG_TEXT)], chunk_size=700, overlap=100)

    assert len(chunks) > 1
    assert all(len(c.text) <= 700 for c in chunks)

    starts = []
    search_from = 0
    for chunk in chunks:
        start = LONG_TEXT.find(chunk.text, search_from)
        assert start != -1, "every chunk must be a slice of the page text"
        starts.append(start)
        search_from = start

    assert starts[0] == 0
    for i in range(len(chunks) - 1):
        end_of_current = starts[i] + len(chunks[i].text)
        assert starts[i + 1] < end_of_current, "chunks must overlap, so no text is lost"
    assert starts[-1] + len(chunks[-1].text) == len(LONG_TEXT)


def test_text_without_spaces_is_hard_cut_and_terminates():
    chunks = chunk_pages([make_page(1, "x" * 5000)])
    assert all(len(c.text) <= 700 for c in chunks)
    assert sum(len(c.text) for c in chunks) >= 5000