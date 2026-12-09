"""doc_id comes straight from the URL / request body, so it must never reach the filesystem unchecked."""
import pytest

from app.services import vector_store
from tests.helpers import add_doc

GOOD_ID = "0123456789ab"

# Each of these would escape STORAGE_DIR (or wipe it) when joined onto the path.
BAD_IDS = [
    "",  # os.path.join(storage, "") is the storage folder itself
    ".",
    "..",
    "../outside",
    "a/../..",
    "..\\outside",
    "abc",  # too short
    "0123456789abc",  # too long
    "0123456789AB",  # upper-case hex is not what generate_doc_id produces
    "0123456789ab\n",  # "$" would accept this trailing newline, fullmatch does not
    "0123456789a/",
]


@pytest.fixture
def sandbox(hermetic_settings):
    """STORAGE_DIR exists and has one real document; a sentinel file sits next to it, outside."""
    add_doc(GOOD_ID, ["alpha beta gamma"])
    sentinel = hermetic_settings.parent / "precious.txt"
    sentinel.write_text("do not delete me")
    return hermetic_settings, sentinel


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_delete_refuses_unsafe_ids_and_destroys_nothing(sandbox, bad_id):
    storage, sentinel = sandbox
    assert vector_store.delete_document(bad_id) is False
    assert sentinel.exists()
    assert (storage / GOOD_ID / "index.faiss").exists()


def test_delete_refuses_an_absolute_path(sandbox, tmp_path):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("keep")
    # os.path.join(storage, "/abs/path") silently discards storage and returns "/abs/path"
    assert vector_store.delete_document(str(victim)) is False
    assert (victim / "keep.txt").exists()


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_reads_refuse_unsafe_ids(sandbox, bad_id):
    assert vector_store.get_info(bad_id) is None
    assert vector_store.get_store(bad_id) is None
    with pytest.raises(FileNotFoundError):
        vector_store.get_all_chunks(bad_id)


def test_get_info_does_not_read_a_file_outside_storage(sandbox):
    storage, _ = sandbox
    outside = storage.parent / "outside"
    outside.mkdir()
    (outside / "info.json").write_text('{"doc_id": "x", "filename": "secret.txt"}')
    assert vector_store.get_info("../outside") is None


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_create_index_refuses_unsafe_ids(hermetic_settings, bad_id):
    with pytest.raises(ValueError):
        add_doc(bad_id, ["alpha"])


def test_a_well_formed_id_that_does_not_exist_is_simply_not_found(sandbox):
    assert vector_store.delete_document("ffffffffffff") is False
    assert vector_store.get_info("ffffffffffff") is None


def test_ids_made_by_generate_doc_id_are_accepted():
    from app.utils.file_utils import generate_doc_id

    assert all(vector_store.is_valid_doc_id(generate_doc_id()) for _ in range(200))