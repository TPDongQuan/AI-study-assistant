"""The safety net itself: tests must never touch the real storage folder or leak state."""
from pathlib import Path

from app.config import settings
from app.services import vector_store


def test_storage_dir_is_a_private_temp_folder(hermetic_settings):
    assert Path(settings.STORAGE_DIR) == hermetic_settings
    assert Path(settings.STORAGE_DIR).resolve() != Path("storage").resolve()


def test_cache_starts_empty_and_is_filled_by_this_test():
    assert vector_store._CACHE == {}
    vector_store._CACHE["leak"] = {}


def test_cache_does_not_leak_from_the_previous_test():
    assert vector_store._CACHE == {}