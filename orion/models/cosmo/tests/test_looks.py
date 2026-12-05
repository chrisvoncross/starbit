import pytest

from orion.models.cosmo.looks import Looks


def test_the_last_hours_open_once(tmp_path):
    book = Looks(tmp_path / "looks.json")
    assert book.charge("a", "middle") == 1
    book.charge("stand", "last")
    with pytest.raises(ValueError):
        book.charge("stand", "last")
