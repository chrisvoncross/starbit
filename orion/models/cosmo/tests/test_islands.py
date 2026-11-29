from orion.models.cosmo.islands import Islands


def test_a_child_needs_two_living_parents_on_the_same_island(tmp_path):
    book = Islands(2, 2, tmp_path / "islands.json")
    book.note(book.change(0, "a"), 0.4, True)
    book.note(book.change(1, "b"), 0.4, True)
    try:
        book.child(0, "ab", "a", "b")
    except ValueError:
        pass
    else:
        raise AssertionError("parents from two islands")
    try:
        book.child(0, "aa", "a", "a")
    except ValueError:
        pass
    else:
        raise AssertionError("one parent twice")
    book.note(book.change(0, "c"), 0.5, True)
    child = book.child(0, "ac", "a", "c")
    assert child.parents == ("a", "c")
    assert child.kind == "child"


def test_a_rejected_reading_is_remembered_and_not_alive(tmp_path):
    path = tmp_path / "islands.json"
    book = Islands(1, 1, path)
    book.note(book.change(0, "a"), 0.2, False)
    assert book.alive[0] == []
    assert book.memory == [("a", 0.2)]
    again = Islands(1, 1, path)
    assert again.memory == [("a", 0.2)]
    assert again.alive[0] == []


def test_a_full_island_replaces_its_worst_only_after_a_keep(tmp_path):
    book = Islands(1, 1, tmp_path / "islands.json")
    book.note(book.change(0, "a"), 0.2, True)
    book.note(book.change(0, "b"), 0.1, True)
    assert [item.name for item, _ in book.alive[0]] == ["a"]
    assert ("b", 0.1) in book.memory
    book.note(book.change(0, "c"), 0.4, True)
    assert [item.name for item, _ in book.alive[0]] == ["c"]
