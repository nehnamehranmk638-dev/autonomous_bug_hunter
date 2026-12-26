from tickets import rides_free


def test_child() -> None:
    assert rides_free(4)


def test_fifth_birthday() -> None:
    assert not rides_free(5)
