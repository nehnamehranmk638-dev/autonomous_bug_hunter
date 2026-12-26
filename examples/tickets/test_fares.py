from tickets import fare, group_discount


def test_adult() -> None:
    assert fare(30) == 2


def test_large_group() -> None:
    assert group_discount(12)
