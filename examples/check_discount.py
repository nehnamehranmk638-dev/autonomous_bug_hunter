"""A proposed check for the missing ten-person discount."""

from tickets import group_discount


def test_group_of_ten() -> None:
    assert group_discount(10) is True
