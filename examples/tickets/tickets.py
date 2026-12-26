"""A tiny ticket counter with a known mistake in the group discount."""


def rides_free(age: int) -> bool:
    """Children younger than five ride free."""
    return age < 5


def fare(age: int) -> int:
    """Charge two coins per paying passenger."""
    return 0 if rides_free(age) else 2


def group_discount(count: int) -> bool:
    """Give a discount to groups of ten or more."""
    return count > 10
