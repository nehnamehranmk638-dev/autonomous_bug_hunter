import park


def test_below_height_limit() -> None:
    assert park.below_height_limit(5, 5) is False


def test_within_capacity() -> None:
    assert park.within_capacity(5, 5) is True


def test_before_closing() -> None:
    assert park.before_closing(5, 5) is False


def test_eligible_for_ride() -> None:
    assert park.eligible_for_ride(5, 5) is True


def test_needs_refill() -> None:
    assert park.needs_refill(5, 5) is False


def test_can_afford() -> None:
    assert park.can_afford(5, 5) is True


def test_sold_out() -> None:
    assert park.sold_out(5, 5) is False


def test_on_time() -> None:
    assert park.on_time(5, 5) is True


def test_under_budget() -> None:
    assert park.under_budget(5, 5) is False


def test_earned_reward() -> None:
    assert park.earned_reward(5, 5) is True


def test_requires_coat() -> None:
    assert park.requires_coat(5, 5) is False


def test_bag_fits() -> None:
    assert park.bag_fits(5, 5) is True


def test_has_spare_seat() -> None:
    assert park.has_spare_seat(5, 5) is False


def test_ready_to_open() -> None:
    assert park.ready_to_open(5, 5) is True


def test_needs_change() -> None:
    assert park.needs_change(5, 5) is False


def test_finished_queue() -> None:
    assert park.finished_queue(5, 5) is True


def test_early_bird() -> None:
    assert park.early_bird(5, 5) is False


def test_valid_pass() -> None:
    assert park.valid_pass(5, 5) is True


def test_needs_top_up() -> None:
    assert park.needs_top_up(5, 5) is False


def test_enough_stock() -> None:
    assert park.enough_stock(5, 5) is True
