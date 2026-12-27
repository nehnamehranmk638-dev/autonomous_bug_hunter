"""Twenty small park rules for checking the evaluation pipeline."""


def below_height_limit(height: int, limit: int) -> bool:
    """The rider is strictly shorter than the height limit."""
    return height < limit


def within_capacity(guests: int, capacity: int) -> bool:
    """The number of guests is at most the capacity."""
    return guests <= capacity


def before_closing(hour: int, closing: int) -> bool:
    """Entry is allowed strictly before closing time."""
    return hour < closing


def eligible_for_ride(minimum: int, age: int) -> bool:
    """Riders must meet or exceed the minimum age."""
    return minimum <= age


def needs_refill(level: int, threshold: int) -> bool:
    """Refill only when the water level falls below the threshold."""
    return level < threshold


def can_afford(cost: int, balance: int) -> bool:
    """The balance covers the cost, including an exact match."""
    return cost <= balance


def sold_out(remaining: int, requested: int) -> bool:
    """There are fewer seats left than requested."""
    return remaining < requested


def on_time(arrival: int, deadline: int) -> bool:
    """Arriving exactly at the deadline counts as on time."""
    return arrival <= deadline


def under_budget(spent: int, budget: int) -> bool:
    """Spending must be strictly less than the budget."""
    return spent < budget


def earned_reward(required: int, points: int) -> bool:
    """The customer has at least the required points."""
    return required <= points


def requires_coat(temperature: int, cutoff: int) -> bool:
    """A coat is needed only below the cutoff."""
    return temperature < cutoff


def bag_fits(weight: int, maximum: int) -> bool:
    """Bags at or below the maximum weight are allowed."""
    return weight <= maximum


def has_spare_seat(occupied: int, seats: int) -> bool:
    """At least one seat is unoccupied."""
    return occupied < seats


def ready_to_open(required: int, staff: int) -> bool:
    """At least the required number of staff are present."""
    return required <= staff


def needs_change(price: int, paid: int) -> bool:
    """Change is needed when the customer overpaid."""
    return price < paid


def finished_queue(position: int, last_served: int) -> bool:
    """Customers up to and including the last served are done."""
    return position <= last_served


def early_bird(day: int, start_day: int) -> bool:
    """Only days strictly before the start qualify."""
    return day < start_day


def valid_pass(today: int, expiry: int) -> bool:
    """A pass is valid through its expiration day."""
    return today <= expiry


def needs_top_up(credit: int, fare: int) -> bool:
    """Credit is strictly below the required fare."""
    return credit < fare


def enough_stock(requested: int, available: int) -> bool:
    """Stock covers the full request, including an exact match."""
    return requested <= available
