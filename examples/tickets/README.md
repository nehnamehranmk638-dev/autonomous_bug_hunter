# Ticket counter

Children under five ride free. Everyone else pays two coins. Groups of ten or more qualify for a discount.

There is one deliberate mistake. A group of exactly ten misses the discount. The existing tests cover a group of twelve, so they miss this case. The birthday test catches a separate change from `age < 5` to `age <= 5`.
