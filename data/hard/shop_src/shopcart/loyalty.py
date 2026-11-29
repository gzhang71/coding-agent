"""Loyalty points: earned on paid orders, redeemed at checkout.

Customers earn one point per whole currency unit of merchandise (after discounts, not counting
shipping or tax). A point is worth one cent when redeemed, and points can pay for at most half of
the discounted merchandise.
"""

from decimal import Decimal

from shopcart.pricing import CENT, to_cents

POINT_VALUE = CENT
MAX_SHARE = Decimal("0.5")


def points_earned(merchandise: Decimal) -> int:
    """Points earned on an order's merchandise (whole units only)."""
    if merchandise <= 0:
        return 0
    return int(merchandise)


def redeemable_value(points: int, merchandise: Decimal) -> Decimal:
    """How much `points` can take off an order: their value, capped at half the merchandise.

    Raises:
        ValueError: If points is negative.
    """
    if points < 0:
        raise ValueError("points must not be negative")
    cap = to_cents(merchandise * MAX_SHARE)
    return min(to_cents(points * POINT_VALUE), cap)


def points_for(value: Decimal) -> int:
    """Points needed to pay `value`."""
    return int(to_cents(value) / POINT_VALUE)


class LoyaltyAccount:
    """A customer's point balance."""

    def __init__(self, balance: int = 0) -> None:
        if balance < 0:
            raise ValueError("balance must not be negative")
        self.balance = balance

    def earn(self, merchandise: Decimal) -> int:
        """Credit the points for a paid order; returns the points added."""
        pts = points_earned(merchandise)
        self.balance += pts
        return pts

    def redeem(self, points: int) -> None:
        """Spend points.

        Raises:
            ValueError: If points is negative or more than the balance.
        """
        if points < 0 or points > self.balance:
            raise ValueError("not enough points")
        self.balance -= points
