"""Coupon codes and the coupon book."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


class CouponError(Exception):
    """Raised when a coupon can't be used (unknown, expired, used up, or below its minimum)."""


@dataclass(frozen=True)
class Coupon:
    """A percentage discount code, usable up to and including its expiry date.

    Attributes:
        code: The code customers type; codes are case-insensitive.
        percent: Discount in percent, 1-100.
        expires: Last day the coupon can be used.
        min_order: Smallest subtotal the coupon applies to.
        max_uses: How many times the coupon can be redeemed in total; None for no limit.
    """

    code: str
    percent: int
    expires: date
    min_order: Decimal = Decimal("0")
    max_uses: int | None = None


def is_valid(coupon: Coupon, today: date) -> bool:
    """Whether a coupon can be used on a given day (on or before its expiry date)."""
    return today <= coupon.expires


class CouponBook:
    """The shop's coupons and how often each has been redeemed."""

    def __init__(self) -> None:
        self._coupons: dict[str, Coupon] = {}
        self._uses: dict[str, int] = {}

    def register(self, coupon: Coupon) -> None:
        """Add a coupon.

        Raises:
            ValueError: If a coupon with the same code (ignoring case) exists, or percent is
                outside 1-100.
        """
        key = coupon.code.upper()
        if key in self._coupons:
            raise ValueError(f"duplicate coupon code: {coupon.code}")
        if not 1 <= coupon.percent <= 100:
            raise ValueError("percent must be between 1 and 100")
        self._coupons[key] = coupon
        self._uses[key] = 0

    def find(self, code: str) -> Coupon:
        """The coupon for a code, ignoring case and surrounding spaces.

        Raises:
            CouponError: If there is no such coupon.
        """
        try:
            return self._coupons[code.strip().upper()]
        except KeyError:
            raise CouponError(f"unknown coupon: {code}") from None

    def uses(self, code: str) -> int:
        """How many times a coupon has been redeemed."""
        return self._uses[self.find(code).code.upper()]

    def check(self, code: str, subtotal: Decimal, today: date) -> Coupon:
        """The coupon, if it can be applied to an order today; raises otherwise.

        Raises:
            CouponError: If the coupon is unknown, expired, used up, or the subtotal is below
                its minimum.
        """
        coupon = self.find(code)
        if not is_valid(coupon, today):
            raise CouponError(f"coupon {coupon.code} expired on {coupon.expires}")
        if coupon.max_uses is not None and self._uses[coupon.code.upper()] >= coupon.max_uses:
            raise CouponError(f"coupon {coupon.code} has been used up")
        if subtotal < coupon.min_order:
            raise CouponError(f"coupon {coupon.code} needs an order of at least {coupon.min_order}")
        return coupon

    def redeem(self, code: str, subtotal: Decimal, today: date) -> Coupon:
        """Check a coupon and count one use of it.

        Raises:
            CouponError: As for `check`; nothing is counted then.
        """
        coupon = self.check(code, subtotal, today)
        self._uses[coupon.code.upper()] += 1
        return coupon
