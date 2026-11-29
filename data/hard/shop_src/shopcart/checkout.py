"""Checkout quotes: the order total with discounts, shipping, tax and loyalty points.

See "How a checkout total is built" in the README for the order of the steps.
"""

from dataclasses import dataclass
from decimal import Decimal

from shopcart import loyalty, shipping, tax
from shopcart.cart import Cart
from shopcart.coupons import Coupon
from shopcart.pricing import ZERO, allocate, apply_discount


@dataclass(frozen=True)
class QuoteLine:
    """One cart line in a quote.

    Attributes:
        sku: Product code.
        qty: Units.
        total: Line total before the discount.
        discount: This line's share of the order discount.
        tax: Tax on the discounted line.
        points: This line's share of the loyalty points value redeemed.
    """

    sku: str
    qty: int
    total: Decimal
    discount: Decimal
    tax: Decimal
    points: Decimal

    @property
    def paid(self) -> Decimal:
        """What the customer paid in money for this line."""
        return self.total - self.discount + self.tax - self.points


@dataclass(frozen=True)
class Quote:
    """The breakdown of an order total."""

    region: str
    lines: tuple[QuoteLine, ...]
    subtotal: Decimal
    discount: Decimal
    shipping: Decimal
    shipping_tax: Decimal
    tax: Decimal
    points_value: Decimal
    total: Decimal

    @property
    def merchandise(self) -> Decimal:
        """Subtotal after the discount."""
        return self.subtotal - self.discount


def quote(cart: Cart, region: str, coupon: Coupon | None = None, points: int = 0) -> Quote:
    """Price an order.

    Args:
        cart: The cart; must not be empty.
        region: Destination region (shipping and tax depend on it).
        coupon: A coupon already checked against the coupon book, or None.
        points: Loyalty points the customer wants to redeem (only as many as needed are used).

    Returns:
        The quote. `tax` includes `shipping_tax`.

    Raises:
        ValueError: If the cart is empty, the region is not shipped to, or points is negative.
    """
    if cart.is_empty():
        raise ValueError("cart is empty")
    lines = cart.lines
    subtotal = cart.subtotal()
    discount = subtotal - apply_discount(subtotal, coupon.percent) if coupon else ZERO
    totals = [line.total for line in lines]
    shares = allocate(discount, totals) if discount else [ZERO] * len(lines)
    discounted = [t - s for t, s in zip(totals, shares, strict=True)]
    merchandise = subtotal - discount

    ship = shipping.cost(cart.weight_g(), region, merchandise)
    line_tax = [
        tax.tax_on(d, region, line.product.tax_class)
        for d, line in zip(discounted, lines, strict=True)
    ]
    ship_tax = tax.shipping_tax(ship, region)
    all_tax = sum(line_tax, ZERO) + ship_tax

    points_value = loyalty.redeemable_value(points, merchandise)
    if points_value and merchandise:
        point_shares = allocate(points_value, discounted)
    else:
        point_shares = [ZERO] * len(lines)

    qlines = tuple(
        QuoteLine(line.sku, line.qty, t, s, lt, ps)
        for line, t, s, lt, ps in zip(lines, totals, shares, line_tax, point_shares, strict=True)
    )
    total = merchandise + ship + all_tax - points_value
    return Quote(region, qlines, subtotal, discount, ship, ship_tax, all_tax, points_value, total)
