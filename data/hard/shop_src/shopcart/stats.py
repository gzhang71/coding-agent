"""Order statistics for the sales dashboard."""

from decimal import Decimal

from shopcart.pricing import ZERO, to_cents


def average_order_value(order_totals: list[Decimal]) -> Decimal:
    """Mean order total, rounded to cents; Decimal("0.00") when there are no orders."""
    if not order_totals:
        return ZERO
    return to_cents(sum(order_totals, Decimal("0")) / len(order_totals))


def top_skus(quantities: dict[str, int], n: int = 3) -> list[str]:
    """The n best-selling SKUs, most units first (ties broken by SKU)."""
    return [sku for sku, _ in sorted(quantities.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]
