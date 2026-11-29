"""Refunds for returned units.

A returned unit is refunded what the customer paid for it: its share of the line's total after
the discount, plus its tax, minus its share of the loyalty points value. When the last units of a
line are returned they get whatever of the line's paid amount is left, so a line never refunds
more or less than was paid for it in total. Shipping (and its tax) is refunded only once every
unit of the order has been returned.
"""

from decimal import Decimal

from shopcart.orders import InvalidTransition, Order, OrderStatus
from shopcart.pricing import ZERO, to_cents


def refund_amount(order: Order, sku: str, qty: int) -> Decimal:
    """What returning `qty` more units of `sku` would refund (not counting shipping).

    Raises:
        ValueError: If the SKU is not in the order, or qty is not positive or more than the
            units not yet returned.
    """
    line = next((ln for ln in order.quote.lines if ln.sku == sku), None)
    if line is None:
        raise ValueError(f"{sku} is not in order {order.order_id}")
    done = order.returned.get(sku, 0)
    if qty < 1 or qty > line.qty - done:
        raise ValueError(f"can't return {qty} x {sku}: {line.qty - done} left")
    per_unit = to_cents(line.paid / line.qty)
    if done + qty == line.qty:
        return line.paid - per_unit * done
    return per_unit * qty


def refund(order: Order, items: dict[str, int]) -> Decimal:
    """Refund returned units; returns the money refunded (shipping included on the last return).

    Raises:
        InvalidTransition: Unless the order is paid or shipped.
        ValueError: As for `refund_amount` (nothing is refunded then).
    """
    if order.status not in (OrderStatus.PAID, OrderStatus.SHIPPED):
        raise InvalidTransition(f"order {order.order_id} is {order.status.value}")
    amounts = {sku: refund_amount(order, sku, qty) for sku, qty in items.items()}
    amount = sum(amounts.values(), ZERO)
    for sku, qty in items.items():
        order.returned[sku] = order.returned.get(sku, 0) + qty
    if all(order.returned.get(sku, 0) == qty for sku, qty in order.units.items()):
        amount += order.quote.shipping + order.quote.shipping_tax
        order.status = OrderStatus.REFUNDED
    order.refunded += amount
    return amount
