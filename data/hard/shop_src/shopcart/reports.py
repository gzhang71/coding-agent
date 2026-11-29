"""Sales reports for the back office."""

import csv
import io
from collections import Counter
from datetime import date
from decimal import Decimal

from shopcart.orders import Order, OrderStatus
from shopcart.pricing import ZERO, to_cents

COUNTED = (OrderStatus.PAID, OrderStatus.SHIPPED, OrderStatus.REFUNDED)


def daily_summary(orders: list[Order], day: date) -> dict:
    """Totals for the orders placed on `day`.

    Only paid orders count (paid, shipped, or refunded later); pending and cancelled ones don't.

    Returns:
        {"orders": count, "units": units sold, "gross": sum of order totals,
         "refunded": refunds on those orders, "net": gross - refunded,
         "average": gross / orders rounded to cents (0.00 with no orders)}
    """
    counted = [o for o in orders if o.placed_on == day and o.status in COUNTED]
    gross = sum((o.total for o in counted), ZERO)
    refunded = sum((o.refunded for o in counted), ZERO)
    units = sum(sum(o.units.values()) for o in counted)
    average = to_cents(gross / len(counted)) if counted else ZERO
    return {
        "orders": len(counted),
        "units": units,
        "gross": gross,
        "refunded": refunded,
        "net": gross - refunded,
        "average": average,
    }


def units_by_sku(orders: list[Order]) -> dict[str, int]:
    """Units sold per SKU over paid orders, minus units returned."""
    counts: Counter[str] = Counter()
    for o in orders:
        if o.status not in COUNTED:
            continue
        for sku, qty in o.units.items():
            counts[sku] += qty - o.returned.get(sku, 0)
    return {sku: n for sku, n in counts.items() if n}


def to_csv(rows: list[dict], columns: list[str]) -> str:
    """Rows as CSV text with a header line, in the given column order.

    Decimals are written with two decimals; missing values are empty.
    """
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for row in rows:
        w.writerow([_cell(row.get(c)) for c in columns])
    return buf.getvalue()


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return f"{to_cents(value):.2f}"
    return str(value)
