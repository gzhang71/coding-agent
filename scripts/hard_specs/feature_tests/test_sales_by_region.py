from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory
from shopcart.orders import place_order
from shopcart.refunds import refund
from shopcart.reports import sales_by_region, to_csv
from tests.conftest import make_catalog


def _order(inv, oid, region, day, pay=True):
    cart = Cart(make_catalog())
    cart.add("tee")
    o = place_order(oid, quote(cart, region), inv, day)
    if pay:
        o.pay()
    return o


def _orders():
    inv = Inventory()
    inv.add("tee", 50)
    return [
        _order(inv, "a", "US-OR", date(2026, 6, 1)),
        _order(inv, "b", "DE", date(2026, 6, 2)),
        _order(inv, "c", "US-OR", date(2026, 6, 3)),
        _order(inv, "d", "US-OR", date(2026, 6, 4)),  # after the range
        _order(inv, "e", "FR", date(2026, 6, 2), pay=False),  # pending
    ]


def test_rows_per_region_inclusive_range():
    orders = _orders()
    refund(orders[2], {"tee": 1})
    rows = sales_by_region(orders, date(2026, 6, 1), date(2026, 6, 3))
    assert [r["region"] for r in rows] == ["DE", "US-OR"]
    us = rows[1]
    assert us["orders"] == 2
    assert us["gross"] == Decimal("39.90")
    assert us["refunded"] == Decimal("19.95")
    assert us["net"] == Decimal("19.95")


def test_single_day_range_and_empty():
    orders = _orders()
    assert [r["region"] for r in sales_by_region(orders, date(2026, 6, 4), date(2026, 6, 4))] == [
        "US-OR"
    ]
    assert sales_by_region(orders, date(2026, 7, 1), date(2026, 7, 2)) == []


def test_bad_range():
    with pytest.raises(ValueError):
        sales_by_region([], date(2026, 6, 2), date(2026, 6, 1))


def test_exports_as_csv():
    rows = sales_by_region(_orders(), date(2026, 6, 2), date(2026, 6, 2))
    text = to_csv(rows, ["region", "orders", "gross", "refunded", "net"])
    assert text.splitlines()[1].startswith("DE,1,")
