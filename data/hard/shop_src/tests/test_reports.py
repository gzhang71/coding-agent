from datetime import date
from decimal import Decimal

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory
from shopcart.orders import place_order
from shopcart.reports import daily_summary, to_csv, units_by_sku

DAY = date(2026, 6, 1)


def _orders(catalog):
    inv = Inventory()
    inv.add("tee", 20)
    out = []
    for i, n in enumerate([1, 2, 3]):
        cart = Cart(catalog)
        cart.add("tee", n)
        out.append(place_order(f"o{i}", quote(cart, "US-OR"), inv, DAY))
    out[0].pay()
    out[1].pay()
    return out, inv


def test_daily_summary_counts_paid_orders(catalog):
    orders, _ = _orders(catalog)
    s = daily_summary(orders, DAY)
    assert s["orders"] == 2
    assert s["units"] == 3
    assert s["gross"] == Decimal("19.95") + Decimal("34.95")
    assert s["average"] == Decimal("27.45")


def test_empty_day(catalog):
    orders, _ = _orders(catalog)
    assert daily_summary(orders, date(2026, 6, 2))["average"] == Decimal("0.00")


def test_units_by_sku(catalog):
    orders, _ = _orders(catalog)
    assert units_by_sku(orders) == {"tee": 3}


def test_csv():
    text = to_csv(
        [{"sku": "tee", "net": Decimal("5"), "note": "a, b"}], ["sku", "net", "note", "x"]
    )
    assert text == 'sku,net,note,x\ntee,5.00,"a, b",\n'
