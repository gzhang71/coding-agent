from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory
from shopcart.orders import InvalidTransition, OrderStatus, place_order
from shopcart.refunds import refund
from shopcart.reports import daily_summary
from tests.conftest import make_catalog

DAY = date(2026, 6, 1)


def _paid():
    inv = Inventory()
    inv.add("mug", 10)
    inv.add("tee", 10)
    cart = Cart(make_catalog())
    cart.add("mug", 3)
    cart.add("tee", 1)
    order = place_order("o1", quote(cart, "US-OR"), inv, DAY)
    order.pay()
    return order, inv


def test_ship_in_two_parts():
    order, inv = _paid()
    order.ship(inv, {"mug": 2})
    assert order.status is OrderStatus.PARTLY_SHIPPED
    assert (inv.on_hand("mug"), inv.reserved("mug")) == (8, 1)
    order.ship(inv)
    assert order.status is OrderStatus.SHIPPED
    assert order.shipped == {"mug": 3, "tee": 1}
    assert (inv.on_hand("mug"), inv.reserved("mug"), inv.on_hand("tee")) == (7, 0, 9)


def test_ship_everything_at_once_unchanged():
    order, inv = _paid()
    order.ship(inv)
    assert order.status is OrderStatus.SHIPPED


@pytest.mark.parametrize("items", [{"mug": 4}, {"kettle": 1}, {"mug": 0}, {"mug": 2, "tee": 2}])
def test_bad_shipments_ship_nothing(items):
    order, inv = _paid()
    with pytest.raises(ValueError):
        order.ship(inv, items)
    assert order.status is OrderStatus.PAID
    assert inv.reserved("mug") == 3 and order.shipped == {}


def test_cannot_ship_unpaid():
    inv = Inventory()
    inv.add("tee", 1)
    cart = Cart(make_catalog())
    cart.add("tee")
    order = place_order("o1", quote(cart, "US-OR"), inv, DAY)
    with pytest.raises(InvalidTransition):
        order.ship(inv)


def test_partly_shipped_cannot_be_cancelled_but_can_be_refunded():
    order, inv = _paid()
    order.ship(inv, {"tee": 1})
    with pytest.raises(InvalidTransition):
        order.cancel(inv)
    assert refund(order, {"tee": 1}) == Decimal("15.00")


def test_report_counts_partly_shipped():
    order, inv = _paid()
    order.ship(inv, {"mug": 1})
    assert daily_summary([order], DAY)["orders"] == 1
