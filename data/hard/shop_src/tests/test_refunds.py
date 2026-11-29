from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon
from shopcart.inventory import Inventory
from shopcart.orders import OrderStatus, place_order
from shopcart.refunds import refund

DAY = date(2026, 6, 1)


def _paid_order(catalog):
    inv = Inventory()
    inv.add("mug", 5)
    inv.add("book", 5)
    cart = Cart(catalog)
    cart.add("mug", 2)
    cart.add("book")
    order = place_order("o1", quote(cart, "DE", Coupon("TEN", 10, date(2026, 12, 31))), inv, DAY)
    order.pay()
    return order


def test_partial_refunds_add_up_to_the_total(catalog):
    order = _paid_order(catalog)
    assert refund(order, {"mug": 1}) == Decimal("9.11")
    assert refund(order, {"mug": 1}) == Decimal("9.10")
    assert order.status is OrderStatus.PAID
    last = refund(order, {"book": 1})
    assert last == Decimal("40.37")
    assert order.status is OrderStatus.REFUNDED
    assert order.refunded == order.total == Decimal("58.58")


def test_cannot_return_more_than_bought(catalog):
    order = _paid_order(catalog)
    with pytest.raises(ValueError):
        refund(order, {"mug": 3})
