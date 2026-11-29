from datetime import date

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory, OutOfStockError
from shopcart.orders import InvalidTransition, OrderStatus, place_order

DAY = date(2026, 6, 1)


def _setup(catalog):
    inv = Inventory()
    inv.add("mug", 10)
    inv.add("tee", 10)
    cart = Cart(catalog)
    cart.add("mug", 2)
    cart.add("tee", 1)
    return inv, quote(cart, "US-CA")


def test_place_reserves_stock(catalog):
    inv, q = _setup(catalog)
    order = place_order("o1", q, inv, DAY)
    assert order.status is OrderStatus.PENDING
    assert inv.available("mug") == 8


def test_pay_and_ship(catalog):
    inv, q = _setup(catalog)
    order = place_order("o1", q, inv, DAY)
    order.pay()
    order.ship(inv)
    assert order.status is OrderStatus.SHIPPED
    assert inv.on_hand("mug") == 8 and inv.reserved("mug") == 0


def test_cancel_releases_stock(catalog):
    inv, q = _setup(catalog)
    order = place_order("o1", q, inv, DAY)
    order.cancel(inv)
    assert order.status is OrderStatus.CANCELLED
    assert inv.available("mug") == 10


def test_cannot_cancel_after_shipping(catalog):
    inv, q = _setup(catalog)
    order = place_order("o1", q, inv, DAY)
    order.pay()
    order.ship(inv)
    with pytest.raises(InvalidTransition):
        order.cancel(inv)


def test_out_of_stock_reserves_nothing(catalog):
    inv = Inventory()
    inv.add("mug", 1)
    cart = Cart(catalog)
    cart.add("mug", 2)
    with pytest.raises(OutOfStockError):
        place_order("o1", quote(cart, "US-CA"), inv, DAY)
    assert inv.reserved("mug") == 0
