from datetime import date

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory, OutOfStockError
from shopcart.loyalty import LoyaltyAccount
from shopcart.orders import place_order
from shopcart.refunds import refund
from tests.conftest import make_catalog

DAY = date(2026, 6, 1)


def _setup(points=0, stock=10):
    inv = Inventory()
    inv.add("tee", stock)
    inv.add("book", stock)
    cart = Cart(make_catalog())
    cart.add("tee", 2)  # 30.00
    cart.add("book")  # 24.00
    return inv, quote(cart, "US-OR", points=points)


def test_pay_credits_points_for_money_paid():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=1000)
    order = place_order("o1", q, inv, DAY, account=acct)
    assert acct.balance == 0
    order.pay()
    assert order.points_credited == 44  # 54.00 - 10.00
    assert acct.balance == 44


def test_not_enough_points_reserves_nothing():
    acct = LoyaltyAccount(100)
    inv, q = _setup(points=1000)
    with pytest.raises(ValueError):
        place_order("o1", q, inv, DAY, account=acct)
    assert inv.reserved("tee") == 0 and acct.balance == 100


def test_out_of_stock_takes_no_points():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=1000, stock=1)
    with pytest.raises(OutOfStockError):
        place_order("o1", q, inv, DAY, account=acct)
    assert acct.balance == 1000


def test_cancel_pending_gives_points_back():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.cancel(inv)
    assert acct.balance == 1000


def test_cancel_paid_gives_back_then_takes_back():
    acct = LoyaltyAccount(500)
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()  # +49
    acct.redeem(20)  # spent elsewhere
    order.cancel(inv)
    assert acct.balance == 500 - 20


def test_never_below_zero():
    acct = LoyaltyAccount(0)
    inv, q = _setup()
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()
    acct.redeem(acct.balance)
    order.cancel(inv)
    assert acct.balance == 0


def test_full_refund_settles_points_partial_does_not():
    acct = LoyaltyAccount(300)
    inv, q = _setup(points=300)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()
    assert acct.balance == 51
    refund(order, {"tee": 2})
    assert acct.balance == 51
    refund(order, {"book": 1})
    assert acct.balance == 300


def test_orders_without_account_unchanged():
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY)
    order.pay()
    assert order.points_credited == 0
