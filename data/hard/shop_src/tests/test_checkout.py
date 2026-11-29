from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon

TEN = Coupon("TEN", 10, date(2026, 12, 31))


def test_quote_eu_with_coupon(catalog):
    cart = Cart(catalog)
    cart.add("mug", 2)
    cart.add("book")
    q = quote(cart, "DE", TEN)
    assert q.subtotal == Decimal("41.00")
    assert q.discount == Decimal("4.10")
    assert [ln.discount for ln in q.lines] == [Decimal("1.70"), Decimal("2.40")]
    assert q.shipping == Decimal("14.50")
    assert q.shipping_tax == Decimal("2.76")
    assert q.tax == Decimal("7.18")
    assert q.total == Decimal("58.58")


def test_domestic_free_shipping(catalog):
    cart = Cart(catalog)
    cart.add("kettle", 2)
    q = quote(cart, "US-CA")
    assert q.shipping == Decimal("0.00")
    assert q.tax == Decimal("7.25")
    assert q.total == Decimal("107.23")


def test_points_capped_at_half(catalog):
    cart = Cart(catalog)
    cart.add("tee", 2)
    q = quote(cart, "US-OR", points=2000)
    assert q.points_value == Decimal("15.00")
    assert q.total == Decimal("19.95")


def test_empty_cart(catalog):
    with pytest.raises(ValueError):
        quote(Cart(catalog), "DE")
