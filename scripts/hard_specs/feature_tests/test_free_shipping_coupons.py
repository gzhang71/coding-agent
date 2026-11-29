from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon, CouponBook
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _cart():
    cart = Cart(make_catalog())
    cart.add("mug", 2)
    cart.add("book")
    return cart


def test_free_shipping_in_the_eu():
    q = quote(_cart(), "DE", Coupon("SHIP", 0, END, free_shipping=True))
    assert q.discount == Decimal("0.00")
    assert q.shipping == Decimal("0.00")
    assert q.shipping_tax == Decimal("0.00")
    assert q.total == Decimal("41.00") + q.tax


def test_free_shipping_with_a_percentage():
    q = quote(_cart(), "JP", Coupon("SHIP10", 10, END, free_shipping=True))
    assert q.discount == Decimal("4.10")
    assert q.shipping == Decimal("0.00")


def test_plain_coupon_still_pays_shipping():
    assert quote(_cart(), "DE", Coupon("TEN", 10, END)).shipping == Decimal("14.50")


def test_book_accepts_zero_percent_only_with_free_shipping():
    book = CouponBook()
    book.register(Coupon("SHIP", 0, END, free_shipping=True))
    with pytest.raises(ValueError):
        book.register(Coupon("ZERO", 0, END))
    with pytest.raises(ValueError):
        book.register(Coupon("TOO-MUCH", 101, END, free_shipping=True))


def test_unknown_region_still_refused():
    with pytest.raises(ValueError):
        quote(_cart(), "XX", Coupon("SHIP", 0, END, free_shipping=True))
