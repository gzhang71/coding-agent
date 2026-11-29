from datetime import date
from decimal import Decimal

from shopcart.cart import Cart
from shopcart.catalog import Product
from shopcart.checkout import quote
from shopcart.coupons import Coupon
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _catalog():
    cat = make_catalog()
    cat.add(Product("gc50", "Gift Card 50", Decimal("50.00"), tax_class="exempt", gift_card=True))
    return cat


def _cart(*items):
    cart = Cart(_catalog())
    for sku in items:
        cart.add(sku)
    return cart


def test_coupon_skips_gift_cards():
    q = quote(_cart("kettle", "gc50"), "US-OR", Coupon("TEN", 10, END))
    assert q.discount == Decimal("5.00")
    assert [ln.discount for ln in q.lines] == [Decimal("5.00"), Decimal("0.00")]


def test_restricted_coupon_naming_a_gift_card():
    q = quote(_cart("kettle", "gc50"), "US-OR", Coupon("GC", 20, END, skus=frozenset({"gc50"})))
    assert q.discount == Decimal("0.00")


def test_gift_cards_do_not_reach_free_shipping():
    q = quote(_cart("kettle", "gc50"), "US-CA")
    assert q.subtotal == Decimal("99.99")
    assert q.shipping == Decimal("7.95")


def test_points_cap_and_split_exclude_gift_cards():
    q = quote(_cart("kettle", "gc50"), "US-OR", points=10000)
    assert q.points_value == Decimal("25.00")  # half of 49.99, rounded half-up
    assert [ln.points for ln in q.lines] == [Decimal("25.00"), Decimal("0.00")]


def test_only_gift_cards_redeem_nothing():
    q = quote(_cart("gc50"), "US-OR", points=500)
    assert q.points_value == Decimal("0.00")
    assert q.total == Decimal("50.00")
