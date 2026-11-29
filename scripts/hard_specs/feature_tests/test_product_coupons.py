from datetime import date
from decimal import Decimal

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _cart():
    cart = Cart(make_catalog())
    cart.add("mug", 2)  # 17.00
    cart.add("book")  # 24.00
    cart.add("tee")  # 15.00
    return cart


def test_discount_only_on_named_products():
    q = quote(_cart(), "US-OR", Coupon("BOOKS", 50, END, skus=frozenset({"book"})))
    assert q.discount == Decimal("12.00")
    assert [ln.discount for ln in q.lines] == [Decimal("0.00"), Decimal("12.00"), Decimal("0.00")]


def test_split_across_named_products_by_total():
    q = quote(_cart(), "US-OR", Coupon("TWO", 25, END, skus=frozenset({"mug", "tee"})))
    assert q.discount == Decimal("8.00")
    assert [ln.discount for ln in q.lines] == [Decimal("4.25"), Decimal("0.00"), Decimal("3.75")]


def test_rounding_on_the_named_lines_total():
    cart = Cart(make_catalog())
    cart.add("kettle")
    cart.add("tee")
    q = quote(cart, "US-OR", Coupon("K", 15, END, skus=frozenset({"kettle"})))
    assert q.discount == Decimal("7.50")  # 49.99 - 42.49


def test_no_matching_line_no_discount():
    q = quote(_cart(), "US-OR", Coupon("NONE", 30, END, skus=frozenset({"kettle"})))
    assert q.discount == Decimal("0.00")
    assert q.merchandise == q.subtotal


def test_whole_cart_coupon_unchanged():
    q = quote(_cart(), "US-OR", Coupon("TEN", 10, END))
    assert q.discount == Decimal("5.60")
