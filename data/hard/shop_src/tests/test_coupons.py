from datetime import date
from decimal import Decimal

import pytest

from shopcart.coupons import Coupon, CouponBook, CouponError, is_valid

DAY = date(2026, 6, 1)


def test_valid_on_expiry_day():
    assert is_valid(Coupon("SAVE10", 10, date(2026, 12, 31)), date(2026, 12, 31))
    assert not is_valid(Coupon("SAVE10", 10, date(2026, 12, 31)), date(2027, 1, 1))


def test_find_ignores_case_and_spaces():
    book = CouponBook()
    book.register(Coupon("Save10", 10, date(2026, 12, 31)))
    assert book.find("  save10 ").code == "Save10"


def test_max_uses():
    book = CouponBook()
    book.register(Coupon("ONCE", 5, date(2026, 12, 31), max_uses=1))
    book.redeem("once", Decimal("10"), DAY)
    with pytest.raises(CouponError):
        book.redeem("ONCE", Decimal("10"), DAY)
    assert book.uses("once") == 1


def test_min_order():
    book = CouponBook()
    book.register(Coupon("BIG", 10, date(2026, 12, 31), min_order=Decimal("50")))
    with pytest.raises(CouponError):
        book.check("BIG", Decimal("49.99"), DAY)
    assert book.check("BIG", Decimal("50.00"), DAY).percent == 10


def test_duplicate_code_ignoring_case():
    book = CouponBook()
    book.register(Coupon("A", 5, DAY))
    with pytest.raises(ValueError):
        book.register(Coupon("a", 5, DAY))
