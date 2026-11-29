from decimal import Decimal

import pytest

from shopcart.pricing import allocate, apply_discount, to_cents


def test_to_cents_rounds_half_up():
    assert to_cents(Decimal("1.005")) == Decimal("1.01")


def test_no_discount():
    assert apply_discount(Decimal("19.99"), 0) == Decimal("19.99")


def test_ten_percent_discount():
    assert apply_discount(Decimal("50.00"), 10) == Decimal("45.00")


def test_rejects_bad_percent():
    with pytest.raises(ValueError):
        apply_discount(Decimal("10"), 120)


def test_allocate_keeps_every_cent():
    shares = allocate(Decimal("10.00"), [Decimal("1"), Decimal("1"), Decimal("1")])
    assert shares == [Decimal("3.34"), Decimal("3.33"), Decimal("3.33")]
    assert sum(shares) == Decimal("10.00")


def test_allocate_proportional():
    assert allocate(Decimal("6.00"), [Decimal("10"), Decimal("20")]) == [
        Decimal("2.00"),
        Decimal("4.00"),
    ]


def test_allocate_rejects_zero_weights():
    with pytest.raises(ValueError):
        allocate(Decimal("1.00"), [Decimal("0"), Decimal("0")])
