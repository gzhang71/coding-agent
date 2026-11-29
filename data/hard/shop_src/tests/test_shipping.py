from decimal import Decimal

import pytest

from shopcart.shipping import cost, rate


def test_brackets():
    assert rate(500, "US-CA") == Decimal("4.95")
    assert rate(501, "US-CA") == Decimal("7.95")
    assert rate(5000, "DE") == Decimal("24.00")


def test_started_kilograms_over_the_top_bracket():
    assert rate(5001, "US-CA") == Decimal("14.95")
    assert rate(7000, "JP") == Decimal("51.00")


def test_nothing_to_ship():
    assert rate(0, "FR") == Decimal("0.00")


def test_free_shipping_domestic_only():
    assert cost(1000, "US-NY", Decimal("75.00")) == Decimal("0.00")
    assert cost(1000, "US-NY", Decimal("74.99")) == Decimal("7.95")
    assert cost(1000, "DE", Decimal("500.00")) == Decimal("14.50")


def test_unknown_region():
    with pytest.raises(ValueError):
        rate(100, "XX")
