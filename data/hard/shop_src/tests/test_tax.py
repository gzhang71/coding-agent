from decimal import Decimal

import pytest

from shopcart.tax import rate, shipping_tax, tax_on


def test_rates():
    assert rate("DE", "reduced") == Decimal("7")
    assert rate("FR", "exempt") == Decimal("0")


def test_tax_rounds_half_up():
    assert tax_on(Decimal("10.00"), "US-NY", "standard") == Decimal("0.89")


def test_shipping_tax_only_where_taxable():
    assert shipping_tax(Decimal("9.50"), "DE") == Decimal("1.81")
    assert shipping_tax(Decimal("7.95"), "US-CA") == Decimal("0.00")


def test_unknown_class():
    with pytest.raises(ValueError):
        rate("DE", "luxury")
