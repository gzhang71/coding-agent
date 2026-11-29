"""Sales tax / VAT rates per region and tax class."""

from decimal import Decimal

from shopcart.pricing import to_cents

# Percent, per region and tax class. "exempt" is always zero.
RATES = {
    "US-CA": {"standard": Decimal("7.25"), "reduced": Decimal("0")},
    "US-NY": {"standard": Decimal("8.875"), "reduced": Decimal("4")},
    "US-OR": {"standard": Decimal("0"), "reduced": Decimal("0")},
    "DE": {"standard": Decimal("19"), "reduced": Decimal("7")},
    "FR": {"standard": Decimal("20"), "reduced": Decimal("5.5")},
    "JP": {"standard": Decimal("10"), "reduced": Decimal("8")},
}
TAX_CLASSES = ("standard", "reduced", "exempt")

# Regions that charge tax on shipping (at the standard rate).
TAXABLE_SHIPPING = frozenset({"US-NY", "DE", "FR"})


def rate(region: str, tax_class: str) -> Decimal:
    """Tax rate in percent.

    Raises:
        ValueError: For an unknown region or tax class.
    """
    if tax_class not in TAX_CLASSES:
        raise ValueError(f"unknown tax class: {tax_class}")
    if region not in RATES:
        raise ValueError(f"no tax rates for region {region}")
    if tax_class == "exempt":
        return Decimal("0")
    return RATES[region][tax_class]


def tax_on(amount: Decimal, region: str, tax_class: str) -> Decimal:
    """Tax on an amount, rounded to cents half-up."""
    return to_cents(amount * rate(region, tax_class) / 100)


def shipping_tax(shipping: Decimal, region: str) -> Decimal:
    """Tax on the shipping charge: the standard rate in TAXABLE_SHIPPING regions, else zero."""
    if region not in TAXABLE_SHIPPING:
        return to_cents(Decimal("0"))
    return tax_on(shipping, region, "standard")
