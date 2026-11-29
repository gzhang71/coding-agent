"""Shipping costs: zones, weight brackets and free shipping."""

from decimal import Decimal

from shopcart.pricing import ZERO

REGION_ZONE = {
    "US-CA": "domestic",
    "US-NY": "domestic",
    "US-OR": "domestic",
    "DE": "eu",
    "FR": "eu",
    "JP": "world",
}

# Price per zone for a parcel up to each bracket's weight (grams), lightest first.
BRACKETS = [500, 2000, 5000]
PRICES = {
    "domestic": [Decimal("4.95"), Decimal("7.95"), Decimal("12.95")],
    "eu": [Decimal("9.50"), Decimal("14.50"), Decimal("24.00")],
    "world": [Decimal("14.00"), Decimal("22.00"), Decimal("38.00")],
}
# Above the heaviest bracket: its price plus this much per started kilogram over it.
EXTRA_PER_KG = {"domestic": Decimal("2.00"), "eu": Decimal("4.00"), "world": Decimal("6.50")}

FREE_SHIPPING_THRESHOLD = Decimal("75.00")


def zone(region: str) -> str:
    """The shipping zone of a region.

    Raises:
        ValueError: If the shop doesn't ship to the region.
    """
    try:
        return REGION_ZONE[region]
    except KeyError:
        raise ValueError(f"we don't ship to {region}") from None


def rate(weight_g: int, region: str) -> Decimal:
    """Price of shipping a parcel, before any free-shipping offer.

    Args:
        weight_g: Parcel weight in grams; 0 for an order with nothing to ship.
        region: Destination region.

    Returns:
        The price of the lightest bracket the parcel fits in; above the heaviest bracket, its
        price plus EXTRA_PER_KG for every started kilogram over it. Zero for weight 0.

    Raises:
        ValueError: If weight_g is negative or the region is not shipped to.
    """
    if weight_g < 0:
        raise ValueError("weight must not be negative")
    z = zone(region)
    if weight_g == 0:
        return ZERO
    for limit, price in zip(BRACKETS, PRICES[z], strict=True):
        if weight_g <= limit:
            return price
    over = weight_g - BRACKETS[-1]
    started_kg = -(-over // 1000)
    return PRICES[z][-1] + EXTRA_PER_KG[z] * started_kg


def cost(weight_g: int, region: str, merchandise: Decimal) -> Decimal:
    """Shipping charged for an order.

    Args:
        weight_g: Parcel weight in grams.
        region: Destination region.
        merchandise: The order's subtotal after discounts (before shipping and tax).

    Returns:
        Zero for domestic orders whose merchandise reaches FREE_SHIPPING_THRESHOLD, else `rate`.
    """
    if zone(region) == "domestic" and merchandise >= FREE_SHIPPING_THRESHOLD:
        return ZERO
    return rate(weight_g, region)
