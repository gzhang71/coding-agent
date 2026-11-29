"""Prices and discounts. Money is always a Decimal rounded to cents."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")
ZERO = Decimal("0.00")


def to_cents(amount: Decimal) -> Decimal:
    """Round an amount to cents, half-up.

    Args:
        amount: Any Decimal amount.

    Returns:
        The amount rounded to two decimal places.
    """
    return amount.quantize(CENT, rounding=ROUND_HALF_UP)


def apply_discount(price: Decimal, percent: int) -> Decimal:
    """Return the price after a percentage discount.

    Args:
        price: Original price.
        percent: Discount in percent, 0-100.

    Returns:
        The discounted price, rounded to cents.

    Raises:
        ValueError: If percent is outside 0-100 or price is negative.
    """
    if price < 0:
        raise ValueError("price must not be negative")
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return to_cents(price - price * percent / 100)


def allocate(amount: Decimal, weights: list[Decimal]) -> list[Decimal]:
    """Split an amount of money across weights, to the cent, without losing or inventing cents.

    Each share is proportional to its weight, rounded down to cents; the cents left over go one
    at a time to the shares with the largest remainders (earlier shares win ties).

    Args:
        amount: The amount to split, in cents (non-negative).
        weights: Non-negative weights, at least one of them positive.

    Returns:
        One share per weight; the shares add up to exactly `amount`.

    Raises:
        ValueError: If there are no weights, a weight is negative, or all weights are zero.
    """
    if not weights or any(w < 0 for w in weights):
        raise ValueError("weights must be non-negative and not empty")
    total = sum(weights, Decimal("0"))
    if total == 0:
        raise ValueError("at least one weight must be positive")
    cents = int(to_cents(amount) / CENT)
    exact = [Decimal(cents) * w / total for w in weights]
    shares = [int(x) for x in exact]
    left = cents - sum(shares)
    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - shares[i]), i))
    for i in order[:left]:
        shares[i] += 1
    return [Decimal(s) * CENT for s in shares]
