"""Generate data/review_bench/demo_shop.jsonl: seeded PRs against gzhang71/repo-fix-demo-shop.

Buggy PRs add a plausible feature whose own test misses the bug; clean PRs are small, tested and
correct (plus one docs-only change). Bugs are located by a snippet of the buggy line ("match").
"""
import json
from pathlib import Path

REPO = "https://github.com/gzhang71/repo-fix-demo-shop.git"
BASE = "c8003ecc58e6cd0175045b9de71027761200b535"
STATS_END = '    return [sku for sku, _ in sorted(quantities.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]\n'
STATS_T_IMPORT = "from shopcart.stats import average_order_value, top_skus\n"
STATS_T_END = '    assert top_skus({"a": 1, "b": 5, "c": 5, "d": 2}, n=2) == ["b", "c"]\n'
INV_ANCHOR = "    def available(self, sku: str) -> int:\n"
INV_T_END = '        inv.remove("mug", 2)\n    assert inv.available("mug") == 1\n'
PRICING_END = "    return to_cents(price - price * percent / 10)\n"
PRICING_T_IMPORT = "from shopcart.pricing import apply_discount, to_cents\n"
PRICING_T_END = '        apply_discount(Decimal("10"), 120)\n'
CART_END = '        return to_cents(sum((i.total for i in self.items), Decimal("0")))\n'
CART_T_END = '    assert cart.subtotal() == Decimal("32.00")\n'
COUP_END = "    return today < coupon.expires\n"
COUP_T_IMPORT = "from shopcart.coupons import Coupon, is_valid\n"
COUP_T_END = "    assert not is_valid(Coupon(\"SAVE10\", 10, date(2026, 12, 31)), date(2027, 1, 1))\n"
PAGE_END = "    return (total + per_page - 1) // per_page\n"


def e(path, old, new):
    return {"path": path, "old": old, "new": new}


CASES = [
    # ---- buggy -------------------------------------------------------------------------------
    {"id": "stats-median", "kind": "buggy", "title": "stats: add median_order_value",
     "body": "Adds the median next to the average for the sales dashboard.",
     "edits": [e("shopcart/stats.py", STATS_END, STATS_END + '''

def median_order_value(order_totals: list[Decimal]) -> Decimal:
    """Median order total.

    Args:
        order_totals: Totals of the orders in the period; at least one.

    Returns:
        The middle total, rounded to cents; for an even number of orders, the mean of the two
        middle ones.
    """
    ordered = sorted(order_totals)
    return to_cents(ordered[len(ordered) // 2])
'''),
               e("tests/test_stats.py", STATS_T_IMPORT, "from shopcart.stats import average_order_value, median_order_value, top_skus\n"),
               e("tests/test_stats.py", STATS_T_END, STATS_T_END + '''

def test_median_order_value():
    assert median_order_value([Decimal("3"), Decimal("1"), Decimal("2")]) == Decimal("2.00")
''')],
     "bugs": [{"path": "shopcart/stats.py", "match": "ordered[len(ordered) // 2]",
               "what": "even-length lists return the upper middle value instead of the mean of the two middle ones"}]},
    {"id": "inventory-reserve", "kind": "buggy", "title": "inventory: add reserve()",
     "body": "Lets checkout hold stock for an order before payment.",
     "edits": [e("shopcart/inventory.py", INV_ANCHOR, '''    def reserve(self, sku: str, qty: int) -> None:
        """Hold units of a SKU for an order, up to everything in stock.

        Args:
            sku: Product code.
            qty: Units to hold; must be positive.

        Raises:
            ValueError: If qty is not positive.
            OutOfStockError: If fewer than qty units are in stock.
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty >= self.available(sku):
            raise OutOfStockError(sku)
        self._stock[sku] -= qty

''' + INV_ANCHOR),
               e("tests/test_inventory.py", INV_T_END, INV_T_END + '''

def test_reserve():
    inv = Inventory()
    inv.add("mug", 5)
    inv.reserve("mug", 2)
    assert inv.available("mug") == 3
''')],
     "bugs": [{"path": "shopcart/inventory.py", "match": "if qty >= self.available(sku):",
               "what": "reserving exactly the units in stock raises OutOfStockError (>= instead of >)"}]},
    {"id": "pricing-fixed-discount", "kind": "buggy", "title": "pricing: support fixed-amount discounts",
     "body": "Adds apply_fixed_discount for '$5 off' style promotions.",
     "edits": [e("shopcart/pricing.py", PRICING_END, PRICING_END + '''

def apply_fixed_discount(price: Decimal, amount: Decimal) -> Decimal:
    """Return the price after taking a fixed amount off; never below zero.

    Args:
        price: Original price.
        amount: Amount to take off; must not be negative.

    Returns:
        The discounted price, rounded to cents.

    Raises:
        ValueError: If amount is negative.
    """
    if amount < 0:
        raise ValueError("amount must not be negative")
    return to_cents(price - amount)
'''),
               e("tests/test_pricing.py", PRICING_T_IMPORT, "from shopcart.pricing import apply_discount, apply_fixed_discount, to_cents\n"),
               e("tests/test_pricing.py", PRICING_T_END, PRICING_T_END + '''

def test_fixed_discount():
    assert apply_fixed_discount(Decimal("10.00"), Decimal("3.00")) == Decimal("7.00")
''')],
     "bugs": [{"path": "shopcart/pricing.py", "match": "return to_cents(price - amount)",
               "what": "a discount larger than the price gives a negative price; the docstring says never below zero"}]},
    {"id": "cart-remove", "kind": "buggy", "title": "cart: remove all lines for a SKU",
     "body": "Adds Cart.remove(sku) for the 'remove from cart' button.",
     "edits": [e("shopcart/cart.py", CART_END, CART_END + '''
    def remove(self, sku: str) -> None:
        """Remove every line for a SKU from this cart."""
        for item in self.items:
            if item.sku == sku:
                self.items.remove(item)
'''),
               e("tests/test_cart.py", CART_T_END, CART_T_END + '''

def test_remove():
    cart = Cart([])
    cart.add(LineItem("mug", Decimal("8.50")))
    cart.add(LineItem("tee", Decimal("15.00")))
    cart.remove("mug")
    assert [i.sku for i in cart.items] == ["tee"]
''')],
     "bugs": [{"path": "shopcart/cart.py", "match": "self.items.remove(item)",
               "what": "removing from the list while iterating it skips the next line, so adjacent lines for the same SKU survive"}]},
    {"id": "coupons-find", "kind": "buggy", "title": "coupons: look up codes case-insensitively",
     "body": "Customers type codes in any case; adds find_coupon that ignores case.",
     "edits": [e("shopcart/coupons.py", COUP_END, COUP_END + '''

def find_coupon(coupons: list[Coupon], code: str) -> Coupon | None:
    """The coupon with this code, ignoring case, or None if there is none."""
    for coupon in coupons:
        if coupon.code == code.lower():
            return coupon
    return None
'''),
               e("tests/test_coupons.py", COUP_T_IMPORT, "from shopcart.coupons import Coupon, find_coupon, is_valid\n"),
               e("tests/test_coupons.py", COUP_T_END, COUP_T_END + '''

def test_find_coupon_ignores_case():
    coupon = Coupon("save10", 10, date(2026, 12, 31))
    assert find_coupon([coupon], "SAVE10") is coupon
''')],
     "bugs": [{"path": "shopcart/coupons.py", "match": "if coupon.code == code.lower():",
               "what": "only the typed code is lowercased, so coupons stored in uppercase (like SAVE10) are never found"}]},
    # ---- clean -------------------------------------------------------------------------------
    {"id": "pagination-validate-total", "kind": "clean", "title": "pagination: reject a negative total in page_count",
     "body": "page_count(-5) returned 0 silently; raise ValueError like the other arguments.",
     "edits": [e("shopcart/pagination.py", PAGE_END, '    if total < 0:\n        raise ValueError("total must not be negative")\n' + PAGE_END),
               {"path": "tests/test_pagination.py", "content": '''import pytest

from shopcart.pagination import page_count


def test_page_count():
    assert page_count(41, 20) == 3


def test_page_count_rejects_negative_total():
    with pytest.raises(ValueError):
        page_count(-1)
'''}]},
    {"id": "stats-total-units", "kind": "clean", "title": "stats: add total_units",
     "body": "Total units sold, for the dashboard header.",
     "edits": [e("shopcart/stats.py", STATS_END, STATS_END + '''

def total_units(quantities: dict[str, int]) -> int:
    """Total units sold across all SKUs."""
    return sum(quantities.values())
'''),
               e("tests/test_stats.py", STATS_T_IMPORT, "from shopcart.stats import average_order_value, top_skus, total_units\n"),
               e("tests/test_stats.py", STATS_T_END, STATS_T_END + '''

def test_total_units():
    assert total_units({"a": 1, "b": 5}) == 6
    assert total_units({}) == 0
''')]},
    {"id": "readme-usage", "kind": "clean", "title": "docs: add a usage example to the README",
     "body": "Short example of pricing and carts for new contributors.",
     "edits": [e("README.md", "pytest -q\n```\n", '''pytest -q
```

## Example

```python
from decimal import Decimal

from shopcart import Cart, LineItem, to_cents

cart = Cart([])
cart.add(LineItem("mug", Decimal("8.50"), qty=2))
print(cart.subtotal())  # 17.00
print(to_cents(Decimal("1.005")))  # 1.01
```
''')]},
    {"id": "cart-item-count", "kind": "clean", "title": "cart: add item_count()",
     "body": "Number of units in the cart, for the cart badge.",
     "edits": [e("shopcart/cart.py", CART_END, CART_END + '''
    def item_count(self) -> int:
        """Total quantity across all lines in this cart."""
        return sum(i.qty for i in self.items)
'''),
               e("tests/test_cart.py", CART_T_END, CART_T_END + '''

def test_item_count():
    cart = Cart([])
    cart.add(LineItem("mug", Decimal("8.50"), 2))
    cart.add(LineItem("tee", Decimal("15.00")))
    assert cart.item_count() == 3
''')]},
    {"id": "inventory-contains", "kind": "clean", "title": "inventory: support `sku in inventory`",
     "body": "Adds __contains__ so callers can write `if sku in inventory`.",
     "edits": [e("shopcart/inventory.py", INV_ANCHOR, '''    def __contains__(self, sku: str) -> bool:
        """Whether any units of a SKU are in stock."""
        return self.available(sku) > 0

''' + INV_ANCHOR),
               e("tests/test_inventory.py", INV_T_END, INV_T_END + '''

def test_contains():
    inv = Inventory()
    inv.add("mug", 1)
    assert "mug" in inv
    assert "tee" not in inv
''')]},
]

out = Path(__file__).resolve().parents[1] / "data" / "review_bench" / "demo_shop.jsonl"
out.write_text("".join(json.dumps({"repo": REPO, "base_sha": BASE, **c}) + "\n" for c in CASES))
print(f"wrote {len(CASES)} cases to {out}")
