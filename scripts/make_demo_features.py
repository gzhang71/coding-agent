"""Build the demo shop's feature history: hand-written feature tickets for the feature agent's baseline.

    python scripts/make_demo_features.py [--src ~/code/repo-fix-demo-shop] [--dest data/features/demo_shop_repo]
    repo-fix feature-instances data/features/demo_shop_repo --out data/features/demo_shop.jsonl --backend docker

The demo repo's own history has no features (an import and one bug fix), so this copies it at its
release commit and adds one commit per feature, written like a merged PR: a ticket-style message
(title + description, what the web app would get from Linear / Jira), the source change, and a new
test file that is the feature's hidden test. `feature-instances` then mines them like any merged
change. Dates and author are fixed, so the commit hashes (and the instance file) are reproducible.

The features stay clear of the repo's known bugs (the /10 discount, unchecked stock removal, the
shared default cart list, the page offset, the empty average), so a feature's hidden tests measure
the feature, not those bugs. Like the 10 seeded review PRs, they're hand-written: they measure the
agent, they aren't enough to train it.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

RELEASE = "c8003ec"          # shopcart 0.3.0
ENV = {"GIT_AUTHOR_NAME": "Demo Dev", "GIT_AUTHOR_EMAIL": "dev@example.invalid",
       "GIT_COMMITTER_NAME": "Demo Dev", "GIT_COMMITTER_EMAIL": "dev@example.invalid"}

# Each feature: commit message (ticket title, blank line, description), files to append to or create.
FEATURES = [
    {"msg": """coupons: minimum order amount for coupons

Marketing wants coupons that only apply above a basket size ("10% off orders over $50").

- A coupon can carry a minimum order amount; existing coupons have none (zero).
- Add a way to ask whether a coupon can be applied to a cart subtotal on a given day: it must be
  valid that day and the subtotal must be at least the minimum.
- Money stays Decimal.""",
     "append": {"shopcart/coupons.py": '''

@dataclass(frozen=True)
class MinOrderCoupon(Coupon):
    """A coupon that only applies when the order subtotal reaches min_order."""

    min_order: Decimal = Decimal("0")


def can_apply(coupon: Coupon, subtotal: Decimal, today: date) -> bool:
    """Whether a coupon can be applied to an order.

    Args:
        coupon: The coupon (a MinOrderCoupon may require a minimum subtotal).
        subtotal: The order subtotal.
        today: The day of use.

    Returns:
        True if the coupon is valid today and the subtotal meets its minimum.
    """
    minimum = getattr(coupon, "min_order", Decimal("0"))
    return is_valid(coupon, today) and subtotal >= minimum
'''},
     "replace": {"shopcart/coupons.py": [("from datetime import date\n", "from datetime import date\nfrom decimal import Decimal\n")]},
     "tests": {"tests/test_coupon_minimum.py": '''from datetime import date
from decimal import Decimal

from shopcart.coupons import Coupon, MinOrderCoupon, can_apply

DAY = date(2026, 6, 1)
LATER = date(2026, 12, 31)


def test_minimum_met():
    c = MinOrderCoupon("BIG10", 10, LATER, min_order=Decimal("50.00"))
    assert can_apply(c, Decimal("50.00"), DAY)
    assert can_apply(c, Decimal("80.10"), DAY)


def test_minimum_not_met():
    c = MinOrderCoupon("BIG10", 10, LATER, min_order=Decimal("50.00"))
    assert not can_apply(c, Decimal("49.99"), DAY)


def test_plain_coupon_has_no_minimum():
    assert can_apply(Coupon("SAVE5", 5, LATER), Decimal("0.01"), DAY)


def test_expired_coupon_never_applies():
    c = MinOrderCoupon("BIG10", 10, date(2026, 1, 1), min_order=Decimal("10"))
    assert not can_apply(c, Decimal("100"), DAY)
'''}},
    {"msg": """cart: remove a product from the cart

Customers can't take things out of their cart. Add a way to remove a product by SKU: every line
for that SKU goes. Removing a SKU that isn't in the cart is a mistake by the caller and should
raise ValueError (see CONTRIBUTING).""",
     "append": {"shopcart/cart.py": '''
    def remove(self, sku: str) -> None:
        """Remove every line for a SKU.

        Args:
            sku: Product code.

        Raises:
            ValueError: If no line in the cart has that SKU.
        """
        if not any(i.sku == sku for i in self.items):
            raise ValueError(f"{sku} is not in the cart")
        self.items = [i for i in self.items if i.sku != sku]
'''},
     "tests": {"tests/test_cart_remove.py": '''from decimal import Decimal

import pytest

from shopcart.cart import Cart, LineItem


def _cart():
    return Cart([LineItem("mug", Decimal("8.50"), 2), LineItem("tee", Decimal("15.00")), LineItem("mug", Decimal("8.50"))])


def test_remove_drops_every_line_for_the_sku():
    cart = _cart()
    cart.remove("mug")
    assert [i.sku for i in cart.items] == ["tee"]
    assert cart.subtotal() == Decimal("15.00")


def test_remove_unknown_sku_raises():
    cart = _cart()
    with pytest.raises(ValueError):
        cart.remove("hat")
    assert len(cart.items) == 3
'''}},
    {"msg": """cart: show the number of items in the cart

The cart badge in the header needs the number of units in the cart: a line with qty 3 counts as
three. An empty cart has 0 items.""",
     "append": {"shopcart/cart.py": '''
    def item_count(self) -> int:
        """Total units in the cart (a line with qty 3 counts 3)."""
        return sum(i.qty for i in self.items)
'''},
     "tests": {"tests/test_cart_count.py": '''from decimal import Decimal

from shopcart.cart import Cart, LineItem


def test_counts_units_not_lines():
    cart = Cart([LineItem("mug", Decimal("8.50"), 3), LineItem("tee", Decimal("15.00"))])
    assert cart.item_count() == 4


def test_empty_cart():
    assert Cart([]).item_count() == 0
'''}},
    {"msg": """stats: median order value on the dashboard

The average order value is skewed by a few huge orders; the dashboard should also show the median.
Rounded to cents like the other money figures. With an even number of orders it's the mean of the
two middle ones. There's no median of nothing: an empty list is a bad argument.""",
     "append": {"shopcart/stats.py": '''

def median_order_value(order_totals: list[Decimal]) -> Decimal:
    """Median order total, rounded to cents.

    Args:
        order_totals: Totals of the orders in the period.

    Returns:
        The median; with an even count, the mean of the two middle totals.

    Raises:
        ValueError: If there are no orders.
    """
    if not order_totals:
        raise ValueError("no orders")
    s = sorted(order_totals)
    mid = len(s) // 2
    value = s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2
    return to_cents(value)
'''},
     "tests": {"tests/test_stats_median.py": '''from decimal import Decimal

import pytest

from shopcart.stats import median_order_value


def test_odd_count():
    assert median_order_value([Decimal("10"), Decimal("500"), Decimal("20")]) == Decimal("20.00")


def test_even_count_is_mean_of_middle_two():
    assert median_order_value([Decimal("10"), Decimal("21"), Decimal("30"), Decimal("900")]) == Decimal("25.50")


def test_rounds_half_up_to_cents():
    assert median_order_value([Decimal("1.005"), Decimal("1.005")]) == Decimal("1.01")


def test_empty_raises():
    with pytest.raises(ValueError):
        median_order_value([])
'''}},
    {"msg": """pricing: sales tax

Checkout needs to add sales tax to a price. The rate is a percentage that can have decimals
(8.25%), so pass it as a Decimal, not a float. Round the taxed price to cents, half-up, like every
other money figure. A negative price or a negative rate is a bad argument.""",
     "append": {"shopcart/pricing.py": '''

def add_tax(price: Decimal, rate_percent: Decimal) -> Decimal:
    """Return the price with sales tax added.

    Args:
        price: Price before tax.
        rate_percent: Tax rate in percent, e.g. Decimal("8.25").

    Returns:
        The taxed price, rounded to cents half-up.

    Raises:
        ValueError: If price or rate_percent is negative.
    """
    if price < 0 or rate_percent < 0:
        raise ValueError("price and rate must not be negative")
    return to_cents(price + price * rate_percent / 100)
'''},
     "tests": {"tests/test_tax.py": '''from decimal import Decimal

import pytest

from shopcart.pricing import add_tax


def test_whole_percent():
    assert add_tax(Decimal("100.00"), Decimal("7")) == Decimal("107.00")


def test_fractional_rate_rounds_half_up():
    assert add_tax(Decimal("10.00"), Decimal("8.25")) == Decimal("10.83")


def test_zero_rate():
    assert add_tax(Decimal("19.99"), Decimal("0")) == Decimal("19.99")


@pytest.mark.parametrize("price,rate", [(Decimal("-1"), Decimal("5")), (Decimal("10"), Decimal("-5"))])
def test_rejects_negatives(price, rate):
    with pytest.raises(ValueError):
        add_tax(price, rate)
'''}},
    {"msg": """pagination: "Showing 21-40 of 95" label

The product list should say which items are on screen. Add a helper that, given the total number
of items, the page and the page size, returns the first and last item numbers shown (1-based,
inclusive), e.g. page 2 of 20 per page with 95 items -> (21, 40); the last page is short
(page 5 -> (81, 95)). A page outside 1..number of pages is a bad argument; so is an empty list.""",
     "append": {"shopcart/pagination.py": '''

def page_range(total: int, page: int, per_page: int = 20) -> tuple[int, int]:
    """First and last item numbers (1-based, inclusive) shown on a page.

    Args:
        total: Number of items in the list.
        page: Page number, starting at 1.
        per_page: Items per page; must be positive.

    Returns:
        (first, last), e.g. (21, 40) for page 2 of 20 per page.

    Raises:
        ValueError: If per_page < 1, there are no items, or page is outside 1..page_count.
    """
    pages = page_count(total, per_page)
    if pages == 0 or not 1 <= page <= pages:
        raise ValueError("page out of range")
    first = (page - 1) * per_page + 1
    return first, min(first + per_page - 1, total)
'''},
     "tests": {"tests/test_page_range.py": '''import pytest

from shopcart.pagination import page_range


def test_middle_page():
    assert page_range(95, 2) == (21, 40)


def test_last_page_is_short():
    assert page_range(95, 5) == (81, 95)


def test_custom_page_size():
    assert page_range(10, 1, per_page=3) == (1, 3)
    assert page_range(10, 4, per_page=3) == (10, 10)


@pytest.mark.parametrize("total,page", [(95, 0), (95, 6), (0, 1)])
def test_out_of_range(total, page):
    with pytest.raises(ValueError):
        page_range(total, page)
'''}},
    {"msg": """inventory: low-stock report for the warehouse

The warehouse wants a daily list of products to reorder: every SKU with fewer units than a
threshold, sorted alphabetically. A SKU the inventory has never seen isn't on the list. The
threshold must be positive.""",
     "append": {"shopcart/inventory.py": '''
    def low_stock(self, threshold: int) -> list[str]:
        """SKUs with fewer than threshold units, sorted.

        Args:
            threshold: Reorder level; must be positive.

        Returns:
            The SKUs below the threshold, alphabetically.

        Raises:
            ValueError: If threshold is not positive.
        """
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        return sorted(sku for sku, n in self._stock.items() if n < threshold)
'''},
     "tests": {"tests/test_low_stock.py": '''import pytest

from shopcart.inventory import Inventory


def test_lists_skus_below_threshold_sorted():
    inv = Inventory()
    for sku, n in [("tee", 2), ("mug", 10), ("cap", 1), ("bag", 5)]:
        inv.add(sku, n)
    assert inv.low_stock(5) == ["cap", "tee"]


def test_nothing_low():
    inv = Inventory()
    inv.add("mug", 10)
    assert inv.low_stock(3) == []


def test_threshold_must_be_positive():
    with pytest.raises(ValueError):
        Inventory().low_stock(0)
'''}},
    {"msg": """stats: revenue per product

Finance wants revenue broken down by SKU for a set of order lines: the sum of each SKU's line
totals, in Decimal, rounded to cents. No lines, no entries.""",
     "append": {"shopcart/stats.py": '''

def revenue_by_sku(lines: list[LineItem]) -> dict[str, Decimal]:
    """Revenue per SKU over a set of order lines.

    Args:
        lines: Order lines.

    Returns:
        SKU -> sum of its line totals, rounded to cents.
    """
    out: dict[str, Decimal] = {}
    for line in lines:
        out[line.sku] = out.get(line.sku, Decimal("0")) + line.total
    return {sku: to_cents(v) for sku, v in out.items()}
'''},
     "replace": {"shopcart/stats.py": [("from shopcart.pricing import to_cents\n",
                                         "from shopcart.cart import LineItem\nfrom shopcart.pricing import to_cents\n")]},
     "tests": {"tests/test_revenue.py": '''from decimal import Decimal

from shopcart.cart import LineItem
from shopcart.stats import revenue_by_sku


def test_sums_lines_per_sku():
    lines = [LineItem("mug", Decimal("8.50"), 2), LineItem("tee", Decimal("15.00")), LineItem("mug", Decimal("8.50"))]
    assert revenue_by_sku(lines) == {"mug": Decimal("25.50"), "tee": Decimal("15.00")}


def test_no_lines():
    assert revenue_by_sku([]) == {}
'''}},
]


def git(dest: Path, *args: str, env: dict | None = None) -> str:
    return subprocess.run(["git", *args], cwd=dest, check=True, capture_output=True, text=True,
                          env={**os.environ, **ENV, **(env or {})}).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(Path("~/code/repo-fix-demo-shop").expanduser()))
    ap.add_argument("--dest", default="data/features/demo_shop_repo")
    a = ap.parse_args()
    dest = Path(a.dest)
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "--no-local", a.src, str(dest)], check=True)
    git(dest, "checkout", "--quiet", "-B", "main", RELEASE)
    git(dest, "remote", "remove", "origin")
    for n, f in enumerate(FEATURES, 1):
        for path, edits in (f.get("replace") or {}).items():
            p = dest / path
            text = p.read_text()
            for old, new in edits:
                assert old in text, (path, old)
                text = text.replace(old, new, 1)
            p.write_text(text)
        for path, add in (f.get("append") or {}).items():
            p = dest / path
            p.write_text(p.read_text().rstrip("\n") + "\n" + add)
        for path, text in f["tests"].items():
            (dest / path).write_text(text)
        when = f"2026-11-{10 + n:02d}T10:00:00+00:00"
        git(dest, "add", "-A")
        git(dest, "commit", "--quiet", "-m", f["msg"], env={"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})
    print(git(dest, "log", "--oneline"))


if __name__ == "__main__":
    main()
