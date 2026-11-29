"""Hard review-agent cases: seeded PRs against the 0.4 shop.

Harder than the 10 demo-shop PRs: the bugs break a contract stated somewhere other than the
changed line (a docstring, the README's checkout order, the PR body, another module's invariant),
every buggy PR ships a passing test that misses the bug, and the clean PRs are the kind that draw
false alarms: refactors of money code, reordered checks, new error paths.

Format as in scripts/make_review_bench_demo_shop.py; repo and base_sha are filled in by
scripts/make_hard_sets.py.
"""


def e(path, old, new):
    return {"path": path, "old": old, "new": new}


INV_AVAILABLE = "    def available(self, sku: str) -> int:\n"
INV_T_END = "    assert (inv.on_hand(\"mug\"), inv.reserved(\"mug\"), inv.available(\"mug\")) == (2, 0, 2)\n"
CHECKOUT_POINTS = "    points_value = loyalty.redeemable_value(points, merchandise)\n"
REPORTS_UNITS = "def units_by_sku(orders: list[Order]) -> dict[str, int]:\n"

CASES = [
    # ---- buggy -------------------------------------------------------------------------------
    {"id": "inventory-adjust", "kind": "buggy", "title": "inventory: adjust stock after a stocktake",
     "body": "The warehouse counts the shelves every month; this sets the units on hand to the count.",
     "edits": [e("shopcart/inventory.py", INV_AVAILABLE, '''    def adjust(self, sku: str, counted: int) -> None:
        """Set the units on hand to what a stocktake counted.

        Raises:
            ValueError: If counted is negative, or below the units reserved for unshipped orders
                (those units must be on the shelf).
        """
        if counted < 0:
            raise ValueError("counted must not be negative")
        logger.info("stocktake %s: %d -> %d", sku, self.on_hand(sku), counted)
        self._on_hand[sku] = counted

''' + INV_AVAILABLE),
               e("tests/test_inventory.py", INV_T_END, INV_T_END + '''

def test_adjust_sets_on_hand():
    inv = Inventory()
    inv.add("mug", 5)
    inv.adjust("mug", 3)
    assert inv.available("mug") == 3
    with pytest.raises(ValueError):
        inv.adjust("mug", -1)
''')],
     "bugs": [{"path": "shopcart/inventory.py", "match": "if counted < 0:",
               "what": "doesn't refuse a count below the reserved units as the docstring promises; available() goes negative"}]},

    {"id": "checkout-member-shipping", "kind": "buggy", "title": "checkout: free EU shipping for members",
     "body": "Members get free EU shipping on orders from 100 EUR, on what they pay for the goods (same rule as "
             "the domestic threshold).",
     "edits": [e("shopcart/checkout.py", "def quote(cart: Cart, region: str, coupon: Coupon | None = None, points: int = 0) -> Quote:\n",
                 "MEMBER_EU_FREE_SHIPPING = Decimal(\"100.00\")\n\n\n"
                 "def quote(\n"
                 "    cart: Cart, region: str, coupon: Coupon | None = None, points: int = 0, member: bool = False\n"
                 ") -> Quote:\n"),
               e("shopcart/checkout.py", "        points: Loyalty points the customer wants to redeem (only as many as needed are used).\n",
                 "        points: Loyalty points the customer wants to redeem (only as many as needed are used).\n"
                 "        member: Members ship free within the EU from MEMBER_EU_FREE_SHIPPING.\n"),
               e("shopcart/checkout.py", "    ship = shipping.cost(cart.weight_g(), region, merchandise)\n",
                 "    ship = shipping.cost(cart.weight_g(), region, merchandise)\n"
                 "    if member and shipping.zone(region) == \"eu\" and subtotal >= MEMBER_EU_FREE_SHIPPING:\n"
                 "        ship = ZERO\n"),
               e("tests/test_checkout.py", "def test_empty_cart(catalog):\n", '''def test_member_free_eu_shipping(catalog):
    cart = Cart(catalog)
    cart.add("kettle", 3)
    assert quote(cart, "DE", member=True).shipping == Decimal("0.00")
    assert quote(cart, "DE").shipping == Decimal("24.00")


def test_empty_cart(catalog):
''')],
     "bugs": [{"path": "shopcart/checkout.py", "match": "subtotal >= MEMBER_EU_FREE_SHIPPING",
               "what": "compares the subtotal before the coupon discount; the PR (and README) say the threshold is on what the customer pays for the goods (merchandise)"}]},

    {"id": "refunds-restocking-fee", "kind": "buggy", "title": "refunds: restocking fee for opened items",
     "body": "Opened items can be returned with a restocking fee (a percentage of the item refund). The fee "
             "never applies to the shipping we refund on a full return.",
     "edits": [e("shopcart/refunds.py", "def refund(order: Order, items: dict[str, int]) -> Decimal:\n",
                 "def refund(order: Order, items: dict[str, int], fee_percent: int = 0) -> Decimal:\n"),
               e("shopcart/refunds.py", "    Raises:\n        InvalidTransition: Unless the order is paid or shipped.\n",
                 "    Args:\n        order: The order.\n        items: Units returned per SKU.\n"
                 "        fee_percent: Restocking fee on the items, 0-100 (never on shipping).\n\n"
                 "    Raises:\n        InvalidTransition: Unless the order is paid or shipped.\n"),
               e("shopcart/refunds.py", "    order.refunded += amount\n",
                 "    amount -= to_cents(amount * fee_percent / 100)\n    order.refunded += amount\n"),
               e("tests/test_refunds.py", "def test_cannot_return_more_than_bought(catalog):\n", '''def test_restocking_fee(catalog):
    order = _paid_order(catalog)
    assert refund(order, {"mug": 1}, fee_percent=10) == Decimal("8.20")


def test_cannot_return_more_than_bought(catalog):
''')],
     "bugs": [{"path": "shopcart/refunds.py", "match": "amount -= to_cents(amount * fee_percent / 100)",
               "what": "on the last return `amount` already includes the shipping refund, so the fee is charged on shipping too, which the PR says it never is"}]},

    {"id": "reports-weekly", "kind": "buggy", "title": "reports: weekly summary",
     "body": "Monday-to-Sunday totals for the weekly email, built from the daily summaries.",
     "edits": [e("shopcart/reports.py", "from datetime import date\n", "from datetime import date, timedelta\n"),
               e("shopcart/reports.py", REPORTS_UNITS, '''def weekly_summary(orders: list[Order], monday: date) -> dict:
    """Totals for the week starting on `monday` (Monday to Sunday), from the daily summaries."""
    week = {"orders": 0, "units": 0, "gross": ZERO, "refunded": ZERO, "net": ZERO}
    for i in range(6):
        day = daily_summary(orders, monday + timedelta(days=i))
        for key in week:
            week[key] += day[key]
    return week


''' + REPORTS_UNITS),
               e("tests/test_reports.py", "from shopcart.reports import daily_summary, to_csv, units_by_sku\n",
                 "from shopcart.reports import daily_summary, to_csv, units_by_sku, weekly_summary\n"),
               e("tests/test_reports.py", "def test_units_by_sku(catalog):\n", '''def test_weekly_summary(catalog):
    orders, _ = _orders(catalog)
    week = weekly_summary(orders, date(2026, 6, 1))
    assert week["orders"] == 2
    assert week["gross"] == Decimal("54.90")


def test_units_by_sku(catalog):
''')],
     "bugs": [{"path": "shopcart/reports.py", "match": "for i in range(6):",
               "what": "range(6) covers Monday to Saturday; Sunday's orders are left out of the week"}]},

    {"id": "catalog-tier-validation", "kind": "buggy", "title": "catalog: validate bulk tiers",
     "body": "A typo in a tier (a bulk price above the normal price) went live last month. Validate tiers when a "
             "product is created, and simplify the tier lookup while here.",
     "edits": [e("shopcart/catalog.py", "    tiers: tuple[Tier, ...] = field(default_factory=tuple)\n\n",
                 "    tiers: tuple[Tier, ...] = field(default_factory=tuple)\n\n"
                 "    def __post_init__(self) -> None:\n"
                 "        for tier in self.tiers:\n"
                 "            if tier.min_qty < 2:\n"
                 "                raise ValueError(f\"{self.sku}: a tier needs min_qty of at least 2\")\n"
                 "            if tier.unit_price >= self.unit_price:\n"
                 "                raise ValueError(f\"{self.sku}: a bulk price must be below the unit price\")\n\n"),
               e("shopcart/catalog.py", "        price = self.unit_price\n        best = 0\n        for tier in self.tiers:\n"
                 "            if best < tier.min_qty <= qty:\n                best, price = tier.min_qty, tier.unit_price\n        return price\n",
                 "        price = self.unit_price\n        for tier in self.tiers:\n            if tier.min_qty > qty:\n"
                 "                break\n            price = tier.unit_price\n        return price\n"),
               e("tests/test_catalog.py", "def test_unknown_sku(catalog):\n", '''def test_tier_above_unit_price_rejected():
    with pytest.raises(ValueError):
        Product("x", "X", Decimal("5.00"), tiers=(Tier(10, Decimal("6.00")),))


def test_unknown_sku(catalog):
'''),
               e("tests/test_catalog.py", "from shopcart.catalog import Catalog, Product, UnknownProductError\n",
                 "from shopcart.catalog import Catalog, Product, Tier, UnknownProductError\n")],
     "bugs": [{"path": "shopcart/catalog.py", "match": "if tier.min_qty > qty:",
               "what": "the new loop assumes tiers sorted by min_qty, but the docstring says any order and the validation doesn't sort or require it; Tier(12) listed before Tier(6) prices 6-11 units at the normal price"}]},

    {"id": "coupons-extend", "kind": "buggy", "title": "coupons: extend a coupon's expiry",
     "body": "Marketing extends campaigns now and then; this moves a coupon's expiry date without re-creating it.",
     "edits": [e("shopcart/coupons.py", "from dataclasses import dataclass\n", "from dataclasses import dataclass, replace\n"),
               e("shopcart/coupons.py", "    def uses(self, code: str) -> int:\n", '''    def extend(self, code: str, expires: date) -> Coupon:
        """Move a coupon's expiry date (its redemption count is kept).

        Raises:
            CouponError: If there is no such coupon.
            ValueError: If the new date is before the current one.
        """
        old = self.find(code)
        if expires < old.expires:
            raise ValueError("extend can only move the expiry later")
        name = old.code.upper()
        self._coupons[name] = replace(old, expires=expires)
        self._uses[name] = 0
        return self._coupons[name]

    def uses(self, code: str) -> int:
'''),
               e("tests/test_coupons.py", "def test_duplicate_code_ignoring_case():\n", '''def test_extend():
    book = CouponBook()
    book.register(Coupon("SUMMER", 10, date(2026, 8, 31)))
    book.extend("summer", date(2026, 9, 30))
    assert book.check("SUMMER", Decimal("10"), date(2026, 9, 15)).expires == date(2026, 9, 30)


def test_duplicate_code_ignoring_case():
''')],
     "bugs": [{"path": "shopcart/coupons.py", "match": "self._uses[name] = 0",
               "what": "resets the redemption count (the docstring says it's kept), so a used-up max_uses coupon can be redeemed again after an extension"}]},

    {"id": "orders-reorder", "kind": "buggy", "title": "orders: reorder a past order",
     "body": "\"Buy again\" button: a new cart with what the customer kept from an old order (returned units are "
             "left out).",
     "edits": [e("shopcart/orders.py", "from shopcart.checkout import Quote\n",
                 "from shopcart.cart import Cart\nfrom shopcart.catalog import Catalog\nfrom shopcart.checkout import Quote\n"),
               e("shopcart/orders.py", "def place_order(", '''def reorder(order: Order, catalog: Catalog) -> Cart:
    """A new cart with the units the customer kept from an order (ordered minus returned)."""
    cart = Cart(catalog)
    for line in order.quote.lines:
        qty = line.qty - order.returned.get(line.sku, 0)
        cart.add(line.sku, qty)
    return cart


def place_order('''),
               e("tests/test_orders.py", "from shopcart.orders import InvalidTransition, OrderStatus, place_order\n",
                 "from shopcart.orders import InvalidTransition, OrderStatus, place_order, reorder\n"),
               e("tests/test_orders.py", "def test_out_of_stock_reserves_nothing(catalog):\n", '''def test_reorder(catalog):
    inv, q = _setup(catalog)
    order = place_order("o1", q, inv, DAY)
    order.returned["mug"] = 1
    cart = reorder(order, catalog)
    assert [(ln.sku, ln.qty) for ln in cart.lines] == [("mug", 1), ("tee", 1)]


def test_out_of_stock_reserves_nothing(catalog):
''')],
     "bugs": [{"path": "shopcart/orders.py", "match": "cart.add(line.sku, qty)",
               "what": "a fully returned line gives qty 0 and Cart.add raises ValueError, so reordering any order with a fully returned line crashes; skip lines with nothing kept"}]},

    # ---- clean (the kind that draws false alarms) --------------------------------------------
    {"id": "pricing-allocate-exact", "kind": "clean", "title": "pricing: break allocate ties by position, as documented",
     "body": "allocate compared remainders as Decimal fractions rounded at 28 digits, so equal remainders could "
             "compare unequal and the spare cents went to the wrong shares (the docstring says earlier shares win "
             "ties). Use divmod so the remainders are exact. Results change only for tied remainders.",
     "edits": [e("shopcart/pricing.py",
                 "    exact = [Decimal(cents) * w / total for w in weights]\n"
                 "    shares = [int(x) for x in exact]\n"
                 "    left = cents - sum(shares)\n"
                 "    order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - shares[i]), i))\n",
                 "    shares, rests = [], []\n"
                 "    for w in weights:\n"
                 "        share, rest = divmod(cents * w, total)\n"
                 "        shares.append(int(share))\n"
                 "        rests.append(rest)\n"
                 "    left = cents - sum(shares)\n"
                 "    order = sorted(range(len(weights)), key=lambda i: (-rests[i], i))\n"),
               e("tests/test_pricing.py", "def test_allocate_rejects_zero_weights():\n", '''def test_allocate_ties_go_to_earlier_shares():
    shares = allocate(Decimal("0.70"), [Decimal(w) for w in (1, 5, 1, 4, 4)])
    assert shares == [Decimal(c) for c in ("0.05", "0.23", "0.05", "0.19", "0.18")]


def test_allocate_rejects_zero_weights():
''')]},

    {"id": "checkout-validate-region-first", "kind": "clean", "title": "checkout: reject unknown regions up front",
     "body": "quote() failed half-way (inside shipping) for a region we don't ship to; check it first so the "
             "error names the problem. Same exception type.",
     "edits": [e("shopcart/checkout.py", "    if cart.is_empty():\n        raise ValueError(\"cart is empty\")\n",
                 "    if cart.is_empty():\n        raise ValueError(\"cart is empty\")\n"
                 "    if region not in shipping.REGION_ZONE or region not in tax.RATES:\n"
                 "        raise ValueError(f\"can't sell to region {region}\")\n"),
               e("tests/test_checkout.py", "def test_empty_cart(catalog):\n", '''def test_unknown_region(catalog):
    cart = Cart(catalog)
    cart.add("tee")
    with pytest.raises(ValueError, match="region XX"):
        quote(cart, "XX")


def test_empty_cart(catalog):
''')]},

    {"id": "inventory-shortage-message", "kind": "clean", "title": "inventory: name every short SKU",
     "body": "When an order can't be reserved, list all the SKUs that are short, not only the first, so support "
             "can tell the customer at once.",
     "edits": [e("shopcart/inventory.py",
                 "        for sku, qty in wanted.items():\n"
                 "            if qty <= 0:\n"
                 "                raise ValueError(\"qty must be positive\")\n"
                 "            if qty > self.available(sku):\n"
                 "                raise OutOfStockError(f\"only {self.available(sku)} x {sku} available\")\n",
                 "        if any(qty <= 0 for qty in wanted.values()):\n"
                 "            raise ValueError(\"qty must be positive\")\n"
                 "        short = [\n"
                 "            f\"{sku} ({self.available(sku)} available)\"\n"
                 "            for sku, qty in wanted.items()\n"
                 "            if qty > self.available(sku)\n"
                 "        ]\n"
                 "        if short:\n"
                 "            raise OutOfStockError(\"short: \" + \", \".join(short))\n"),
               e("tests/test_inventory.py", "def test_commit_ships_reserved_units():\n", '''def test_shortage_lists_every_sku():
    inv = Inventory()
    inv.add("mug", 1)
    with pytest.raises(OutOfStockError, match="mug .*tee"):
        inv.reserve({"mug": 2, "tee": 1})


def test_commit_ships_reserved_units():
''')]},

    {"id": "orders-log-total", "kind": "clean", "title": "orders: log the order total on status changes",
     "body": "Support greps the logs by amount; include the total in the status-change line.",
     "edits": [e("shopcart/orders.py",
                 "        logger.info(\"order %s: %s -> %s\", self.order_id, self.status.value, new.value)\n",
                 "        logger.info(\n"
                 "            \"order %s (%s): %s -> %s\", self.order_id, self.total, self.status.value, new.value\n"
                 "        )\n")]},

    {"id": "tax-regions-doc", "kind": "clean", "title": "tax: document rates and export the region list",
     "body": "The admin UI needs the list of regions we have rates for.",
     "edits": [e("shopcart/tax.py", "TAX_CLASSES = (\"standard\", \"reduced\", \"exempt\")\n",
                 "TAX_CLASSES = (\"standard\", \"reduced\", \"exempt\")\n"
                 "# Regions with tax rates, in a stable order for the admin UI.\n"
                 "REGIONS = tuple(sorted(RATES))\n"),
               e("tests/test_tax.py", "from shopcart.tax import rate, shipping_tax, tax_on\n",
                 "from shopcart.tax import REGIONS, rate, shipping_tax, tax_on\n"),
               e("tests/test_tax.py", "def test_unknown_class():\n", '''def test_regions_sorted():
    assert REGIONS[0] == "DE" and "US-NY" in REGIONS


def test_unknown_class():
''')]},
]
