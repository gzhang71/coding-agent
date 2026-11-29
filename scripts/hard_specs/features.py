"""Hard feature-agent tickets on the 0.4 shop, one commit each, stacked in this order.

Harder than the 8 demo-shop features because each one changes existing behaviour across modules
(checkout, coupons, orders, refunds, reports) with the whole suite as PASS_TO_PASS, and the ticket
states the rules in prose (edge cases included) rather than as one function to add.

Format as in scripts/make_demo_features.py: "msg" (ticket title, blank line, description),
"replace" {path: [(old, new), ...]}, "append" {path: text}, "tests" {path: text}. The hidden test
files live in feature_tests/ (formatted with the shop's ruff config).
"""
from pathlib import Path

_TESTS = Path(__file__).parent / "feature_tests"


def _tests(name: str) -> dict[str, str]:
    return {f"tests/{name}": (_TESTS / name).read_text()}


FEATURES = [
    {"msg": """coupons: free-shipping coupons

Marketing wants codes that waive shipping, alone or together with a percentage.

- `Coupon` gets `free_shipping: bool = False`.
- A free-shipping coupon may have `percent` 0. The coupon book still rejects a percent outside
  1-100 for other coupons, and outside 0-100 for free-shipping ones.
- In `checkout.quote`, a free-shipping coupon makes shipping zero in every zone (domestic, EU,
  world), and so the tax on shipping. Its percent, if any, applies as usual.
- Nothing changes for other coupons.""",
     "replace": {
         "shopcart/coupons.py": [
             ("        max_uses: How many times the coupon can be redeemed in total; None for no limit.\n    \"\"\"\n",
              "        max_uses: How many times the coupon can be redeemed in total; None for no limit.\n"
              "        free_shipping: Whether the coupon also waives shipping (percent may then be 0).\n    \"\"\"\n"),
             ("    max_uses: int | None = None\n", "    max_uses: int | None = None\n    free_shipping: bool = False\n"),
             ("            ValueError: If a coupon with the same code (ignoring case) exists, or percent is\n"
              "                outside 1-100.\n",
              "            ValueError: If a coupon with the same code (ignoring case) exists, or percent is\n"
              "                outside 1-100 (0-100 for a free-shipping coupon).\n"),
             ("        if not 1 <= coupon.percent <= 100:\n            raise ValueError(\"percent must be between 1 and 100\")\n",
              "        lowest = 0 if coupon.free_shipping else 1\n"
              "        if not lowest <= coupon.percent <= 100:\n"
              "            raise ValueError(f\"percent must be between {lowest} and 100\")\n"),
         ],
         "shopcart/checkout.py": [
             ("    ship = shipping.cost(cart.weight_g(), region, merchandise)\n",
              "    if coupon is not None and coupon.free_shipping:\n"
              "        shipping.zone(region)  # still refuse regions we don't ship to\n"
              "        ship = ZERO\n"
              "    else:\n"
              "        ship = shipping.cost(cart.weight_g(), region, merchandise)\n"),
         ],
     },
     "tests": _tests("test_free_shipping_coupons.py")},

    {"msg": """coupons: coupons for specific products

We want to run promotions on single products ("30% off mugs").

- `Coupon` gets `skus: frozenset[str] | None = None`; None means the whole cart, as today.
- A restricted coupon's percent applies only to the cart lines whose SKU is in the set. The discount
  is computed like today, but on those lines' total (their total minus the discounted total, rounded
  to cents), and split only across those lines, in proportion to their totals. Other lines get no
  share of the discount.
- `min_order` is still checked against the whole cart subtotal (no change in the coupon book).
- A restricted coupon with no matching line gives no discount; that's not an error.
- A free-shipping coupon still waives shipping whatever its SKUs.""",
     "replace": {
         "shopcart/coupons.py": [
             ("        free_shipping: Whether the coupon also waives shipping (percent may then be 0).\n",
              "        free_shipping: Whether the coupon also waives shipping (percent may then be 0).\n"
              "        skus: The products the percentage applies to; None for the whole cart.\n"),
             ("    free_shipping: bool = False\n", "    free_shipping: bool = False\n    skus: frozenset[str] | None = None\n"),
         ],
         "shopcart/checkout.py": [
             ("from shopcart.pricing import ZERO, allocate, apply_discount\n",
              "from shopcart.pricing import ZERO, allocate, apply_discount, to_cents\n"),
             ("    discount = subtotal - apply_discount(subtotal, coupon.percent) if coupon else ZERO\n"
              "    totals = [line.total for line in lines]\n"
              "    shares = allocate(discount, totals) if discount else [ZERO] * len(lines)\n",
              "    totals = [line.total for line in lines]\n"
              "    eligible = [\n"
              "        t if _discounted(coupon, line) else ZERO for t, line in zip(totals, lines, strict=True)\n"
              "    ]\n"
              "    base = to_cents(sum(eligible, ZERO))\n"
              "    discount = base - apply_discount(base, coupon.percent) if coupon and base else ZERO\n"
              "    shares = allocate(discount, eligible) if discount else [ZERO] * len(lines)\n"),
         ],
     },
     "append": {"shopcart/checkout.py": '''

def _discounted(coupon: Coupon | None, line) -> bool:
    """Whether the coupon's percentage applies to a cart line."""
    return coupon is not None and (coupon.skus is None or line.sku in coupon.skus)
'''},
     "tests": _tests("test_product_coupons.py")},

    {"msg": """catalog: gift cards can't be discounted or paid with points

We're adding gift cards to the catalog. They're money, so:

- `Product` gets `gift_card: bool = False`.
- Coupons never discount gift-card lines: the percentage is computed on, and split across, the
  other lines only (a coupon restricted to SKUs that names a gift card still doesn't discount it).
- The free-shipping threshold looks at the merchandise without gift cards (the discounted total of
  the other lines).
- Loyalty points can't pay for gift cards: the half-of-merchandise cap counts only the other lines'
  discounted total, and the points value is split only across those lines. A cart of only gift
  cards redeems no points.
- Gift cards keep their tax class (they're "exempt" in our catalog data).""",
     "replace": {
         "shopcart/catalog.py": [
             ("        tiers: Bulk prices, any order; the tier with the largest `min_qty` not above the\n"
              "            quantity applies.\n    \"\"\"\n",
              "        tiers: Bulk prices, any order; the tier with the largest `min_qty` not above the\n"
              "            quantity applies.\n"
              "        gift_card: Gift cards are money: never discounted, not payable with points, and not\n"
              "            counted toward free shipping.\n    \"\"\"\n"),
             ("    tiers: tuple[Tier, ...] = field(default_factory=tuple)\n",
              "    tiers: tuple[Tier, ...] = field(default_factory=tuple)\n    gift_card: bool = False\n"),
         ],
         "shopcart/checkout.py": [
             ("    merchandise = subtotal - discount\n\n    if coupon is not None and coupon.free_shipping:\n",
              "    merchandise = subtotal - discount\n"
              "    goods = [\n"
              "        ZERO if line.product.gift_card else d for d, line in zip(discounted, lines, strict=True)\n"
              "    ]\n"
              "    goods_total = sum(goods, ZERO)\n\n"
              "    if coupon is not None and coupon.free_shipping:\n"),
             ("        ship = shipping.cost(cart.weight_g(), region, merchandise)\n",
              "        ship = shipping.cost(cart.weight_g(), region, goods_total)\n"),
             ("    points_value = loyalty.redeemable_value(points, merchandise)\n"
              "    if points_value and merchandise:\n"
              "        point_shares = allocate(points_value, discounted)\n",
              "    points_value = loyalty.redeemable_value(points, goods_total)\n"
              "    if points_value:\n"
              "        point_shares = allocate(points_value, goods)\n"),
             ("    return coupon is not None and (coupon.skus is None or line.sku in coupon.skus)\n",
              "    if coupon is None or line.product.gift_card:\n"
              "        return False\n"
              "    return coupon.skus is None or line.sku in coupon.skus\n"),
         ],
     },
     "tests": _tests("test_gift_cards.py")},

    {"msg": """orders: loyalty points on payment, refunds and cancellations

Wire loyalty accounts into orders.

- `place_order(order_id, quote, inventory, today, account=None)`: the order keeps the account.
  If the quote redeems points, take them from the account when the order is placed
  (`loyalty.points_for(quote.points_value)`). Not enough points raises ValueError, and then nothing
  is reserved and no points are taken. Out of stock: no points are taken either.
- `Order.pay()` credits the account with points for the merchandise paid in money
  (`loyalty.points_earned(quote.merchandise - quote.points_value)`) and records them on the order
  as `points_credited`.
- Cancelling an order gives the redeemed points back; if it was paid, it also takes back the
  credited points. A full refund (the order becomes REFUNDED) does the same as cancelling a paid
  order. Give back first, then take back, and never take the balance below zero.
- Partial refunds don't touch points. Orders without an account behave as today.""",
     "replace": {
         "shopcart/orders.py": [
             ("from shopcart.inventory import Inventory\n",
              "from shopcart.inventory import Inventory\nfrom shopcart.loyalty import LoyaltyAccount, points_for\n"),
             ("        returned: Units refunded so far, per SKU.\n    \"\"\"\n",
              "        returned: Units refunded so far, per SKU.\n"
              "        account: The customer's loyalty account, if any.\n"
              "        points_credited: Points credited for this order when it was paid.\n    \"\"\"\n"),
             ("    returned: dict[str, int] = field(default_factory=dict)\n",
              "    returned: dict[str, int] = field(default_factory=dict)\n"
              "    account: LoyaltyAccount | None = None\n"
              "    points_credited: int = 0\n"),
             ("        self._move({OrderStatus.PENDING}, OrderStatus.PAID)\n",
              "        self._move({OrderStatus.PENDING}, OrderStatus.PAID)\n"
              "        if self.account is not None:\n"
              "            paid = self.quote.merchandise - self.quote.points_value\n"
              "            self.points_credited = self.account.earn(paid)\n"),
             ("        if was_paid:\n            self.refunded = self.total\n",
              "        if was_paid:\n            self.refunded = self.total\n        self.settle_points()\n"),
             ("    def _move(self, allowed: set[OrderStatus], new: OrderStatus) -> None:\n",
              "    def settle_points(self) -> None:\n"
              "        \"\"\"Undo the order's points: give the redeemed ones back, take the credited ones back.\"\"\"\n"
              "        if self.account is None:\n"
              "            return\n"
              "        self.account.balance += points_for(self.quote.points_value)\n"
              "        self.account.balance -= min(self.points_credited, self.account.balance)\n"
              "        self.points_credited = 0\n\n"
              "    def _move(self, allowed: set[OrderStatus], new: OrderStatus) -> None:\n"),
             ("def place_order(order_id: str, quote: Quote, inventory: Inventory, today: date) -> Order:\n"
              "    \"\"\"Place an order: reserve its stock and return it pending.\n\n"
              "    Raises:\n"
              "        OutOfStockError: If any SKU is short (nothing is reserved then).\n"
              "    \"\"\"\n"
              "    order = Order(order_id, quote, today)\n"
              "    inventory.reserve(order.units)\n"
              "    return order\n",
              "def place_order(\n"
              "    order_id: str,\n"
              "    quote: Quote,\n"
              "    inventory: Inventory,\n"
              "    today: date,\n"
              "    account: LoyaltyAccount | None = None,\n"
              ") -> Order:\n"
              "    \"\"\"Place an order: reserve its stock, take the points it redeems, and return it pending.\n\n"
              "    Raises:\n"
              "        OutOfStockError: If any SKU is short (nothing is reserved, no points taken).\n"
              "        ValueError: If the account hasn't the points the quote redeems (likewise).\n"
              "    \"\"\"\n"
              "    needed = points_for(quote.points_value) if account is not None else 0\n"
              "    if account is not None and needed > account.balance:\n"
              "        raise ValueError(f\"order {order_id} needs {needed} points, account has {account.balance}\")\n"
              "    order = Order(order_id, quote, today, account=account)\n"
              "    inventory.reserve(order.units)\n"
              "    if account is not None:\n"
              "        account.redeem(needed)\n"
              "    return order\n"),
         ],
         "shopcart/refunds.py": [
             ("        order.status = OrderStatus.REFUNDED\n",
              "        order.status = OrderStatus.REFUNDED\n        order.settle_points()\n"),
         ],
     },
     "tests": _tests("test_order_points.py")},

    {"msg": """orders: ship an order in parts

The warehouse wants to send what's in stock first and the rest later.

- `Order.ship(inventory, items=None)`: `items` is units per SKU to ship now; None ships every unit
  not shipped yet (today's behaviour). Shipped units leave the reservation and the stock as they
  ship. The order keeps `shipped: dict[str, int]`, units shipped so far per SKU.
- New status `OrderStatus.PARTLY_SHIPPED` ("partly_shipped"): some but not all units have shipped.
  The order becomes SHIPPED once every unit has. Shipping is allowed from PAID and PARTLY_SHIPPED.
- Shipping a SKU that isn't in the order, zero or negative units, or more units than are left
  unshipped raises ValueError and ships nothing.
- A partly shipped order can't be cancelled (InvalidTransition), like a shipped one.
- Refunds work on partly shipped orders as on paid ones, and the reports count partly shipped
  orders like shipped ones.""",
     "replace": {
         "shopcart/orders.py": [
             ("    SHIPPED = \"shipped\"\n",
              "    PARTLY_SHIPPED = \"partly_shipped\"  # some units shipped\n    SHIPPED = \"shipped\"\n"),
             ("        points_credited: Points credited for this order when it was paid.\n    \"\"\"\n",
              "        points_credited: Points credited for this order when it was paid.\n"
              "        shipped: Units shipped so far, per SKU.\n    \"\"\"\n"),
             ("    points_credited: int = 0\n",
              "    points_credited: int = 0\n    shipped: dict[str, int] = field(default_factory=dict)\n"),
             ("    def ship(self, inventory: Inventory) -> None:\n"
              "        \"\"\"Ship a paid order: its reserved units leave the stock.\n\n"
              "        Raises:\n"
              "            InvalidTransition: Unless the order is paid.\n"
              "        \"\"\"\n"
              "        self._move({OrderStatus.PAID}, OrderStatus.SHIPPED)\n"
              "        inventory.commit(self.units)\n",
              "    def ship(self, inventory: Inventory, items: dict[str, int] | None = None) -> None:\n"
              "        \"\"\"Ship units of a paid order; they leave the reservation and the stock.\n\n"
              "        Args:\n"
              "            inventory: The stock the order's units are reserved in.\n"
              "            items: Units per SKU to ship now; None for every unit not shipped yet.\n\n"
              "        Raises:\n"
              "            ValueError: For a SKU not in the order, a non-positive quantity, or more units\n"
              "                than are left to ship (nothing ships then).\n"
              "            InvalidTransition: Unless the order is paid or partly shipped.\n"
              "        \"\"\"\n"
              "        left = {sku: qty - self.shipped.get(sku, 0) for sku, qty in self.units.items()}\n"
              "        if items is None:\n"
              "            items = {sku: qty for sku, qty in left.items() if qty}\n"
              "        for sku, qty in items.items():\n"
              "            if sku not in left or qty < 1 or qty > left[sku]:\n"
              "                raise ValueError(f\"order {self.order_id}: can't ship {qty} x {sku}\")\n"
              "        done = all(items.get(sku, 0) == qty for sku, qty in left.items())\n"
              "        new = OrderStatus.SHIPPED if done else OrderStatus.PARTLY_SHIPPED\n"
              "        self._move({OrderStatus.PAID, OrderStatus.PARTLY_SHIPPED}, new)\n"
              "        inventory.commit(items)\n"
              "        for sku, qty in items.items():\n"
              "            self.shipped[sku] = self.shipped.get(sku, 0) + qty\n"),
         ],
         "shopcart/refunds.py": [
             ("    if order.status not in (OrderStatus.PAID, OrderStatus.SHIPPED):\n",
              "    if order.status not in (OrderStatus.PAID, OrderStatus.PARTLY_SHIPPED, OrderStatus.SHIPPED):\n"),
             ("        InvalidTransition: Unless the order is paid or shipped.\n",
              "        InvalidTransition: Unless the order is paid, partly shipped or shipped.\n"),
         ],
         "shopcart/reports.py": [
             ("COUNTED = (OrderStatus.PAID, OrderStatus.SHIPPED, OrderStatus.REFUNDED)",
              "COUNTED = (OrderStatus.PAID, OrderStatus.PARTLY_SHIPPED, OrderStatus.SHIPPED, OrderStatus.REFUNDED)"),
             ("    Only paid orders count (paid, shipped, or refunded later); pending and cancelled ones don't.\n",
              "    Only paid orders count (paid, partly shipped, shipped, or refunded later); pending and\n"
              "    cancelled ones don't.\n"),
         ],
     },
     "tests": _tests("test_partial_shipments.py")},

    {"msg": """reports: sales by region for a date range

The back office wants a regional breakdown.

- Add `reports.sales_by_region(orders, start, end)`: the orders placed from `start` to `end`
  (both days included) that the daily summary counts (paid, partly shipped, shipped, or refunded
  later; not pending or cancelled).
- One row per region that has such orders, sorted by region code:
  `{"region": ..., "orders": count, "gross": sum of totals, "refunded": refunds on them,
  "net": gross - refunded}`; money as Decimal.
- `start` after `end` raises ValueError. No orders in the range: an empty list.
- The rows should export with the existing `to_csv(rows, ["region", "orders", "gross", "refunded", "net"])`.""",
     "append": {"shopcart/reports.py": '''

def sales_by_region(orders: list[Order], start: date, end: date) -> list[dict]:
    """Sales per region for orders placed from `start` to `end`, both included.

    Counts the same orders as `daily_summary`. Rows are sorted by region code.

    Raises:
        ValueError: If start is after end.
    """
    if start > end:
        raise ValueError("start must not be after end")
    rows: dict[str, dict] = {}
    for o in orders:
        if not start <= o.placed_on <= end or o.status not in COUNTED:
            continue
        row = rows.setdefault(
            o.quote.region,
            {"region": o.quote.region, "orders": 0, "gross": ZERO, "refunded": ZERO, "net": ZERO},
        )
        row["orders"] += 1
        row["gross"] += o.total
        row["refunded"] += o.refunded
        row["net"] = row["gross"] - row["refunded"]
    return [rows[r] for r in sorted(rows)]
'''},
     "tests": _tests("test_sales_by_region.py")},
]
