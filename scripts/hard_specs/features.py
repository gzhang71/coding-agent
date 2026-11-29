"""Hard feature-agent tickets on the 0.4 shop, one commit each, stacked in this order.

Harder than the 8 demo-shop features because each one changes existing behaviour across modules
(checkout, coupons, orders, refunds, reports) with the whole suite as PASS_TO_PASS, and the ticket
states the rules in prose (edge cases included) rather than as one function to add.

Format as in scripts/make_demo_features.py: "msg" (ticket title, blank line, description),
"replace" {path: [(old, new), ...]}, "append" {path: text}, "tests" {path: text}.
"""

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
     "tests": {"tests/test_free_shipping_coupons.py": '''from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon, CouponBook
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _cart():
    cart = Cart(make_catalog())
    cart.add("mug", 2)
    cart.add("book")
    return cart


def test_free_shipping_in_the_eu():
    q = quote(_cart(), "DE", Coupon("SHIP", 0, END, free_shipping=True))
    assert q.discount == Decimal("0.00")
    assert q.shipping == Decimal("0.00")
    assert q.shipping_tax == Decimal("0.00")
    assert q.total == Decimal("41.00") + q.tax


def test_free_shipping_with_a_percentage():
    q = quote(_cart(), "JP", Coupon("SHIP10", 10, END, free_shipping=True))
    assert q.discount == Decimal("4.10")
    assert q.shipping == Decimal("0.00")


def test_plain_coupon_still_pays_shipping():
    assert quote(_cart(), "DE", Coupon("TEN", 10, END)).shipping == Decimal("14.50")


def test_book_accepts_zero_percent_only_with_free_shipping():
    book = CouponBook()
    book.register(Coupon("SHIP", 0, END, free_shipping=True))
    with pytest.raises(ValueError):
        book.register(Coupon("ZERO", 0, END))
    with pytest.raises(ValueError):
        book.register(Coupon("TOO-MUCH", 101, END, free_shipping=True))


def test_unknown_region_still_refused():
    with pytest.raises(ValueError):
        quote(_cart(), "XX", Coupon("SHIP", 0, END, free_shipping=True))
'''}},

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
              "    eligible = [t if _discounted(coupon, line) else ZERO for t, line in zip(totals, lines)]\n"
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
     "tests": {"tests/test_product_coupons.py": '''from datetime import date
from decimal import Decimal

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.coupons import Coupon
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _cart():
    cart = Cart(make_catalog())
    cart.add("mug", 2)      # 17.00
    cart.add("book")        # 24.00
    cart.add("tee")         # 15.00
    return cart


def test_discount_only_on_named_products():
    q = quote(_cart(), "US-OR", Coupon("BOOKS", 50, END, skus=frozenset({"book"})))
    assert q.discount == Decimal("12.00")
    assert [ln.discount for ln in q.lines] == [Decimal("0.00"), Decimal("12.00"), Decimal("0.00")]


def test_split_across_named_products_by_total():
    q = quote(_cart(), "US-OR", Coupon("TWO", 25, END, skus=frozenset({"mug", "tee"})))
    assert q.discount == Decimal("8.00")
    assert [ln.discount for ln in q.lines] == [Decimal("4.25"), Decimal("0.00"), Decimal("3.75")]


def test_rounding_on_the_named_lines_total():
    cart = Cart(make_catalog())
    cart.add("kettle")
    cart.add("tee")
    q = quote(cart, "US-OR", Coupon("K", 15, END, skus=frozenset({"kettle"})))
    assert q.discount == Decimal("7.50")   # 49.99 - 42.49


def test_no_matching_line_no_discount():
    q = quote(_cart(), "US-OR", Coupon("NONE", 30, END, skus=frozenset({"kettle"})))
    assert q.discount == Decimal("0.00")
    assert q.merchandise == q.subtotal


def test_whole_cart_coupon_unchanged():
    q = quote(_cart(), "US-OR", Coupon("TEN", 10, END))
    assert q.discount == Decimal("5.60")
'''}},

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
              "    goods = [ZERO if line.product.gift_card else d for d, line in zip(discounted, lines)]\n"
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
     "tests": {"tests/test_gift_cards.py": '''from datetime import date
from decimal import Decimal

from shopcart.cart import Cart
from shopcart.catalog import Product
from shopcart.checkout import quote
from shopcart.coupons import Coupon
from tests.conftest import make_catalog

END = date(2026, 12, 31)


def _catalog():
    cat = make_catalog()
    cat.add(Product("gc50", "Gift Card 50", Decimal("50.00"), tax_class="exempt", gift_card=True))
    return cat


def _cart(*items):
    cart = Cart(_catalog())
    for sku in items:
        cart.add(sku)
    return cart


def test_coupon_skips_gift_cards():
    q = quote(_cart("kettle", "gc50"), "US-OR", Coupon("TEN", 10, END))
    assert q.discount == Decimal("5.00")
    assert [ln.discount for ln in q.lines] == [Decimal("5.00"), Decimal("0.00")]


def test_restricted_coupon_naming_a_gift_card():
    q = quote(_cart("kettle", "gc50"), "US-OR", Coupon("GC", 20, END, skus=frozenset({"gc50"})))
    assert q.discount == Decimal("0.00")


def test_gift_cards_do_not_reach_free_shipping():
    q = quote(_cart("kettle", "gc50"), "US-CA")
    assert q.subtotal == Decimal("99.99")
    assert q.shipping == Decimal("7.95")


def test_points_cap_and_split_exclude_gift_cards():
    q = quote(_cart("kettle", "gc50"), "US-OR", points=10000)
    assert q.points_value == Decimal("25.00")      # half of 49.99, rounded half-up
    assert [ln.points for ln in q.lines] == [Decimal("25.00"), Decimal("0.00")]


def test_only_gift_cards_redeem_nothing():
    q = quote(_cart("gc50"), "US-OR", points=500)
    assert q.points_value == Decimal("0.00")
    assert q.total == Decimal("50.00")
'''}},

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
              "from shopcart.inventory import Inventory\nfrom shopcart.loyalty import LoyaltyAccount, points_earned, points_for\n"),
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
              "            self.points_credited = self.account.earn(self.quote.merchandise - self.quote.points_value)\n"),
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
              "def place_order(order_id: str, quote: Quote, inventory: Inventory, today: date,\n"
              "                account: LoyaltyAccount | None = None) -> Order:\n"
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
     "tests": {"tests/test_order_points.py": '''from datetime import date

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory, OutOfStockError
from shopcart.loyalty import LoyaltyAccount
from shopcart.refunds import refund
from shopcart.orders import place_order
from tests.conftest import make_catalog

DAY = date(2026, 6, 1)


def _setup(points=0, stock=10):
    inv = Inventory()
    inv.add("tee", stock)
    inv.add("book", stock)
    cart = Cart(make_catalog())
    cart.add("tee", 2)      # 30.00
    cart.add("book")        # 24.00
    return inv, quote(cart, "US-OR", points=points)


def test_pay_credits_points_for_money_paid():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=1000)
    order = place_order("o1", q, inv, DAY, account=acct)
    assert acct.balance == 0
    order.pay()
    assert order.points_credited == 44        # 54.00 - 10.00
    assert acct.balance == 44


def test_not_enough_points_reserves_nothing():
    acct = LoyaltyAccount(100)
    inv, q = _setup(points=1000)
    with pytest.raises(ValueError):
        place_order("o1", q, inv, DAY, account=acct)
    assert inv.reserved("tee") == 0 and acct.balance == 100


def test_out_of_stock_takes_no_points():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=1000, stock=1)
    with pytest.raises(OutOfStockError):
        place_order("o1", q, inv, DAY, account=acct)
    assert acct.balance == 1000


def test_cancel_pending_gives_points_back():
    acct = LoyaltyAccount(1000)
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.cancel(inv)
    assert acct.balance == 1000


def test_cancel_paid_gives_back_then_takes_back():
    acct = LoyaltyAccount(500)
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()                               # +49
    acct.redeem(20)                           # spent elsewhere
    order.cancel(inv)
    assert acct.balance == 500 - 20


def test_never_below_zero():
    acct = LoyaltyAccount(0)
    inv, q = _setup()
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()
    acct.redeem(acct.balance)
    order.cancel(inv)
    assert acct.balance == 0


def test_full_refund_settles_points_partial_does_not():
    acct = LoyaltyAccount(300)
    inv, q = _setup(points=300)
    order = place_order("o1", q, inv, DAY, account=acct)
    order.pay()
    assert acct.balance == 51
    refund(order, {"tee": 2})
    assert acct.balance == 51
    refund(order, {"book": 1})
    assert acct.balance == 300


def test_orders_without_account_unchanged():
    inv, q = _setup(points=500)
    order = place_order("o1", q, inv, DAY)
    order.pay()
    assert order.points_credited == 0
'''}},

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
              "    PARTLY_SHIPPED = \"partly_shipped\"   # some units shipped\n    SHIPPED = \"shipped\"\n"),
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
     "tests": {"tests/test_partial_shipments.py": '''from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory
from shopcart.orders import InvalidTransition, OrderStatus, place_order
from shopcart.refunds import refund
from shopcart.reports import daily_summary
from tests.conftest import make_catalog

DAY = date(2026, 6, 1)


def _paid():
    inv = Inventory()
    inv.add("mug", 10)
    inv.add("tee", 10)
    cart = Cart(make_catalog())
    cart.add("mug", 3)
    cart.add("tee", 1)
    order = place_order("o1", quote(cart, "US-OR"), inv, DAY)
    order.pay()
    return order, inv


def test_ship_in_two_parts():
    order, inv = _paid()
    order.ship(inv, {"mug": 2})
    assert order.status is OrderStatus.PARTLY_SHIPPED
    assert (inv.on_hand("mug"), inv.reserved("mug")) == (8, 1)
    order.ship(inv)
    assert order.status is OrderStatus.SHIPPED
    assert order.shipped == {"mug": 3, "tee": 1}
    assert (inv.on_hand("mug"), inv.reserved("mug"), inv.on_hand("tee")) == (7, 0, 9)


def test_ship_everything_at_once_unchanged():
    order, inv = _paid()
    order.ship(inv)
    assert order.status is OrderStatus.SHIPPED


@pytest.mark.parametrize("items", [{"mug": 4}, {"kettle": 1}, {"mug": 0}, {"mug": 2, "tee": 2}])
def test_bad_shipments_ship_nothing(items):
    order, inv = _paid()
    with pytest.raises(ValueError):
        order.ship(inv, items)
    assert order.status is OrderStatus.PAID
    assert inv.reserved("mug") == 3 and order.shipped == {}


def test_cannot_ship_unpaid():
    inv = Inventory()
    inv.add("tee", 1)
    cart = Cart(make_catalog())
    cart.add("tee")
    order = place_order("o1", quote(cart, "US-OR"), inv, DAY)
    with pytest.raises(InvalidTransition):
        order.ship(inv)


def test_partly_shipped_cannot_be_cancelled_but_can_be_refunded():
    order, inv = _paid()
    order.ship(inv, {"tee": 1})
    with pytest.raises(InvalidTransition):
        order.cancel(inv)
    assert refund(order, {"tee": 1}) == Decimal("15.00")


def test_report_counts_partly_shipped():
    order, inv = _paid()
    order.ship(inv, {"mug": 1})
    assert daily_summary([order], DAY)["orders"] == 1
'''}},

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
        row = rows.setdefault(o.quote.region, {"region": o.quote.region, "orders": 0, "gross": ZERO,
                                               "refunded": ZERO, "net": ZERO})
        row["orders"] += 1
        row["gross"] += o.total
        row["refunded"] += o.refunded
        row["net"] = row["gross"] - row["refunded"]
    return [rows[r] for r in sorted(rows)]
'''},
     "tests": {"tests/test_sales_by_region.py": '''from datetime import date
from decimal import Decimal

import pytest

from shopcart.cart import Cart
from shopcart.checkout import quote
from shopcart.inventory import Inventory
from shopcart.orders import place_order
from shopcart.refunds import refund
from shopcart.reports import sales_by_region, to_csv
from tests.conftest import make_catalog


def _order(inv, oid, region, day, pay=True):
    cart = Cart(make_catalog())
    cart.add("tee")
    o = place_order(oid, quote(cart, region), inv, day)
    if pay:
        o.pay()
    return o


def _orders():
    inv = Inventory()
    inv.add("tee", 50)
    return [
        _order(inv, "a", "US-OR", date(2026, 6, 1)),
        _order(inv, "b", "DE", date(2026, 6, 2)),
        _order(inv, "c", "US-OR", date(2026, 6, 3)),
        _order(inv, "d", "US-OR", date(2026, 6, 4)),           # after the range
        _order(inv, "e", "FR", date(2026, 6, 2), pay=False),   # pending
    ]


def test_rows_per_region_inclusive_range():
    orders = _orders()
    refund(orders[2], {"tee": 1})
    rows = sales_by_region(orders, date(2026, 6, 1), date(2026, 6, 3))
    assert [r["region"] for r in rows] == ["DE", "US-OR"]
    us = rows[1]
    assert us["orders"] == 2
    assert us["gross"] == Decimal("39.90")
    assert us["refunded"] == Decimal("19.95")
    assert us["net"] == Decimal("19.95")


def test_single_day_range_and_empty():
    orders = _orders()
    assert [r["region"] for r in sales_by_region(orders, date(2026, 6, 4), date(2026, 6, 4))] == ["US-OR"]
    assert sales_by_region(orders, date(2026, 7, 1), date(2026, 7, 2)) == []


def test_bad_range():
    with pytest.raises(ValueError):
        sales_by_region([], date(2026, 6, 2), date(2026, 6, 1))


def test_exports_as_csv():
    rows = sales_by_region(_orders(), date(2026, 6, 2), date(2026, 6, 2))
    text = to_csv(rows, ["region", "orders", "gross", "refunded", "net"])
    assert text.splitlines()[1].startswith("DE,1,")
'''}},
]
