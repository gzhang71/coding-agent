"""Hard fix-agent instances: bugs planted in the 0.4 shop, reported the way customers and finance do.

What makes them hard, compared with the 100 seed bugs:

* the issue describes a symptom (a receipt, a stock count, a report), never the function, and
  rarely a repro; the root cause is usually in a different module from where the symptom shows
* a 15-module codebase with a README contract (the order of the checkout steps) to respect
* visible tests that would point at the bug are absent in the buggy repo (`edits` on tests), so
  the suite is green and the agent has to write its own repro
* the hidden tests check the documented contract around the bug, not only the reported example;
  two instances need changes in two places

Each spec: `edits` turn the clean shop into the buggy one ((path, old, new), applied in order);
the gold patch is the reverse of the non-test edits. `hidden_test` becomes tests/test_issue_<n>.py.
"""

BUGS = [
    dict(
        id="hard-001-bulk-tier-boundary", bug_type="boundary", files=["shopcart/catalog.py"],
        issue="""\
            Bulk price not applied at the advertised quantity

            A customer bought exactly the quantity our product page lists for the bulk price
            ("6 or more: $7.50 each") and was charged the full $8.50 per mug. Support re-did the order
            with 7 mugs and the bulk price showed up. Other customers on bigger orders also say the
            second price level shows up one unit "late".
            """,
        edits=[("shopcart/catalog.py", "if best < tier.min_qty <= qty:", "if best < tier.min_qty < qty:"),
               ("tests/test_catalog.py", '    assert mug.price_for(5) == Decimal("8.50")\n    assert mug.price_for(6) == Decimal("7.50")\n', ""),
               ("tests/test_cart.py", '    cart.add("mug", 2)\n    assert [(ln.sku, ln.qty) for ln in cart.lines] == [("mug", 6)]\n    assert cart.subtotal() == Decimal("45.00")\n',
                '    cart.add("mug", 3)\n    assert [(ln.sku, ln.qty) for ln in cart.lines] == [("mug", 7)]\n    assert cart.subtotal() == Decimal("52.50")\n')],
        hidden_test='''\
            from decimal import Decimal

            from shopcart.cart import Cart
            from tests.conftest import make_catalog


            def test_tier_applies_at_its_min_qty():
                mug = make_catalog().get("mug")
                assert mug.price_for(5) == Decimal("8.50")
                assert mug.price_for(6) == Decimal("7.50")
                assert mug.price_for(12) == Decimal("6.75")


            def test_cart_charges_bulk_price_at_threshold():
                cart = Cart(make_catalog())
                cart.add("mug", 6)
                assert cart.subtotal() == Decimal("45.00")
            ''',
    ),
    dict(
        id="hard-002-free-shipping-before-discount", bug_type="contract", files=["shopcart/checkout.py"],
        issue="""\
            We're giving away free shipping on orders that shouldn't get it

            Finance flagged a batch of domestic orders that shipped free although what the customer
            actually paid for the goods was well under $75. They all used coupons. Marketing's rule
            hasn't changed: the threshold is about what the customer pays for the merchandise.
            """,
        edits=[("shopcart/checkout.py", "ship = shipping.cost(cart.weight_g(), region, merchandise)",
                "ship = shipping.cost(cart.weight_g(), region, subtotal)")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.coupons import Coupon
            from tests.conftest import make_catalog

            TWENTY = Coupon("TWENTY", 20, date(2026, 12, 31))


            def test_threshold_uses_discounted_merchandise():
                cart = Cart(make_catalog())
                cart.add("kettle")
                cart.add("tee", 2)          # 79.99 before the coupon, 63.99 after
                q = quote(cart, "US-CA", TWENTY)
                assert q.merchandise == Decimal("63.99")
                assert q.shipping == Decimal("7.95")


            def test_still_free_when_discounted_total_reaches_threshold():
                cart = Cart(make_catalog())
                cart.add("kettle", 2)       # 99.98 -> 79.98
                assert quote(cart, "US-CA", TWENTY).shipping == Decimal("0.00")
            ''',
    ),
    dict(
        id="hard-003-shipping-taxed-everywhere", bug_type="wrong-branch", files=["shopcart/checkout.py"],
        issue="""\
            California tax on receipts is more than 7.25%

            Several California customers wrote in: the tax line on their receipt is more than
            7.25% of what they bought. One sent the numbers: a $15 tee shipped to Los Angeles, $1.45
            tax on $15.00 of goods. German receipts look right.
            """,
        edits=[("shopcart/checkout.py", "ship_tax = tax.shipping_tax(ship, region)",
                'ship_tax = tax.tax_on(ship, region, "standard")')],
        hidden_test='''\
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from tests.conftest import make_catalog


            def _tee(region):
                cart = Cart(make_catalog())
                cart.add("tee")
                return quote(cart, region)


            def test_no_tax_on_shipping_in_california():
                q = _tee("US-CA")
                assert q.shipping_tax == Decimal("0.00")
                assert q.tax == Decimal("1.09")


            def test_shipping_still_taxed_where_it_should_be():
                q = _tee("DE")
                assert q.shipping_tax == Decimal("1.81")
                q = _tee("US-NY")
                assert q.shipping_tax == Decimal("0.44")
            ''',
    ),
    dict(
        id="hard-004-cancel-paid-keeps-reservation", bug_type="state", files=["shopcart/orders.py"],
        issue="""\
            Available stock keeps drifting below the warehouse count

            The warehouse counted 40 Ceramic Mugs on the shelf, nothing is waiting to ship, but the
            shop only lets customers buy 31. It's been getting worse since we started letting
            customers cancel after paying. Unpaid cancellations don't seem to cause it.
            """,
        edits=[("shopcart/orders.py", "        inventory.release(self.units)\n        if was_paid:\n            self.refunded = self.total\n",
                "        if was_paid:\n            self.refunded = self.total\n        else:\n            inventory.release(self.units)\n")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.inventory import Inventory
            from shopcart.orders import OrderStatus, place_order
            from tests.conftest import make_catalog


            def _order(inv):
                cart = Cart(make_catalog())
                cart.add("mug", 9)
                return place_order("o1", quote(cart, "US-CA"), inv, date(2026, 6, 1))


            def test_cancelling_a_paid_order_releases_its_stock():
                inv = Inventory()
                inv.add("mug", 40)
                order = _order(inv)
                order.pay()
                order.cancel(inv)
                assert order.status is OrderStatus.CANCELLED
                assert inv.available("mug") == 40 and inv.reserved("mug") == 0
                assert order.refunded == order.total > Decimal("0")


            def test_cancelling_unpaid_still_releases():
                inv = Inventory()
                inv.add("mug", 40)
                _order(inv).cancel(inv)
                assert inv.available("mug") == 40
            ''',
    ),
    dict(
        id="hard-005-shipping-refunded-per-line", bug_type="logic", files=["shopcart/refunds.py"],
        issue="""\
            Shipping refunded twice on one order

            A German customer returned their order in two parcels (the mugs first, the book a week
            later) and our refunds added up to more than they paid; the difference is exactly the
            shipping plus its VAT. Single-parcel full returns are fine.
            """,
        edits=[("shopcart/refunds.py",
                "    if all(order.returned.get(sku, 0) == qty for sku, qty in order.units.items()):\n",
                "    if any(order.returned.get(sku, 0) == order.units[sku] for sku in items):\n"),
               ("tests/test_refunds.py", "from shopcart.orders import OrderStatus, place_order\n", "from shopcart.orders import place_order\n"),
               ("tests/test_refunds.py", "    assert refund(order, {\"mug\": 1}) == Decimal(\"9.10\")\n    assert order.status is OrderStatus.PAID\n    last = refund(order, {\"book\": 1})\n    assert last == Decimal(\"40.37\")\n    assert order.status is OrderStatus.REFUNDED\n    assert order.refunded == order.total == Decimal(\"58.58\")\n", "")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.coupons import Coupon
            from shopcart.inventory import Inventory
            from shopcart.orders import OrderStatus, place_order
            from shopcart.refunds import refund
            from tests.conftest import make_catalog


            def _paid():
                inv = Inventory()
                inv.add("mug", 5)
                inv.add("book", 5)
                cart = Cart(make_catalog())
                cart.add("mug", 2)
                cart.add("book")
                order = place_order("o1", quote(cart, "DE", Coupon("TEN", 10, date(2026, 12, 31))), inv,
                                    date(2026, 6, 1))
                order.pay()
                return order


            def test_two_parcels_refund_exactly_the_total():
                order = _paid()
                first = refund(order, {"mug": 2})
                assert first == Decimal("18.21")
                assert order.status is OrderStatus.PAID
                second = refund(order, {"book": 1})
                assert second == Decimal("23.11") + Decimal("14.50") + Decimal("2.76")
                assert order.refunded == order.total
                assert order.status is OrderStatus.REFUNDED


            def test_one_parcel_full_return():
                order = _paid()
                assert refund(order, {"mug": 2, "book": 1}) == order.total
            ''',
    ),
    dict(
        id="hard-006-coupon-check-counts-use", bug_type="side-effect", files=["shopcart/coupons.py"],
        issue="""\
            Single-use coupons say "used up" the first time

            Customers with a one-time welcome code get "coupon WELCOME-xxxx has been used up" when
            they press Pay, although the code was never used. Showing the price with the code in the
            basket seems to be enough to burn it. Unlimited coupons work.
            """,
        edits=[("shopcart/coupons.py",
                "            raise CouponError(f\"coupon {coupon.code} needs an order of at least {coupon.min_order}\")\n        return coupon\n",
                "            raise CouponError(f\"coupon {coupon.code} needs an order of at least {coupon.min_order}\")\n        self._uses[coupon.code.upper()] += 1\n        return coupon\n"),
               ("shopcart/coupons.py", "        coupon = self.check(code, subtotal, today)\n        self._uses[coupon.code.upper()] += 1\n        return coupon\n",
                "        return self.check(code, subtotal, today)\n")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            import pytest

            from shopcart.coupons import Coupon, CouponBook, CouponError

            DAY = date(2026, 6, 1)


            def test_checking_does_not_use_the_coupon():
                book = CouponBook()
                book.register(Coupon("WELCOME-1", 15, date(2026, 12, 31), max_uses=1))
                for _ in range(3):
                    book.check("welcome-1", Decimal("20"), DAY)
                assert book.uses("WELCOME-1") == 0
                book.redeem("WELCOME-1", Decimal("20"), DAY)
                assert book.uses("WELCOME-1") == 1
                with pytest.raises(CouponError):
                    book.redeem("WELCOME-1", Decimal("20"), DAY)


            def test_failed_redeem_counts_nothing():
                book = CouponBook()
                book.register(Coupon("BIG", 10, date(2026, 12, 31), min_order=Decimal("50"), max_uses=2))
                with pytest.raises(CouponError):
                    book.redeem("BIG", Decimal("10"), DAY)
                assert book.uses("BIG") == 0
            ''',
    ),
    dict(
        id="hard-007-report-drops-refunded", bug_type="filter", files=["shopcart/reports.py"],
        issue="""\
            Past days' revenue changes in the back-office report

            The daily report for 1 June said 2 orders and $54.90 gross on the day. A customer returned
            one of those orders in full last week and now the 1 June report says 1 order and $19.95
            gross, and the refunded column is zero. Old days shouldn't be rewritten like this; the
            return should show as a refund.
            """,
        edits=[("shopcart/reports.py", "COUNTED = (OrderStatus.PAID, OrderStatus.SHIPPED, OrderStatus.REFUNDED)",
                "COUNTED = (OrderStatus.PAID, OrderStatus.SHIPPED)")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.inventory import Inventory
            from shopcart.orders import place_order
            from shopcart.refunds import refund
            from shopcart.reports import daily_summary, units_by_sku
            from tests.conftest import make_catalog

            DAY = date(2026, 6, 1)


            def _two_paid():
                inv = Inventory()
                inv.add("tee", 10)
                orders = []
                for i, n in enumerate([1, 2]):
                    cart = Cart(make_catalog())
                    cart.add("tee", n)
                    o = place_order(f"o{i}", quote(cart, "US-OR"), inv, DAY)
                    o.pay()
                    orders.append(o)
                return orders


            def test_full_refund_keeps_the_order_in_its_day():
                orders = _two_paid()
                refund(orders[1], {"tee": 2})
                s = daily_summary(orders, DAY)
                assert s["orders"] == 2
                assert s["gross"] == Decimal("54.90")
                assert s["refunded"] == Decimal("34.95")
                assert s["net"] == Decimal("19.95")


            def test_returned_units_not_counted_as_sold():
                orders = _two_paid()
                refund(orders[1], {"tee": 2})
                assert units_by_sku(orders) == {"tee": 1}
            ''',
    ),
    dict(
        id="hard-008-points-cap-and-split", bug_type="multi-site", files=["shopcart/checkout.py"],
        issue="""\
            Points + coupon: customers pay more than half with points, and item refunds look wrong

            Two reports that may be related:

            1. With a coupon and loyalty points on the same order, some customers paid more than half
               of their goods with points. Points are only supposed to cover half.
            2. When those customers return one item, the refund for it is off: an item that was
               discounted and partly paid with points sometimes refunds more than the customer paid
               for it in money.
            """,
        edits=[("shopcart/checkout.py", "points_value = loyalty.redeemable_value(points, merchandise)",
                "points_value = loyalty.redeemable_value(points, subtotal)"),
               ("shopcart/checkout.py", "        return self.total - self.discount + self.tax - self.points\n",
                "        return self.total - self.discount + self.tax\n")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.coupons import Coupon
            from shopcart.inventory import Inventory
            from shopcart.orders import place_order
            from shopcart.refunds import refund
            from tests.conftest import make_catalog

            HALF = Coupon("HALF", 50, date(2026, 12, 31))


            def _cart():
                cart = Cart(make_catalog())
                cart.add("tee", 2)      # 30.00
                cart.add("book")        # 24.00
                return cart


            def test_points_cap_is_half_of_discounted_merchandise():
                q = quote(_cart(), "US-OR", HALF, points=5000)
                assert q.merchandise == Decimal("27.00")
                assert q.points_value == Decimal("13.50")


            def test_line_paid_is_money_after_points():
                q = quote(_cart(), "US-OR", HALF, points=1000)
                assert [ln.points for ln in q.lines] == [Decimal("5.56"), Decimal("4.44")]
                assert [ln.paid for ln in q.lines] == [Decimal("9.44"), Decimal("7.56")]
                assert sum(ln.paid for ln in q.lines) + q.shipping + q.shipping_tax == q.total


            def test_item_refund_never_exceeds_money_paid():
                inv = Inventory()
                inv.add("tee", 5)
                inv.add("book", 5)
                order = place_order("o1", quote(_cart(), "US-OR", HALF, points=1000), inv, date(2026, 6, 1))
                order.pay()
                assert refund(order, {"tee": 2}) == Decimal("9.44")
            ''',
    ),
    dict(
        id="hard-009-refund-cents-drift", bug_type="rounding", files=["shopcart/refunds.py"],
        issue="""\
            Refund reconciliation off by a cent

            Finance's month-end reconciliation doesn't balance: on some orders where the customer sent
            items back one at a time, the refunds add up to a cent more (or less) than the customer
            paid for those items. It never happens when the whole line comes back in one go.
            """,
        edits=[("shopcart/refunds.py",
                "    per_unit = to_cents(line.paid / line.qty)\n    if done + qty == line.qty:\n        return line.paid - per_unit * done\n    return per_unit * qty\n",
                "    return to_cents(line.paid / line.qty) * qty\n"),
               ("tests/test_refunds.py", '    assert refund(order, {"mug": 1}) == Decimal("9.10")\n', '    refund(order, {"mug": 1})\n'),
               ("tests/test_refunds.py", "    assert order.refunded == order.total == Decimal(\"58.58\")\n", "")],
        hidden_test='''\
            from datetime import date
            from decimal import Decimal

            from shopcart.cart import Cart
            from shopcart.checkout import quote
            from shopcart.coupons import Coupon
            from shopcart.inventory import Inventory
            from shopcart.orders import place_order
            from shopcart.refunds import refund, refund_amount
            from tests.conftest import make_catalog


            def _paid(n):
                inv = Inventory()
                inv.add("mug", 20)
                inv.add("book", 5)
                cart = Cart(make_catalog())
                cart.add("mug", n)
                cart.add("book")
                order = place_order("o1", quote(cart, "DE", Coupon("TEN", 10, date(2026, 12, 31))), inv,
                                    date(2026, 6, 1))
                order.pay()
                return order


            def test_one_at_a_time_adds_up_to_the_line():
                for n in (2, 3, 7):
                    order = _paid(n)
                    line = order.quote.lines[0]
                    got = sum(refund(order, {"mug": 1}) for _ in range(n))
                    assert got == line.paid, n


            def test_whole_order_refunds_the_total():
                order = _paid(3)
                refund(order, {"mug": 1})
                refund(order, {"mug": 2})
                refund(order, {"book": 1})
                assert order.refunded == order.total


            def test_preview_matches():
                order = _paid(2)
                assert refund_amount(order, "mug", 1) == Decimal("9.11")
                refund(order, {"mug": 1})
                assert refund_amount(order, "mug", 1) == Decimal("9.10")
            ''',
    ),
    dict(
        id="hard-010-allocate-remainder-order", bug_type="rounding", files=["shopcart/pricing.py"],
        issue="""\
            Odd cent splits on invoice lines

            Our invoices show each line's share of the discount. On a 3-line order with $10 off and
            line totals of $30, $30 and $40, the lines show $3.00, $3.00 and $4.00, fine; but on
            orders where the split isn't exact the leftover cent lands on a line that should have
            the smaller share, and the tax on that line comes out a cent different from what our
            accountant computes. Totals are always right.
            """,
        edits=[("shopcart/pricing.py", "order = sorted(range(len(weights)), key=lambda i: (-(exact[i] - shares[i]), i))",
                "order = sorted(range(len(weights)), key=lambda i: (exact[i] - shares[i], i))")],
        hidden_test='''\
            from decimal import Decimal

            from shopcart.pricing import allocate


            def test_leftover_cents_go_to_largest_remainders():
                # exact shares 1.6666.., 3.3333..: the larger remainder (.666) gets the cent
                assert allocate(Decimal("5.00"), [Decimal("1"), Decimal("2")]) == [Decimal("1.67"), Decimal("3.33")]
                assert allocate(Decimal("1.00"), [Decimal("1")] * 3) == [Decimal("0.34"), Decimal("0.33"), Decimal("0.33")]


            def test_shares_always_add_up():
                weights = [Decimal("19.99"), Decimal("5.01"), Decimal("7.50"), Decimal("0.99")]
                for cents in (1, 7, 99, 1001, 4321):
                    amount = Decimal(cents) / 100
                    shares = allocate(amount, weights)
                    assert sum(shares) == amount
                    exact = [amount * w / sum(weights) for w in weights]
                    assert all(abs(s - e) < Decimal("0.01") for s, e in zip(shares, exact))
            ''',
    ),
]
