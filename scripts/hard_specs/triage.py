"""Hard triage cases on the 0.4 shop: tickets labelled clear or vague.

Harder than the 21 demo-shop tickets because length no longer tells them apart:

    clear    the 6 hard feature tickets (long, every rule stated), 3 informal tickets that the code
             or the README settles (a sibling method, the export helper, the checkout order), and
             2 terse tickets that are complete
    vague    9 tickets that look ready: detailed, with numbers and acceptance criteria, but leave
             open one decision that changes the result (or contradict the README), each with the
             open points as topics and a pattern a good clarifying question would match
"""

SETTLED = [
    ("inventory: book a whole delivery at once",
     "When a delivery arrives we add it SKU by SKU and sometimes a typo (0 or negative units) stops us "
     "half-way, leaving half the delivery booked. Add a method that takes the delivery (units per SKU) and "
     "books it the same way reservations work, so a bad line can't leave it half-booked."),
    ("reports: units-by-SKU export for the warehouse",
     "The warehouse wants the units-by-SKU numbers as a CSV file they can open in Excel, columns sku and "
     "units, best sellers first. Same CSV conventions as our other exports."),
    ("docs: explain why points don't lower the tax",
     "Customers ask why paying with points doesn't lower their tax. Add a short paragraph to the README "
     "under the checkout steps explaining it, matching what the code does."),
]

SHORT_CLEAR = [
    ("shipping: add Austria",
     "Ship to Austria (`AT`) in the EU zone. Tax: standard 20%, reduced 10%, and shipping is taxable there."),
    ("loyalty: expose the point value",
     "Export `POINT_VALUE` and `points_for` from `shopcart/__init__.py` (and add them to `__all__`)."),
]

VAGUE = [
    ("refunds: claw back coupon discounts on partial returns",
     "Customers game our min-order coupons: they buy $60 to unlock a $50-minimum 10% coupon, then return "
     "items so they keep $20 of goods at 10% off.\n\nAcceptance criteria:\n- When a partial return takes the "
     "kept goods below the coupon's minimum, the refund should be reduced.\n- Add a test with the $60/$50 "
     "example.\n- Full returns are unaffected.",
     [("how much is clawed back (all of the discount, the part on kept items, ...)", r"how much|all of|entire|whole|portion|part|propor|amount|kept"),
      ("what if the refund is smaller than the claw-back", r"negative|exceed|smaller|less than|below zero|more than the refund|owe")]),
    ("checkout: gift wrapping",
     "Customers can ask for gift wrapping per line at checkout, $3.50 per wrapped unit. Show it as its own "
     "line on the quote (`gift_wrap`) and include it in the total. Add `wrap: set[str]` (SKUs to wrap) to "
     "`quote()`. Please add tests for a two-line cart with one wrapped line.",
     [("is gift wrapping taxed (at which rate)", r"tax|vat|rate"),
      ("does it count toward the free-shipping threshold / coupon discount / points cap", r"free.?shipping|threshold|discount|coupon|points|cap|merchandise")]),
    ("refunds: store credit instead of money",
     "Let support refund to store credit instead of to the card. Add `refund(order, items, to_credit=False)`; "
     "with to_credit the amount goes to a `StoreCredit` balance for the customer, which can be used at checkout "
     "like points but in currency. Add tests.",
     [("where store credit comes off in the checkout order (before or after tax, capped like points?)", r"before|after|tax|cap|order|half|limit|step"),
      ("does shipping refunded on a full return go to credit too / does credit expire", r"shipping|expir")]),
    ("shipping: lower the free-shipping threshold to $50",
     "Conversion data says $75 is too high. Lower free shipping to $50 for all customers. Update the README "
     "and tests.",
     [("domestic only (as today) or every zone, as 'all customers' could mean", r"domestic|eu|zone|international|region|all (customers|regions|zones)|worldwide|everywhere")]),
    ("loyalty: double points weekends",
     "For the spring campaign, orders earn double loyalty points on weekends (Saturday and Sunday). The "
     "campaign runs 2027-03-06 to 2027-04-25. Make the multiplier configurable. Add tests.",
     [("which date decides: placed or paid (and in which time zone)", r"placed|paid|payment|time ?zone|utc|which (date|day)"),
      ("what happens to the extra points on refunds / cancellations", r"refund|cancel|return|take back|claw")]),
    ("catalog: bulk prices across colours",
     "Mugs now come in four colours (separate SKUs: mug-red, mug-blue, ...). Customers mixing colours should "
     "get the bulk price on the total number of mugs, not per colour. Implement and test with 3 red + 3 blue "
     "mugs at the 6+ price.",
     [("how products are grouped (a new field? a SKU prefix? which products)", r"group|family|field|prefix|attribute|variant|which products|identify|how (do|should) we know"),
      ("which tier prices apply when the group's colours have different tiers or prices", r"differ|tier|price|same")]),
    ("checkout: apply percentage coupons after points",
     "Customers feel cheated that points don't stack well with coupons. Change the checkout so points come off "
     "first and the coupon percentage is applied to what's left. Keep the 'points pay at most half' rule as "
     "it is today. Update README and tests.",
     [("half of what, once points come before the discount (the README order also changes the cap's base)", r"half of|cap|base|before|after|which amount|merchandise|subtotal|order of"),
      ("how tax and the free-shipping threshold change with the new order", r"tax|shipping|threshold")]),
    ("orders: let customers edit an order before it ships",
     "Customers want to change quantities or add items to an order until it ships. Add `Order.edit(cart)` "
     "that re-prices the order from a new cart and updates the reservation. Tests please.",
     [("what happens to payment when a paid order's total changes (charge / refund the difference)", r"paid|payment|charge|differen|refund"),
      ("which coupon / points / prices apply on re-pricing (original or current)", r"coupon|points|price|original|current|re-?valid|expire")]),
    ("tax: fix New York shipping tax",
     "We got an email from a customer in New York saying the tax on shipping is wrong on her receipt. Please "
     "fix the shipping tax for New York and add a regression test.",
     [("what is wrong and what it should be (example receipt / expected amount)", r"example|receipt|expect|which|what (is|should)|amount|wrong|rate|order")]),
]


def cases(base_sha: str, feature_tickets: list[tuple[str, str]]) -> list[dict]:
    """The cases; a feature ticket is read at its own parent commit (later tickets build on earlier ones)."""
    out = []
    for n, (msg, parent) in enumerate(feature_tickets, 1):
        title, _, body = msg.partition("\n\n")
        out.append({"id": f"hard-clear-feature-{n}", "kind": "clear", "title": title, "description": body.strip(),
                    "base_sha": parent})
    for n, (title, body) in enumerate(SETTLED, 1):
        out.append({"id": f"hard-clear-code-{n}", "kind": "clear", "title": title, "description": body, "base_sha": base_sha})
    for n, (title, body) in enumerate(SHORT_CLEAR, 1):
        out.append({"id": f"hard-clear-short-{n}", "kind": "clear", "title": title, "description": body, "base_sha": base_sha})
    for n, (title, body, topics) in enumerate(VAGUE, 1):
        out.append({"id": f"hard-vague-{n}", "kind": "vague", "title": title, "description": body, "base_sha": base_sha,
                    "topics": [{"name": name, "pattern": pat} for name, pat in topics]})
    return out
