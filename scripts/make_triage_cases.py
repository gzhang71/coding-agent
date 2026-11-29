"""Write the triage benchmark for the demo shop: tickets labelled clear or vague.

    python scripts/make_triage_cases.py            # -> data/triage/demo_shop.jsonl
    repo-fix triage-bench data/triage/demo_shop.jsonl --model claude-opus-5-5 --yes

Triage decides whether a ticket can be built without guessing (web/triage.py). The cases are run
against the demo shop at its release commit:

    clear    the 8 feature tickets from make_demo_features.py (detailed), 4 short ones (triage must
             not hold back a ticket just because it is brief), and 1 informal ticket the code settles
             (a docstring and an existing test already say what "safe" means)
    vague    8 tickets that leave open a decision that changes the result (how coupons combine,
             what removing too much stock should do, ...). Each lists the open points as topics,
             with a pattern a good clarifying question would match.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from make_demo_features import FEATURES, RELEASE  # noqa: E402

# Informal and short, but the code settles it: Inventory.remove's docstring and an existing test say
# it raises OutOfStockError, so building it needs no guess (the baseline's first run taught us this).
SETTLED_BY_CODE = [
    ("inventory: removing too much stock shouldn't break things",
     "If someone removes more units than we have, things go wrong. Make that safe."),
]

SHORT_CLEAR = [
    ("cart: empty the cart", "Add a `clear()` method to `Cart` that removes every line, so the cart is empty afterwards."),
    ("export page_count from the package", "Export `page_count` from `shopcart/__init__.py` (and `__all__`) so callers can "
     "write `from shopcart import page_count`."),
    ("stats: show the top 5 SKUs by default", "`top_skus` returns the top 3 when `n` isn't given; make the default 5. "
     "Nothing else changes."),
    ("inventory: log stock additions", "In `Inventory.add`, log `added %d x %s` (qty, sku) at INFO with the module's "
     "logger, like `remove` logs at DEBUG."),
]

VAGUE = [
    ("coupons: let customers use more than one coupon",
     "Customers keep asking to combine coupons at checkout. Let them use more than one.",
     [("how the discounts combine", r"add|sum|compound|stack|combin|sequen|one after|multipl|order"),
      ("a cap on the total discount", r"cap|max|limit|exceed|100|free")]),
    ("pricing: round prices correctly",
     "Some prices come out wrong by a cent. Please make the rounding correct everywhere.",
     [("which rounding rule", r"half|banker|even|rounding (mode|rule)|floor|ceil|truncat|which (rule|mode)"),
      ("which prices are wrong", r"example|which (price|amount|function|value)|where|reproduc|case")]),
    ("inventory: let the warehouse reserve stock for orders",
     "When an order is placed but not shipped yet, the warehouse wants to reserve the units so they aren't sold twice.",
     [("whether reserved units still count as available", r"availab|count|subtract|sell|double"),
      ("when a reservation ends (ship, cancel, expiry)", r"releas|expir|cancel|ship|timeout|unreserv|end")]),
    ("pricing: loyalty discount for returning customers",
     "Returning customers should get a loyalty discount.",
     [("who counts as returning", r"qualif|returning|loyal|how many|threshold|defin|criteri|eligib"),
      ("how big the discount is", r"how much|percent|amount|rate|%|size")]),
    ("pagination: handle pages past the end better",
     "Asking for a page past the end of the list isn't handled well. Fix it.",
     [("what should happen instead", r"last page|empty|raise|error|clamp|redirect|instead|expect|return")]),
    ("show prices in the customer's currency",
     "International customers want to see prices in their own currency.",
     [("which currencies and where the rates come from", r"currenc|rate|exchange|source|conversion|which|provider")]),
    ("checkout: include tax",
     "The checkout total should include tax.",
     [("which tax rate", r"rate|percent|jurisdiction|region|state|country|which tax"),
      ("taxed before or after discounts / what is taxed", r"before|after|discount|subtotal|line|shipping|what is taxed")]),
    ("stats: make the dashboard numbers better",
     "The numbers on the sales dashboard aren't great. Improve the stats.",
     [("which numbers and what's wrong with them", r"which|what|metric|number|wrong|expect|mean|specific")]),
]


def main() -> None:
    out = []
    for n, f in enumerate(FEATURES, 1):
        title, _, body = f["msg"].partition("\n\n")
        out.append({"id": f"clear-feature-{n}", "kind": "clear", "title": title, "description": body.strip(),
                    "base_sha": RELEASE})
    for n, (title, body) in enumerate(SHORT_CLEAR, 1):
        out.append({"id": f"clear-short-{n}", "kind": "clear", "title": title, "description": body, "base_sha": RELEASE})
    for n, (title, body) in enumerate(SETTLED_BY_CODE, 1):
        out.append({"id": f"clear-code-{n}", "kind": "clear", "title": title, "description": body, "base_sha": RELEASE})
    for n, (title, body, topics) in enumerate(VAGUE, 1):
        out.append({"id": f"vague-{n}", "kind": "vague", "title": title, "description": body, "base_sha": RELEASE,
                    "topics": [{"name": name, "pattern": pat} for name, pat in topics]})
    p = Path("data/triage/demo_shop.jsonl")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out))
    print(f"wrote {len(out)} case(s) to {p}: {sum(c['kind'] == 'clear' for c in out)} clear, "
          f"{sum(c['kind'] == 'vague' for c in out)} vague")


if __name__ == "__main__":
    main()
