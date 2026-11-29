# shopcart

A shopping-cart library for a small web shop: a product catalog with bulk prices, carts, coupons,
checkout quotes (discounts, shipping and tax), orders with stock reservations, refunds, loyalty
points and sales reports.

```bash
pip install -e ".[test]"
pytest -q
```

## How a checkout total is built

`checkout.quote(cart, region, ...)` works in this order; every step rounds to cents half-up:

1. **Subtotal**: the sum of the cart lines. A line's unit price comes from the catalog's bulk
   tiers for the line's quantity.
2. **Discount**: the coupon's percentage of the subtotal. The discount is split across the lines
   in proportion to their totals (`pricing.allocate`), so each line knows its discounted amount.
3. **Shipping**: from the total weight and the region's zone (`shipping.rate`). Domestic orders
   whose discounted subtotal reaches `FREE_SHIPPING_THRESHOLD` ship free.
4. **Tax**: per line, on the line's discounted amount at the rate for its tax class in the
   region, rounded per line. Regions in `TAXABLE_SHIPPING` also tax shipping at the standard rate.
5. **Loyalty points** redeemed at checkout come off last, and never more than half of the
   discounted merchandise.

`total = subtotal - discount + shipping + tax - points_value`.

## Modules

| module | what it holds |
|---|---|
| `pricing` | money helpers: `to_cents`, `apply_discount`, `allocate` |
| `catalog` | products, bulk price tiers, search |
| `cart` | carts of catalog products |
| `coupons` | coupon codes and the coupon book (lookup, limits, redemption) |
| `shipping` | zones, weight brackets, free shipping |
| `tax` | rates per region and tax class |
| `checkout` | `quote()`: the order total |
| `inventory` | stock on hand and reservations |
| `orders` | placing, paying, shipping and cancelling orders |
| `refunds` | partial and full refunds |
| `loyalty` | earning and redeeming points |
| `reports` | daily sales summary and CSV export |
| `pagination`, `stats` | product-list paging and dashboard statistics |
