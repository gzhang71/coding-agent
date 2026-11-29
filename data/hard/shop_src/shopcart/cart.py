"""Shopping carts."""

from dataclasses import dataclass
from decimal import Decimal

from shopcart.catalog import Catalog, Product
from shopcart.pricing import to_cents


@dataclass(frozen=True)
class LineItem:
    """One product line in a cart: the product, its quantity and the unit price for that quantity."""

    product: Product
    qty: int

    @property
    def sku(self) -> str:
        return self.product.sku

    @property
    def unit_price(self) -> Decimal:
        return self.product.price_for(self.qty)

    @property
    def total(self) -> Decimal:
        return to_cents(self.unit_price * self.qty)

    @property
    def weight_g(self) -> int:
        return self.product.weight_g * self.qty


class Cart:
    """A customer's cart: at most one line per SKU, kept in the order SKUs were first added."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        self._lines: dict[str, LineItem] = {}

    @property
    def lines(self) -> list[LineItem]:
        return list(self._lines.values())

    def add(self, sku: str, qty: int = 1) -> None:
        """Add units of a product; adding a SKU already in the cart increases its quantity.

        Raises:
            ValueError: If qty is not positive.
            UnknownProductError: If the SKU is not in the catalog.
        """
        if qty < 1:
            raise ValueError("qty must be positive")
        current = self._lines.get(sku)
        product = current.product if current else self.catalog.get(sku)
        self._lines[sku] = LineItem(product, qty + (current.qty if current else 0))

    def set_qty(self, sku: str, qty: int) -> None:
        """Set a line's quantity; 0 removes the line.

        Raises:
            ValueError: If qty is negative.
            KeyError: If the SKU is not in the cart.
        """
        if qty < 0:
            raise ValueError("qty must not be negative")
        line = self._lines[sku]
        if qty == 0:
            del self._lines[sku]
        else:
            self._lines[sku] = LineItem(line.product, qty)

    def remove(self, sku: str) -> None:
        """Remove a SKU's line.

        Raises:
            KeyError: If the SKU is not in the cart.
        """
        del self._lines[sku]

    def subtotal(self) -> Decimal:
        """Sum of all line totals."""
        return to_cents(sum((line.total for line in self._lines.values()), Decimal("0")))

    def weight_g(self) -> int:
        """Total shipping weight in grams."""
        return sum(line.weight_g for line in self._lines.values())

    def is_empty(self) -> bool:
        return not self._lines
