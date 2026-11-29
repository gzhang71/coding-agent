"""The product catalog: products, bulk price tiers and search."""

from dataclasses import dataclass, field
from decimal import Decimal


class UnknownProductError(KeyError):
    """Raised when a SKU is not in the catalog."""


@dataclass(frozen=True)
class Tier:
    """A bulk price: `unit_price` applies from `min_qty` units upwards."""

    min_qty: int
    unit_price: Decimal


@dataclass(frozen=True)
class Product:
    """A product for sale.

    Attributes:
        sku: Product code, unique in the catalog.
        name: Display name.
        unit_price: Price of one unit when no bulk tier applies.
        weight_g: Shipping weight of one unit, in grams.
        tax_class: "standard", "reduced" (books, food) or "exempt".
        tiers: Bulk prices, any order; the tier with the largest `min_qty` not above the
            quantity applies.
    """

    sku: str
    name: str
    unit_price: Decimal
    weight_g: int = 0
    tax_class: str = "standard"
    tiers: tuple[Tier, ...] = field(default_factory=tuple)

    def price_for(self, qty: int) -> Decimal:
        """Unit price when buying `qty` units.

        Args:
            qty: Units bought; must be positive.

        Returns:
            The bulk price of the best tier that `qty` reaches, else `unit_price`.

        Raises:
            ValueError: If qty is not positive.
        """
        if qty < 1:
            raise ValueError("qty must be positive")
        price = self.unit_price
        best = 0
        for tier in self.tiers:
            if best < tier.min_qty <= qty:
                best, price = tier.min_qty, tier.unit_price
        return price


class Catalog:
    """All products, by SKU."""

    def __init__(self, products: list[Product] | None = None) -> None:
        self._products: dict[str, Product] = {}
        for p in products or []:
            self.add(p)

    def add(self, product: Product) -> None:
        """Add a product.

        Raises:
            ValueError: If the SKU is already in the catalog.
        """
        if product.sku in self._products:
            raise ValueError(f"duplicate sku: {product.sku}")
        self._products[product.sku] = product

    def get(self, sku: str) -> Product:
        """The product with this SKU.

        Raises:
            UnknownProductError: If there is none.
        """
        try:
            return self._products[sku]
        except KeyError:
            raise UnknownProductError(sku) from None

    def search(self, query: str) -> list[Product]:
        """Products whose name contains every word of `query`, ignoring case, sorted by name.

        An empty query matches nothing.
        """
        words = query.lower().split()
        if not words:
            return []
        hits = [p for p in self._products.values() if all(w in p.name.lower() for w in words)]
        return sorted(hits, key=lambda p: p.name.lower())

    def __len__(self) -> int:
        return len(self._products)
