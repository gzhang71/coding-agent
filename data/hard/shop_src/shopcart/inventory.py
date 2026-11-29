"""Stock levels per SKU: units on hand and units reserved for unshipped orders."""

import logging

logger = logging.getLogger(__name__)


class OutOfStockError(Exception):
    """Raised when more units are requested than are available."""


class Inventory:
    """In-memory stock. Available = on hand - reserved."""

    def __init__(self) -> None:
        self._on_hand: dict[str, int] = {}
        self._reserved: dict[str, int] = {}

    def add(self, sku: str, qty: int) -> None:
        """Receive units of a SKU.

        Raises:
            ValueError: If qty is not positive.
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        self._on_hand[sku] = self._on_hand.get(sku, 0) + qty

    def remove(self, sku: str, qty: int) -> None:
        """Take available units out of stock (damaged, lost, sold in the shop).

        Raises:
            ValueError: If qty is not positive.
            OutOfStockError: If fewer than qty units are available.
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty > self.available(sku):
            raise OutOfStockError(f"only {self.available(sku)} x {sku} available")
        self._on_hand[sku] -= qty
        logger.debug("removed %d x %s", qty, sku)

    def on_hand(self, sku: str) -> int:
        """Units physically in stock, reserved or not (0 if unknown)."""
        return self._on_hand.get(sku, 0)

    def reserved(self, sku: str) -> int:
        """Units held for unshipped orders."""
        return self._reserved.get(sku, 0)

    def available(self, sku: str) -> int:
        """Units that can still be sold."""
        return self.on_hand(sku) - self.reserved(sku)

    def reserve(self, wanted: dict[str, int]) -> None:
        """Hold units for an order: all of them, or none if any SKU is short.

        Args:
            wanted: Units per SKU; each must be positive.

        Raises:
            ValueError: If a quantity is not positive.
            OutOfStockError: If any SKU has fewer units available than wanted (nothing is held).
        """
        for sku, qty in wanted.items():
            if qty <= 0:
                raise ValueError("qty must be positive")
            if qty > self.available(sku):
                raise OutOfStockError(f"only {self.available(sku)} x {sku} available")
        for sku, qty in wanted.items():
            self._reserved[sku] = self.reserved(sku) + qty

    def release(self, held: dict[str, int]) -> None:
        """Give back units held for an order that won't ship.

        Raises:
            ValueError: If more units are released than are reserved.
        """
        for sku, qty in held.items():
            if qty > self.reserved(sku):
                raise ValueError(f"only {self.reserved(sku)} x {sku} reserved")
        for sku, qty in held.items():
            self._reserved[sku] -= qty

    def commit(self, held: dict[str, int]) -> None:
        """Ship units held for an order: they leave both the reservation and the stock.

        Raises:
            ValueError: If more units are committed than are reserved.
        """
        for sku, qty in held.items():
            if qty > self.reserved(sku):
                raise ValueError(f"only {self.reserved(sku)} x {sku} reserved")
        for sku, qty in held.items():
            self._reserved[sku] -= qty
            self._on_hand[sku] -= qty
