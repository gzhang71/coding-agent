"""Orders: placing (stock is reserved), paying, shipping and cancelling."""

import enum
import logging
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from shopcart.checkout import Quote
from shopcart.inventory import Inventory
from shopcart.pricing import ZERO

logger = logging.getLogger(__name__)


class OrderStatus(enum.Enum):
    PENDING = "pending"        # placed, stock reserved, not paid
    PAID = "paid"
    SHIPPED = "shipped"
    CANCELLED = "cancelled"    # before shipping; reservations released
    REFUNDED = "refunded"      # every unit refunded


class InvalidTransition(Exception):
    """Raised when an order can't move to the requested status."""


@dataclass
class Order:
    """An order placed from a quote.

    Attributes:
        order_id: Unique id.
        quote: The priced order.
        placed_on: The day it was placed.
        status: Where it is in its life cycle.
        refunded: Money refunded so far.
        returned: Units refunded so far, per SKU.
    """

    order_id: str
    quote: Quote
    placed_on: date
    status: OrderStatus = OrderStatus.PENDING
    refunded: Decimal = ZERO
    returned: dict[str, int] = field(default_factory=dict)

    @property
    def units(self) -> dict[str, int]:
        """Units ordered per SKU."""
        return {line.sku: line.qty for line in self.quote.lines}

    @property
    def total(self) -> Decimal:
        return self.quote.total

    def pay(self) -> None:
        """Record payment.

        Raises:
            InvalidTransition: Unless the order is pending.
        """
        self._move({OrderStatus.PENDING}, OrderStatus.PAID)

    def ship(self, inventory: Inventory) -> None:
        """Ship a paid order: its reserved units leave the stock.

        Raises:
            InvalidTransition: Unless the order is paid.
        """
        self._move({OrderStatus.PAID}, OrderStatus.SHIPPED)
        inventory.commit(self.units)

    def cancel(self, inventory: Inventory) -> None:
        """Cancel an order that hasn't shipped, releasing its stock. A paid order is refunded in full.

        Raises:
            InvalidTransition: If the order has shipped, or is already cancelled or refunded.
        """
        was_paid = self.status is OrderStatus.PAID
        self._move({OrderStatus.PENDING, OrderStatus.PAID}, OrderStatus.CANCELLED)
        inventory.release(self.units)
        if was_paid:
            self.refunded = self.total

    def _move(self, allowed: set[OrderStatus], new: OrderStatus) -> None:
        if self.status not in allowed:
            raise InvalidTransition(f"order {self.order_id}: {self.status.value} -> {new.value}")
        logger.info("order %s: %s -> %s", self.order_id, self.status.value, new.value)
        self.status = new


def place_order(order_id: str, quote: Quote, inventory: Inventory, today: date) -> Order:
    """Place an order: reserve its stock and return it pending.

    Raises:
        OutOfStockError: If any SKU is short (nothing is reserved then).
    """
    order = Order(order_id, quote, today)
    inventory.reserve(order.units)
    return order
