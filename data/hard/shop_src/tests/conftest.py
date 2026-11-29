from decimal import Decimal

import pytest

from shopcart.catalog import Catalog, Product, Tier


def make_catalog() -> Catalog:
    return Catalog(
        [
            Product(
                "mug",
                "Ceramic Mug",
                Decimal("8.50"),
                weight_g=350,
                tiers=(Tier(6, Decimal("7.50")), Tier(12, Decimal("6.75"))),
            ),
            Product("tee", "Cotton Tee", Decimal("15.00"), weight_g=200),
            Product("book", "Coffee Book", Decimal("24.00"), weight_g=900, tax_class="reduced"),
            Product("card", "Gift Card", Decimal("25.00"), weight_g=0, tax_class="exempt"),
            Product("kettle", "Steel Kettle", Decimal("49.99"), weight_g=1600),
        ]
    )


@pytest.fixture
def catalog() -> Catalog:
    return make_catalog()
