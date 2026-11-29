from decimal import Decimal

import pytest

from shopcart.catalog import Catalog, Product, UnknownProductError


def test_bulk_tiers(catalog):
    mug = catalog.get("mug")
    assert mug.price_for(1) == Decimal("8.50")
    assert mug.price_for(5) == Decimal("8.50")
    assert mug.price_for(6) == Decimal("7.50")
    assert mug.price_for(20) == Decimal("6.75")


def test_unknown_sku(catalog):
    with pytest.raises(UnknownProductError):
        catalog.get("nope")


def test_duplicate_sku():
    p = Product("a", "A", Decimal("1"))
    with pytest.raises(ValueError):
        Catalog([p, p])


def test_search_matches_all_words_ignoring_case(catalog):
    assert [p.sku for p in catalog.search("coffee")] == ["book"]
    assert [p.sku for p in catalog.search("CERAMIC mug")] == ["mug"]
    assert catalog.search("") == []
