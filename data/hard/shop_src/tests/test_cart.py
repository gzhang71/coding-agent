from decimal import Decimal

import pytest

from shopcart.cart import Cart


def test_subtotal(catalog):
    cart = Cart(catalog)
    cart.add("mug", 2)
    cart.add("tee")
    assert cart.subtotal() == Decimal("32.00")


def test_adding_again_merges_and_reprices(catalog):
    cart = Cart(catalog)
    cart.add("mug", 4)
    cart.add("mug", 2)
    assert [(ln.sku, ln.qty) for ln in cart.lines] == [("mug", 6)]
    assert cart.subtotal() == Decimal("45.00")


def test_set_qty_zero_removes(catalog):
    cart = Cart(catalog)
    cart.add("tee", 2)
    cart.set_qty("tee", 0)
    assert cart.is_empty()


def test_weight(catalog):
    cart = Cart(catalog)
    cart.add("mug", 2)
    cart.add("card")
    assert cart.weight_g() == 700


def test_carts_are_independent(catalog):
    a, b = Cart(catalog), Cart(catalog)
    a.add("tee")
    assert b.is_empty()


def test_rejects_bad_qty(catalog):
    with pytest.raises(ValueError):
        Cart(catalog).add("tee", 0)
