import pytest

from shopcart.inventory import Inventory, OutOfStockError


def test_add_and_remove():
    inv = Inventory()
    inv.add("mug", 5)
    inv.remove("mug", 2)
    assert inv.available("mug") == 3


def test_cannot_remove_more_than_available():
    inv = Inventory()
    inv.add("mug", 1)
    with pytest.raises(OutOfStockError):
        inv.remove("mug", 2)
    assert inv.available("mug") == 1


def test_reservations_reduce_available():
    inv = Inventory()
    inv.add("mug", 5)
    inv.reserve({"mug": 3})
    assert inv.available("mug") == 2
    assert inv.on_hand("mug") == 5


def test_reserve_is_all_or_nothing():
    inv = Inventory()
    inv.add("mug", 5)
    inv.add("tee", 1)
    with pytest.raises(OutOfStockError):
        inv.reserve({"mug": 2, "tee": 2})
    assert inv.reserved("mug") == 0


def test_commit_ships_reserved_units():
    inv = Inventory()
    inv.add("mug", 5)
    inv.reserve({"mug": 3})
    inv.commit({"mug": 3})
    assert (inv.on_hand("mug"), inv.reserved("mug"), inv.available("mug")) == (2, 0, 2)
