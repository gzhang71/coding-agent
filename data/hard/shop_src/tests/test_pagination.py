import pytest

from shopcart.pagination import page_count, paginate


def test_first_page():
    assert paginate(list(range(25)), 1, 10) == list(range(10))


def test_last_partial_page():
    assert paginate(list(range(25)), 3, 10) == [20, 21, 22, 23, 24]


def test_page_count():
    assert page_count(25, 10) == 3
    assert page_count(0, 10) == 1


def test_rejects_page_zero():
    with pytest.raises(ValueError):
        paginate([1], 0)
