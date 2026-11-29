from decimal import Decimal

from shopcart.stats import average_order_value, top_skus


def test_average_order_value():
    assert average_order_value([Decimal("10"), Decimal("20"), Decimal("33")]) == Decimal("21.00")
    assert average_order_value([]) == Decimal("0.00")


def test_top_skus():
    assert top_skus({"a": 1, "b": 5, "c": 5, "d": 2}, n=2) == ["b", "c"]
