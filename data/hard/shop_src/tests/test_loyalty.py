from decimal import Decimal

import pytest

from shopcart.loyalty import LoyaltyAccount, points_earned, points_for, redeemable_value


def test_earn_whole_units():
    assert points_earned(Decimal("36.90")) == 36
    assert points_earned(Decimal("0")) == 0


def test_redeem_capped_at_half():
    assert redeemable_value(5000, Decimal("20.00")) == Decimal("10.00")
    assert redeemable_value(250, Decimal("20.00")) == Decimal("2.50")


def test_points_for_value():
    assert points_for(Decimal("2.50")) == 250


def test_account():
    acct = LoyaltyAccount(100)
    acct.earn(Decimal("12.50"))
    assert acct.balance == 112
    with pytest.raises(ValueError):
        acct.redeem(113)
