"""Reproduce the published numbers (CW90, Le Gall 2014, paper 1, paper 2)."""

from fractions import Fraction

import pytest

import lasertensor as lt
from lasertensor._numbers import floor_dec
from lasertensor.bundled import certificates
from lasertensor.laser import cw90


def test_all_bundled_certificates_verify():
    certs = certificates()
    assert len(certs) == 28
    for c in certs:
        r = lt.verify(c)
        assert r.ok, (c.family.name, c.rho, r.error)


@pytest.mark.parametrize(
    "rho,expected,log2v",
    [
        ("9/4", "0.427104823989094", "15.375773663607393"),
        ("2.371339", "0.414293282739670", "15.718877100777704"),
    ],
)
def test_paper1_rate_of_W(rho, expected, log2v):
    res = lt.laser_bound(lt.W(), rho=rho, level=16)
    assert res.verified and res.source.startswith("bundled:w-rate-v1")
    assert floor_dec(res.verification.best.rate) == expected
    assert floor_dec(res.verification.best.log2_value) == log2v


def test_paper1_intermediate_levels():
    res = lt.laser_bound(lt.W(), omega="9/4", level=16)
    rates = {m: floor_dec(r.rate, 6) for m, r in res.verification.levels.items()}
    # Theorem 5.2 (0.42612 from W^4), the W^8 value 0.427062, baseline (4/9) h(1/3) = 0.4081
    assert rates == {1: "0.408131", 2: "0.420713", 4: "0.426125", 8: "0.427062", 16: "0.427104"}


@pytest.mark.parametrize("q,rho,level", [(6, "2.3754770", 2), (5, "2.3729269", 4), (5, "2.3728642", 8)])
def test_legall_thresholds(q, rho, level):
    for mode in ("B", "full"):
        res = lt.laser_bound(lt.CW(q), rho=rho, level=level, mode=mode)
        assert res.verified
        assert res.omega_bound == Fraction(rho)


def test_cw90_closed_forms():
    assert cw90.omega_bound(6, 1)["omega_upper_bound"] == "238719/100000"  # 2.3871900
    assert cw90.omega_bound(6, 2)["omega_upper_bound"] == "2375477/1000000"  # 2.3754770
    # level 2 closed form agrees with the recursion's 112 block (paper 1)
    v = cw90.level2_log2_value(2, "9/4", "0.0506", "0.0852", "0.1386")
    assert floor_dec(v / (4 * lt._numbers.ball("9/4")), 6) == "0.426125"


def test_cw90_level1_rate_of_W():
    v = cw90.level1_log2_value(2, "9/4", Fraction(3, 13))
    assert floor_dec(v / (2 * lt._numbers.ball("9/4")), 5) == "0.42071"


@pytest.mark.parametrize(
    "row,make",
    [
        ("CW1", lambda: lt.CW(1)),
        ("CW2", lambda: lt.CW(2)),
        ("CW3", lambda: lt.CW(3)),
        ("CW4", lambda: lt.CW(4)),
        ("CW5", lambda: lt.CW(5)),
    ],
)
def test_paper2_big_cw_laser_rows(row, make):
    res = lt.laser_bound(make(), omega="9/4", level=8)
    assert res.verified
    assert floor_dec(res.verification.best.rate, 10) == lt.lookup(row)["lower"]


@pytest.mark.parametrize("k", [4, 5, 6, 7, 8])
def test_paper2_truncated_rows(k):
    level = 4 if k <= 6 else 2
    res = lt.laser_bound(lt.truncated_polynomial(k), omega="9/4", level=level)
    assert res.verified and res.source.startswith("bundled:spectrum-v1")
    assert floor_dec(res.verification.best.rate, 10) == lt.lookup(f"tr{k}")["lower"]


def test_search_reproduces_paper1_exactly():
    res = lt.laser_bound(lt.W(), omega="9/4", level=16, source="search")
    assert res.verified and res.source == "search"
    assert floor_dec(res.verification.best.log2_value) == "15.375773663607393"
    resB = lt.laser_bound(lt.W(), omega="9/4", level=16, mode="B", source="search")
    assert floor_dec(resB.verification.best.rate) == "0.427104753114001"


def test_search_reproduces_legall_level4():
    res = lt.laser_bound(lt.CW(5), rho="2.3729269", level=4, source="search")
    assert res.verified and res.omega_bound == Fraction("2.3729269")


def test_omega_upper_bound_search_level2():
    res = lt.omega_upper_bound(lt.CW(6), level=2)
    assert res.verified and res.omega_bound == Fraction("2.3754770")


@pytest.mark.slow
def test_omega_upper_bound_search_level8():
    res = lt.omega_upper_bound(lt.CW(5), level=8, mode="B")
    assert res.verified and res.omega_bound <= Fraction("2.3728642")


def test_laser_on_new_tensor_auto_levels():
    # CW(3) with the basis of each leg reversed: not a known builder, levels found automatically
    T = lt.CW(3).restrict(*[[[1 if i == 4 - j else 0 for j in range(5)] for i in range(5)]] * 3)
    res = lt.laser_bound(T, omega="9/4", level=4)
    ref = lt.laser_bound(lt.CW(3), omega="9/4", level=4, source="search")
    assert res.verified and abs(res.value - ref.value) < 1e-12


def test_time_budget():
    with pytest.raises(lt.SearchTimeout):
        lt.laser_bound(lt.CW(5), omega="9/4", level=16, source="search", time_budget=0.0)
