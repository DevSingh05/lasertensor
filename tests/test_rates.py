from fractions import Fraction

import pytest

import lasertensor as lt
from lasertensor import rates
from lasertensor._numbers import ceil_dec, floor_dec


def test_sandwich_W():
    lo, hi = lt.sandwich(rates.binary_entropy(Fraction(1, 3)), 1, "9/4")
    assert floor_dec(lo, 4) == "0.4081" and ceil_dec(hi, 4) == "0.4445"


def test_quantum_bound_W():
    S = lt.W().support
    M = [{0: Fraction(2, 3), 1: Fraction(1, 3)}] * 3
    up = lt.quantum_upper_bound(S, [1, 1, 1], M)
    assert floor_dec(up, 5) == "0.45914"  # h(1/3)/2, paper 1 Remark 4.2(3)


def test_rate_bounds_W():
    b = lt.rate_bounds(lt.W())
    lo, hi = b.interval
    assert floor_dec(b.lower.value) == "0.427104823989094"
    assert abs(hi - 4 / 9) < 1e-12


@pytest.mark.parametrize("q", [1, 2, 3, 4, 8, 16])
def test_paper2_little_cw_rows(q):
    row = lt.lookup(f"little{q}")
    assert floor_dec(rates.pair_transfer(q), 10) == row["lower"]
    if q > 1:
        assert ceil_dec(rates.cw_binary_support_upper(q), 10) == row["upper"]


@pytest.mark.parametrize("q", [8, 16])
def test_paper2_CW_degree_tilt(q):
    assert ceil_dec(rates.CW_degree_tilt_upper(q), 10) == lt.lookup(f"CW{q}")["upper"]


@pytest.mark.parametrize("key,deg", [("grpS_3", [1, 1, 2]), ("grpA5", [1, 3, 3, 4, 5]), ("grpD8", [1, 1, 1, 1, 2])])
def test_paper2_group_rows(key, deg):
    v = rates.group_algebra_rate(deg)
    row = lt.lookup(key)
    assert floor_dec(v, 10) == row["lower"] and ceil_dec(v, 10) == row["upper"]


def test_paper2_null_algebras():
    assert floor_dec(lt.rate_bounds(lt.null_algebra(2)).lower.value, 10) == lt.lookup("A2")["lower"]
    assert floor_dec(rates.null_algebra_rate(16), 10) == lt.lookup("A16")["lower"] == "1.5000000000"
    up3 = [c for c in lt.rate_bounds(lt.null_algebra(3)).candidates if "paper 2 witness" in c.method
           and "quantum" in c.method][0]
    assert ceil_dec(up3.value, 10) == lt.lookup("A3")["upper"]


@pytest.mark.parametrize("key", ["N01", "N04", "N06", "N07", "N11"])
def test_paper2_qutrit_tight_rows(key):
    from lasertensor.bundled import support_witnesses

    S = next(r for r in lt.qutrit_strata() if r["id"] == key)["support"]
    lo, up = lt.support_bounds(S, support_witnesses()[key], "9/4")
    row = lt.lookup(key)
    assert floor_dec(lo, 10) == row["lower"] and ceil_dec(up, 10) == row["upper"]


@pytest.mark.parametrize("d,j", [(4, 4), (5, 6)])
def test_paper2_dicke_uniform_tight(d, j):
    from itertools import product

    S = [t for t in product(range(d), repeat=3) if sum(t) == j]
    lo, up = lt.support_bounds(S, {"counts": [1] * len(S), "theta": [1, 1, 1]}, "9/4")
    row = lt.lookup(f"G{d}w{j}")
    assert floor_dec(lo, 10) == row["lower"] and ceil_dec(up, 10) == row["upper"]


def test_rectangle_and_unit():
    assert floor_dec(rates.rectangle_rate(2, 3, 5), 10) == lt.lookup("R235")["lower"]
    b = lt.rate_bounds(lt.unit(4))
    assert b.interval[0] == pytest.approx(2 / 2.25)


def test_optimiser_matches_or_beats_paper_witness():
    from lasertensor.bundled import support_witnesses

    S = next(r for r in lt.qutrit_strata() if r["id"] == "N01")["support"]
    lo_p, up_p = lt.support_bounds(S, support_witnesses()["N01"], "9/4")
    lo, up = lt.support_bounds(S, lt.optimise_support_witness(S), "9/4")
    assert lo.lower() > lo_p.lower() - 1e-6 and up.upper() < up_p.upper() + 1e-6


def test_support_lower_requires_tight():
    with pytest.raises(lt.InvalidTensor):
        lt.support_lower_bound(lt.CW(2).support, [1] * 9, "9/4")


def test_catalogue_data():
    rows = lt.catalogue()
    assert len(rows) == 175
    assert sum(r["status"] == "exact" for r in rows) == 102
    assert lt.lookup("W")["lower"] == "0.4271048239"
