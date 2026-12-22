"""Regression tests from the pre-release review: tampered certificates must be rejected,
asymmetric tensors must not reach the recursion, rank bounds must never come from the file."""

import copy
from fractions import Fraction
from itertools import permutations

import pytest

import lasertensor as lt
from lasertensor.bundled import certificates
from lasertensor.laser import resolve_family
from lasertensor.laser.certificate import Certificate
from lasertensor.laser.family import LaserFamily
from lasertensor.laser.search import search
from lasertensor.laser.verify import verify
from lasertensor.rates import quantum_upper_bound


def _cw5_bundled():
    return next(c for c in certificates()
                if c.family.name == "CW(5)" and c.rho == Fraction("2.3728642") and c.mode == "full")


def _check(d):
    try:
        c = Certificate.from_json(d)
    except lt.CertificateError as e:     # rejected while loading
        return _Fail(e)
    return verify(c)


class _Fail:
    ok = False

    def __init__(self, e):
        self.error = e.to_dict()


@pytest.fixture(scope="module")
def cw5():
    return _cw5_bundled().to_json()


def test_baseline_still_proves_omega(cw5):
    v = _check(cw5)
    assert v.ok and v.omega_upper_bound == Fraction("2.3728642")
    assert v.to_json()["best"]["proves_omega_below_rho"] is True


@pytest.mark.parametrize("case", ["P", "factor", "drop_node", "drop_support", "levels", "mode"])
def test_witness_tampering_rejected(cw5, case):
    t = copy.deepcopy(cw5)
    top = t["nodes"]["8:top"]
    if case == "P":
        p = top["probabilities"]
        eps = Fraction(1, 10**30)
        p[0], p[1] = str(Fraction(p[0]) + eps), str(Fraction(p[1]) - eps)
    elif case == "factor":
        top["factors"][0] = str(Fraction(top["factors"][0]) * Fraction(1000001, 1000000))
    elif case == "drop_node":
        del t["nodes"][next(k for k in t["nodes"] if k.startswith("4:("))]
    elif case == "drop_support":
        top["support"], top["probabilities"] = top["support"][1:], top["probabilities"][1:]
    elif case == "levels":
        t["levels"] = [1, 2, 4]
    elif case == "mode":
        t["mode"] = "B"
    assert not _check(t).ok


def test_lower_rho_keeps_rate_but_drops_omega_claim(cw5):
    t = copy.deepcopy(cw5)
    t["rho"] = "2.3728"
    v = _check(t)
    assert v.ok and v.omega_upper_bound is None


@pytest.mark.parametrize("field,value", [
    ("rank_upper", 6),                      # review case 6
    ("rank_upper", 1),
    ("rank_upper", None),
    ("edges", [1, 50, 1]),                  # review case 7
    ("D", 3),
    ("base_support", [[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
    ("unit_blocks", [[[1, 1, 1], 10**6]]),
    ("name", "my tensor"),                  # not built in and no tensor embedded
])
def test_family_tampering_rejected(cw5, field, value):
    t = copy.deepcopy(cw5)
    t["family"][field] = value
    v = _check(t)
    assert not v.ok and v.error["code"] == "certificate_invalid"


def test_rank_data_on_builtin_rejected(cw5):
    t = copy.deepcopy(cw5)
    t["assumed_rank_upper"] = 6
    assert not _check(t).ok


def test_rho_two_with_rank_one_rejected():
    # review case 10b: rho = 2 plus rank_upper -> 1 used to print "proves omega < rho"
    c = search(LaserFamily.CW(5), Fraction(2), 4, "full")
    honest = verify(c)
    assert honest.ok and honest.omega_upper_bound is None
    assert not any(r.get("proves_omega_below_rho") for r in honest.to_json()["levels"])
    t = c.to_json()
    t["family"]["rank_upper"] = 1
    v = _check(t)
    assert not v.ok and "rank_upper" in v.error["message"]


@pytest.mark.parametrize("rho", ["3/2", "1", "7/2"])
def test_rho_outside_2_3_rejected(rho):
    c = search(LaserFamily.CW(5), Fraction(9, 4), 2, "full").to_json()
    c["rho"] = rho
    v = _check(c)
    assert not v.ok and "outside [2, 3]" in v.error["message"]


def test_rho_endpoints_accepted():
    for rho in (Fraction(2), Fraction(3)):
        assert verify(search(LaserFamily.CW(2), rho, 2, "full")).ok


def test_fake_unit_block_rejected():
    # review case 11b
    c = search(LaserFamily.truncated(4), Fraction(9, 4), 4, "full")
    assert verify(c).ok
    t = c.to_json()
    t["family"]["unit_blocks"] = [[[1, 1, 1], 10**6]]
    assert not _check(t).ok


# ------------------------------------------------------------ B2: symmetry
def _asym2(q=8):
    Z = q + 1
    S = [(0, i, i) for i in range(1, q + 1)] + [(1, 0, 1), (1, 1, 0)] + [(0, 0, Z), (0, Z, 0), (Z, 0, 0)]
    return lt.Tensor.from_support(S, (Z + 1,) * 3, name="asymCW8")


def test_asym2_rejected_with_helpful_error():
    T = _asym2()
    with pytest.raises(lt.NotLaserReady) as e:
        lt.laser_bound(T, omega="9/4", level=4)
    assert "not symmetric under all leg permutations" in e.value.message
    assert "T[0, 2, 2] = 1 but T[2, 0, 2] = 0" in e.value.message
    assert "is_symmetric" in e.value.hint
    # the support/quantum bounds still work for it
    assert lt.rate_bounds(T, use_laser=False).upper is not None


def test_asymmetric_coefficients_rejected():
    # symmetric support, but one coefficient differs between permutations
    ent = {k: Fraction(1) for k in lt.CW(2).support}
    ent[(0, 1, 1)] = Fraction(2)
    T = lt.Tensor(ent, lt.CW(2).shape, name="skewCW2")
    assert sorted(T.support) == sorted(lt.CW(2).support) and not T.is_symmetric()
    with pytest.raises(lt.NotLaserReady, match="not symmetric"):
        resolve_family(T)
    with pytest.raises(lt.NotLaserReady, match="not symmetric"):
        lt.LevelDecomposition.symmetric(T, [0, 1, 1, 2]).laser_family()


# -------------------------------------------------- custom families, rank data
def _reversed_cw(q=3):
    n = q + 2
    R = [[1 if i == n - 1 - j else 0 for j in range(n)] for i in range(n)]
    T = lt.CW(q).restrict(R, R, R)
    T.name = "revCW3"
    return T


def test_custom_certificate_embeds_tensor_and_roundtrips(tmp_path):
    res = lt.laser_bound(_reversed_cw(), omega="9/4", level=4)
    assert res.verified and res.certificate.tensor is not None
    p = res.save(tmp_path / "c.json")
    v = verify(Certificate.load(p))
    assert v.ok and v.family.rank_upper is None and v.omega_upper_bound is None


def test_custom_certificate_tampering_rejected():
    res = lt.laser_bound(_reversed_cw(), omega="9/4", level=4)
    d = res.certificate.to_json()
    for mutate in (lambda t: t["family"].__setitem__("edges", [1, 50, 1]),
                   lambda t: t["family"].__setitem__("rank_upper", 5),
                   lambda t: t.pop("tensor"),
                   lambda t: t.__setitem__("tensor_levels", [0, 1, 1, 1, 1]),
                   lambda t: t["tensor"]["entries"].pop(),
                   lambda t: t["family"].__setitem__("name", "CW(3)")):
        t = copy.deepcopy(d)
        mutate(t)
        assert not _check(t).ok


def test_user_rank_is_an_assumption():
    res = lt.laser_bound(_reversed_cw(), rho="5/2", level=2, rank_upper=5)
    assert res.verified
    assert any("user-supplied" in a for a in res.assumptions)
    assert res.omega_bound is None and res.conditional_omega_bound == Fraction(5, 2)
    assert "IF the asymptotic rank" in res.claim
    j = res.to_json()
    assert j["omega_upper_bound"] is None and j["conditional_omega_upper_bound"] == "5/2"
    v = res.verification.to_json()
    assert v["omega_upper_bound"] is None and v["rank_status"] == "assumed"
    assert all("proves_omega_below_rho" not in r for r in v["levels"])


def test_rank_decomposition_proves_rank():
    T = _reversed_cw()
    n = T.shape[0]
    e = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    terms = [(e[i], e[j], e[k]) for (i, j, k) in T.support]       # rank <= nnz, checked exactly
    res = lt.laser_bound(T, omega="9/4", level=2, rank_decomposition=terms)
    assert res.verified and res.family.rank_status == "proved" and res.family.rank_upper == len(terms)
    v = verify(Certificate.from_json(res.certificate.to_json()))
    assert v.ok and v.family.rank_upper == len(terms) and v.family.rank_status == "proved"
    bad = res.certificate.to_json()
    bad["rank_decomposition"] = bad["rank_decomposition"][1:]
    assert not _check(bad).ok


def test_builtin_rank_cannot_be_lowered():
    with pytest.raises(lt.NotLaserReady):
        lt.laser_bound(lt.CW(5), omega="9/4", level=2, rank_upper=3)


def test_custom_tensor_with_builtin_name_is_relabelled():
    T = _reversed_cw()
    T.name = "CW(3)"
    fam = resolve_family(T)
    assert fam.name == "CW(3) (custom)" and fam.tensor is not None


# ----------------------------------------------------------- quantum bound
def test_quantum_marginals_are_normalised():
    T = lt.matmul(2, 2, 2)
    ones = [{x: 1 for x in range(4)} for _ in range(3)]
    b = quantum_upper_bound(T.support, [1, 1, 1], ones)
    assert abs(float(b.mid()) - 1) < 1e-30 and float(b.rad()) < 1e-30     # r(<2,2,2>) = 1
    with pytest.raises(lt.InvalidTensor):
        quantum_upper_bound(T.support, [1, -1, 1], ones)


def test_symmetric_builtins_pass_symmetry_check():
    for T in (lt.W(), lt.CW(4), lt.cw(3), lt.truncated_polynomial(5)):
        assert T.is_symmetric()
        assert all(T.permute(p) == T for p in permutations(range(3)))
