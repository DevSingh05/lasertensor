"""Regression tests from the second pre-release review: name spoofing, omega direction of
rate bounds, level validation, group-algebra names."""

import copy

import pytest

import lasertensor as lt
from lasertensor import rates
from lasertensor.bundled import certificates
from lasertensor.laser.certificate import Certificate
from lasertensor.laser.verify import verify


def _check(d):
    try:
        c = Certificate.from_json(d)
    except lt.CertificateError as e:
        return type("Fail", (), {"ok": False, "error": e.to_dict(), "family": None})()
    return verify(c)


def _reversed(T, name):
    n = T.shape[0]
    R = [[1 if i == n - 1 - j else 0 for j in range(n)] for i in range(n)]
    out = T.restrict(R, R, R)
    out.name = name
    return out


@pytest.fixture(scope="module")
def big_custom():
    # CW_50 in a reversed basis: not a built-in in this basis, rate about 2.29 >> r(CW_5) <= 1.25
    res = lt.laser_bound(_reversed(lt.CW(50), "big"), omega="9/4", level=2)
    assert res.verified and res.family.name == "big (custom)"
    return res


SPOOFS_NON_ASCII = [
    "CW(5)\u00a0",
    "CW(5)\u200b",
    "\u0421W(5)",
    "C\u0412(5)",
    "CW(\uff15)",
    "CW(5)\u00a0(custom)",
    "CW(5) \u200b(custom)",
    "\u0421W(5) (custom)",
]


@pytest.mark.parametrize("name", SPOOFS_NON_ASCII)
def test_non_ascii_names_rejected(big_custom, name):
    d = big_custom.certificate.to_json()
    d["family"]["name"] = name
    v = _check(d)
    assert not v.ok and "ASCII" in v.error["message"]


@pytest.mark.parametrize("name", ["CW(5)", "CW_5", "Cw(5)", "cw(5)", "CW5", "W"])
def test_ascii_lookalike_names_are_always_marked_custom(big_custom, name):
    d = big_custom.certificate.to_json()
    d["family"]["name"] = name  # without the suffix: rejected
    assert not _check(d).ok
    d["family"]["name"] = name + " (custom)"  # with it: accepted, and labelled custom
    v = _check(d)
    assert v.ok and v.family.name == name + " (custom)"
    assert v.to_json()["family"] == name + " (custom)"
    cw5 = lt.CW(5).fingerprint()
    assert v.tensor_fingerprint != cw5 and v.tensor_fingerprint["shape"] == [52, 52, 52]


def test_spoof_file_from_review_rejected():
    # the reviewer's spoof.json: an honest CW_50 certificate renamed "CW(5)" + no-break space
    res = lt.laser_bound(_reversed(lt.CW(50), "x"), omega="9/4", level=2)
    d = res.certificate.to_json()
    d["family"]["name"] = "CW(5)\u00a0"
    v = _check(d)
    assert not v.ok and v.family is None


def test_embedded_builtin_tensor_named_truthfully():
    c = next(c for c in certificates() if c.family.name == "CW(5)" and c.limit == 8 and c.mode == "full")
    d = c.to_json()
    d["tensor"] = lt.CW(5).to_json()
    d["tensor_levels"] = [0, 1, 1, 1, 1, 1, 2]
    v = _check(d)
    assert v.ok and v.family.name == "CW(5)" and v.omega_upper_bound is not None
    for name in ("CW(5) (custom)", "my CW (custom)"):
        d2 = copy.deepcopy(d)
        d2["family"]["name"] = name
        assert not _check(d2).ok
    d2 = copy.deepcopy(d)
    d2["family"]["rank_upper"] = 1
    d2["assumed_rank_upper"] = 1
    assert not _check(d2).ok


def test_fingerprint_in_results_and_cli(big_custom, tmp_path, capsys):
    fp = big_custom.tensor_fingerprint
    assert fp == _reversed(lt.CW(50), "other name").fingerprint()  # name-independent
    assert big_custom.to_json()["tensor"] == fp
    w = lt.laser_bound(lt.W(), omega="9/4", level=16)
    assert w.tensor_fingerprint == lt.W().fingerprint()
    from lasertensor.cli import main

    p = big_custom.save(tmp_path / "c.json")
    assert main(["verify", str(p)]) == 0
    out = capsys.readouterr().out
    assert "big (custom)" in out and fp["sha256"] in out


def test_builtin_with_tensor_levels_only_rejected():
    c = next(c for c in certificates() if c.family.name == "CW(5)")
    d = c.to_json()
    d["tensor_levels"] = [0, 1, 1, 1, 1, 1, 2]
    v = _check(d)
    assert not v.ok and "tensor_levels" in v.error["message"]


def test_from_decomposition_on_builtin_tensor_gives_builtin():
    fam = lt.LevelDecomposition.symmetric(lt.CW(4), [0, 1, 1, 1, 1, 2]).laser_family("whatever")
    assert fam.name == "CW(4)" and fam.rank_status == "proved" and fam.tensor is None
    with pytest.raises(lt.NotLaserReady, match="already proved"):
        lt.LevelDecomposition.symmetric(lt.CW(4), [0, 1, 1, 1, 1, 2]).laser_family("x", rank_upper=7)


def test_custom_names_are_cleaned_or_replaced():
    T = _reversed(lt.CW(2), "a\u2297b")  # tensor-product sign becomes (x)
    assert lt.laser_bound(T, omega="9/4", level=2).family.name == "a(x)b (custom)"
    T.name = "evil\u200bname"  # an unusable display name is replaced, never refused (round 4)
    assert lt.laser_bound(T, omega="9/4", level=2).family.name == "tensor (custom)"


# ------------------------------------------------------------------ levels
@pytest.mark.parametrize(
    "levels",
    [
        [0, -1, -1, -1, -1, -1, -2],
        [1, 2, 2, 2, 2, 2, 3],
        [0, 1, 1, 1, 1, 1, "2"],
        [0, 1, 1, 1, 1, 1, 2.0],
        [0, 1, 1, 1, 1, 1, True],
    ],
)
def test_bad_levels_raise_clean_errors(levels):
    T = _reversed(lt.CW(5), "r5")
    with pytest.raises(lt.NotLaserReady):
        lt.laser_bound(T, omega="9/4", level=2, levels=levels)


@pytest.mark.parametrize("levels", [[0, -1, -1, -1, -1, -1, -2], [0, 1, 1, 1, 1, 1, "2"], "abc", None, [[0]], 5])
def test_verify_never_raises_on_bad_levels(levels):
    res = lt.laser_bound(_reversed(lt.CW(5), "r5"), omega="9/4", level=2)
    d = res.certificate.to_json()
    d["tensor_levels"] = levels
    assert not _check(d).ok


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.__setitem__("tensor", "not a tensor"),
        lambda d: d.__setitem__("tensor", {"format": "lasertensor.tensor/1", "shape": [2, 2], "entries": [[0, 0, 0, "1"]]}),
        lambda d: d.__setitem__("rank_decomposition", "x"),
        lambda d: d.__setitem__("rank_decomposition", [[[1], [2]]]),
        lambda d: d["nodes"].__setitem__("2:top", {"labels": 1, "factors": 2, "support": 3, "probabilities": 4}),
    ],
)
def test_verify_never_raises_on_garbage(mutate):
    res = lt.laser_bound(_reversed(lt.CW(5), "r5"), omega="9/4", level=2)
    d = res.certificate.to_json()
    mutate(d)
    assert not _check(d).ok


# ------------------------------------------------------------- rate bounds
def test_rate_bounds_inconsistent_omega_raises_when_strict():
    with pytest.raises(lt.InconsistentBounds, match="omega = 3 is impossible"):
        lt.rate_bounds(lt.W(), "3", strict=True)


def test_rate_bounds_directions_for_W():
    b = lt.rate_bounds(lt.W(), "2.371339")
    lo, hi = b.interval  # if omega = 2.371339 exactly
    assert lo == pytest.approx(0.414293282739670) and hi == pytest.approx(1 / 2.371339)
    # if only omega <= 2.371339 is known, 1/omega is no longer an upper bound
    lo2, hi2 = b.interval_under("omega<=x")
    assert lo2 == lo and hi2 > 0.4271048
    _, up = b.under("omega<=x")
    assert up.validity == "any"
    # if only omega >= 2.371339 is known, the laser lower bound does not apply
    lo3, hi3 = b.interval_under("omega>=x")
    assert lo3 == 0.0 and hi3 == hi
    kinds = {(c.method, c.validity) for c in b.candidates}
    assert ("log2 R~(W)/omega, R~(W) = 2", "omega>=x") in kinds
    assert all(c.inputs.startswith("valid ") for c in b.candidates)
    j = b.to_json()
    assert j["if_omega_at_most"]["upper"]["validity"] == "any"
    assert "exactly" in repr(b)


@pytest.mark.parametrize("bad", ["1", "3/2", "7/2", "4"])
def test_omega_outside_2_3_rejected(bad):
    S = lt.matmul(2).support
    for call in (
        lambda: lt.rate_bounds(lt.W(), bad),
        lambda: rates.sandwich(1, 2, bad),
        lambda: rates.support_lower_bound(S, [1] * len(S), bad),
        lambda: rates.group_algebra_rate([1, 1, 2], bad),
    ):
        with pytest.raises(lt.InvalidOmega):
            call()


def test_support_lower_bound_zero_weights():
    S = lt.W().support
    with pytest.raises(lt.InvalidTensor, match="total weight 0"):
        rates.support_lower_bound(S, [0, 0, 0], "9/4")


# ------------------------------------------------------------ group names
def test_group_algebra_names():
    assert lt.parse_name("A4") == lt.null_algebra(4)
    G = lt.parse_name("C[A4]")
    assert G.shape == (12, 12, 12) and G.nnz == 144 and G.is_cyclically_symmetric()
    for r in lt.catalogue(family="group"):
        T = lt.parse_name(r["tensor"])
        assert r["tensor"].startswith("C[") and T.shape[0] == int(r["format"].split("^")[0])
    assert lt.lookup("grpA5")["tensor"] == "C[A5]"
    # an abelian group algebra is a unit tensor after Fourier: same flattening ranks
    assert lt.group_algebra("C4").flattening_ranks() == (4, 4, 4)
    assert lt.group_algebra("Q8").nnz == 64 and lt.group_algebra("D8").nnz == 64
    assert lt.group_algebra("S_3").shape == (6, 6, 6) and not lt.group_algebra("S_3").is_symmetric()
