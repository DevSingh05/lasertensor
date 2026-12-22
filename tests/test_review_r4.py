"""Regression tests from the fourth pre-release review."""

import json
import threading
from pathlib import Path

import pytest

import lasertensor as lt
from lasertensor.cli import main
from lasertensor.laser.family import LaserFamily

ROOT = Path(__file__).resolve().parents[1]
PERM = [3, 1, 2, 0]


def permuted_cw2(name):
    R = [[1 if j == p else 0 for j in range(4)] for p in PERM]
    T = lt.CW(2).restrict(R, R, R)
    T.name = name
    return T


BAD_NAMES = ["x" * 100, "naïve", "W⊗W\u200b", "  ", "", "a\nb", "a  b", None]


# A ----------------------------------------------------------- names never change bounds
def test_bounds_do_not_depend_on_name():
    ref = lt.rate_bounds(permuted_cw2("ok"))
    assert ref.tensor == "ok (custom)" and ref.interval[0] > 0.85
    for name in BAD_NAMES:
        b = lt.rate_bounds(permuted_cw2(name))
        assert b.interval == ref.interval, name
        assert b.tensor == "tensor (custom)" and b.fingerprint == ref.fingerprint


def test_laser_bound_never_refuses_because_of_name():
    ref = lt.laser_bound(permuted_cw2("ok"), level=4)
    for name in BAD_NAMES:
        r = lt.laser_bound(permuted_cw2(name), level=4)
        assert r.verified and r.exact == ref.exact and r.family.name == "tensor (custom)"
    from lasertensor.laser.api import resolve_family

    fam = resolve_family(permuted_cw2("ok"), levels=[0, 1, 1, 2])
    assert fam.name == "ok (custom)"


def test_sanitised_certificate_round_trips_and_file_names_stay_strict(tmp_path):
    r = lt.laser_bound(permuted_cw2("x" * 100), level=2)
    d = r.certificate.to_json()
    assert d["family"]["name"] == "tensor (custom)"
    c = lt.Certificate.from_json(json.loads(json.dumps(d)))
    assert lt.verify(c).ok
    d["family"]["name"] = "naïve (custom)"
    assert not lt.verify(lt.Certificate.from_json(d)).ok


def test_custom_label_never_raises():
    from lasertensor.laser.family import custom_label

    for name in BAD_NAMES + [5, b"W"]:
        assert custom_label(name) == "tensor (custom)"
    assert custom_label("myT (custom) (custom)") == "myT (custom)"
    assert custom_label("A⊗B") == "A(x)B (custom)"


# nits ------------------------------------------------------------------------
def test_one_sided_inconsistency_reported(capsys):
    b = lt.rate_bounds("A3", "3")
    assert b.inconsistent_under("omega>=x") and not b.inconsistent_under("omega<=x")
    d = b.to_json()
    assert d["inconsistent_if_omega_at_least"] is True and d["inconsistent_if_omega_at_most"] is False
    assert main(["bounds", "A3", "--omega", "3"]) == 1
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if "if only omega >= 3" in ln)
    assert "INCONSISTENT: so omega < 3" in line
    line = next(ln for ln in out.splitlines() if "if only omega <= 3" in ln)
    assert "INCONSISTENT" not in line


def test_rate_bounds_methods_use_package_precision():
    from flint import ctx

    b = lt.rate_bounds("cw3", use_laser=False)
    ref = (b.interval, b.interval_under("omega<=x"), repr(b), b.inconsistent_under("omega>=x"))
    old = ctx.prec
    try:
        ctx.prec = 10
        got = (b.interval, b.interval_under("omega<=x"), repr(b), b.inconsistent_under("omega>=x"))
        assert ctx.prec == 10
    finally:
        ctx.prec = old
    assert got == ref


def test_precision_is_restored_across_threads():
    from flint import ctx

    from lasertensor._numbers import precision

    seen = []

    def work():
        for _ in range(50):
            with precision():
                seen.append(ctx.prec)

    old = ctx.prec
    ts = [threading.Thread(target=work) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert ctx.prec == old and set(seen) == {max(old, 256)}
    with precision(), precision(64):  # nested and re-entrant; never lowers
        assert ctx.prec == max(old, 256)


def test_omega_upper_bound_and_cw90_validate(capsys):
    with pytest.raises(lt.NotLaserReady, match="power of two"):
        lt.omega_upper_bound(lt.CW(5), 3)
    for args in (["legall", "--level", "3", "--json"], ["cw90", "--q", "0", "--json"]):
        assert main(args) == 2
        err = json.loads(capsys.readouterr().out)["error"]
        assert err["hint"] and err["code"] == "not_laser_ready"


@pytest.mark.parametrize("cmd", ["info", "bounds", "rate"])
def test_missing_file_message(capsys, cmd, tmp_path):
    assert main([cmd, str(tmp_path / "nonexist.json"), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["message"].startswith("file not found")


@pytest.mark.parametrize("name", ["CW(05)", "CW05", "cw(03)", "tr04", "C[x]/x^04"])
def test_noncanonical_numbers_rejected(name):
    with pytest.raises(lt.NotLaserReady):
        LaserFamily.by_name(name)
    with pytest.raises(lt.InvalidTensor):
        lt.parse_name(name.replace("C[x]/x^", "tr"))


def test_canonical_numbers_still_parse():
    assert LaserFamily.by_name("CW(10)").name == "CW(10)"
    assert lt.parse_name("matmul(2,10,2)").shape == (20, 20, 4)
    with pytest.raises(lt.InvalidTensor):
        lt.parse_name("matmul(2,02,2)")


def test_readme_and_sdist_settings():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "about 25 s" in readme and "`bounds` found" in readme
    py = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"docs/preview.md"' in py and '"ruff==' in py
