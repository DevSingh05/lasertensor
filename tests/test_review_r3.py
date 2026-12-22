"""Regression tests from the third pre-release review."""

import gzip
import json
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

import lasertensor as lt
from lasertensor import families as F
from lasertensor import rates
from lasertensor.bundled import certificates
from lasertensor.cli import main
from lasertensor.laser.family import LaserFamily

ROOT = Path(__file__).resolve().parents[1]


def run_cli(args, capsys):
    code = main(args)
    return code, capsys.readouterr().out


# 1 ---------------------------------------------------------- pair transfer only at 9/4
def test_pair_transfer_only_at_9_4():
    assert float(rates.pair_transfer(3, "9/4").mid()) == pytest.approx(0.427104823989094 + 1.584962500721156 / 3)
    with pytest.raises(lt.InvalidOmega, match="only for omega = 9/4"):
        rates.pair_transfer(3, "2.371339")


@pytest.mark.parametrize("name", ["cw2", "cw3", "cw4", "CW1", "CW2", "CW3", "CW4", "CW5"])
def test_no_contradiction_at_2_371339(name):
    b = lt.rate_bounds(name, "2.371339", use_laser=False)
    assert not b.inconsistent
    assert not any("pair transfer" in c.method for c in b.candidates)


def test_pair_transfer_marked_as_9_4_only():
    b = lt.rate_bounds("cw3", "9/4", use_laser=False)
    pt = [c for c in b.candidates if "pair transfer" in c.method]
    assert pt and all(c.validity == "omega=x" for c in pt)
    lo, _ = b.under("omega<=x")
    assert lo is None or "pair transfer" not in lo.method


# 2 ---------------------------------------------------------- inconsistency is a flag
def test_inconsistent_flag_at_omega_3(capsys):
    b = lt.rate_bounds(lt.W(), "3")
    assert b.inconsistent and "INCONSISTENT" in repr(b)
    lo, hi = b.under("omega<=x")
    assert Fraction(1, 3) < float(lo.value.lower()) < 0.37 and hi.validity == "any"
    assert not b.inconsistent_under("omega<=x")
    assert b.to_json()["inconsistent"] is True
    with pytest.raises(lt.InconsistentBounds):
        lt.rate_bounds(lt.W(), "3", strict=True)
    code, out = run_cli(["bounds", "W", "--omega", "3"], capsys)
    assert code == 1 and "INCONSISTENT" in out and "impossible" in out


# 3, 4 ------------------------------------------------------- CLI robustness
@pytest.mark.parametrize("content", [b"[]", b"[1]", b'"x"', b"{", b"\x1f\x8bnot gzip", b'{"format": "x"}'])
def test_verify_bad_files_fail_cleanly(tmp_path, capsys, content):
    p = tmp_path / "c.json"
    p.write_bytes(content)
    code, out = run_cli(["verify", str(p), "--json"], capsys)
    data = json.loads(out)
    assert code == 1 and data["ok"] is False


def test_verify_directory_and_missing_file(tmp_path, capsys):
    for path in (str(tmp_path), str(tmp_path / "missing.json")):
        code, out = run_cli(["verify", path, "--json"], capsys)
        assert code == 1 and json.loads(out)["ok"] is False


def test_empty_list_rejected_by_loader(tmp_path):
    p = tmp_path / "e.json"
    p.write_text("[]", encoding="utf-8")
    with pytest.raises(lt.CertificateError, match="empty"):
        lt.load_certificates(p)
    g = tmp_path / "e.json.gz"
    g.write_bytes(gzip.compress(b"[]"))
    with pytest.raises(lt.CertificateError):
        lt.load_certificates(g)


@pytest.mark.parametrize(
    "args",
    [
        ["rate", "W", "--level", "0"],
        ["rate", "tr0"],
        ["rate", "W", "--level", "6"],
        ["rate", "W", "--rho", "3/2"],
        ["bounds", "W", "--omega", "1"],
        ["rate", "CW(5"],
        ["info", "nonsense!!"],
    ],
)
def test_cli_errors_are_json(capsys, args):
    code, out = run_cli([*args, "--json"], capsys)
    data = json.loads(out)
    assert code == 2 and data["ok"] is False and data["error"]["message"]


def test_cli_catch_all(monkeypatch, capsys):
    import lasertensor.cli as cli

    def boom(a):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(cli, "cmd_info", boom)
    code, out = run_cli(["info", "W", "--json"], capsys)
    assert code == 2 and json.loads(out)["error"]["code"] == "RuntimeError"


def test_api_validates_level_and_params():
    for kw in (dict(level=0), dict(level=6), dict(level=-2), dict(level=True), dict(level=2.0)):
        with pytest.raises(lt.NotLaserReady, match="power of two"):
            lt.laser_bound("W", **kw)
    with pytest.raises(lt.NotLaserReady, match="k must be"):
        lt.laser_bound("tr0")
    for bad in ("CW(0)", "cw0"):
        with pytest.raises(lt.NotLaserReady):
            LaserFamily.by_name(bad)


# 5 ---------------------------------------------------------- unverified -> exit 1; rho checked first
def test_rate_exit_1_when_unverified(monkeypatch, capsys):
    import lasertensor.laser.api as api
    from lasertensor.laser.verify import Verification

    monkeypatch.setattr(api, "verify", lambda c: Verification(False, c, error={"code": "x", "message": "m", "hint": ""}))
    code, out = run_cli(["rate", "W", "--level", "4", "--source", "search", "--json"], capsys)
    assert code == 1 and json.loads(out)["verified"] is False


def test_invalid_rho_rejected_before_search(monkeypatch):
    import lasertensor.laser.api as api

    def no_search(*a, **k):
        raise AssertionError("search must not run")

    monkeypatch.setattr(api, "search", no_search)
    for rho in ("3/2", "7/2", 2.25):
        with pytest.raises(lt.InvalidOmega):
            lt.laser_bound(lt.CW(5), rho=rho, level=2)


# 6 ---------------------------------------------------------- names never come from the tensor
def test_tensor_name_does_not_leak(capsys, tmp_path):
    T = lt.W()
    T.name = "CW(5)"
    b = lt.rate_bounds(T, use_laser=False)
    assert b.tensor == "W" and b.fingerprint == lt.W().fingerprint()
    rows = lt.sweep([T], method="rates", use_laser=False)
    assert rows[0]["tensor"] == "W" and rows[0]["fingerprint"] == lt.W().fingerprint()
    rows = lt.sweep([T], level=4)
    assert rows[0]["tensor"] == "W" and rows[0]["fingerprint"] == lt.W().fingerprint()
    p = tmp_path / "t.json"
    p.write_text(json.dumps(T.to_json()), encoding="utf-8")
    code, out = run_cli(["bounds", str(p)], capsys)
    assert code == 0 and out.startswith("W [") and "CW(5)" not in out
    U = lt.Tensor.from_support([(0, 0, 0), (1, 1, 1), (0, 1, 1)], (2, 2, 2), name="CW(5)")
    assert lt.rate_bounds(U, use_laser=False).tensor == "CW(5) (custom)"


# 7 ---------------------------------------------------------- level must be a power of two
def test_level_6_rejected():
    with pytest.raises(lt.NotLaserReady):
        lt.laser_bound("W", level=6)
    assert lt.laser_bound("W", level=4).certificate.levels == [1, 2, 4]


# 8 ---------------------------------------------------------- sweep never raises per tensor
def test_sweep_rows_and_arguments():
    with pytest.raises(lt.InvalidOmega, match="not an exact rational"):
        lt.sweep(["W"], omega=2.25)
    with pytest.raises(lt.InvalidOmega):
        lt.sweep(["W"], method="rates", omega="7/2")
    rows = lt.sweep(["W", "tr0", object(), "nonsense!!"], level=2, sort_by=None)
    assert rows[0]["ok"] and [r["ok"] for r in rows[1:]] == [False, False, False]
    assert all(r["error"]["message"] for r in rows[1:])
    rows = lt.sweep(["W", "tr0"], method="rates", use_laser=False, sort_by=None)
    assert rows[0]["ok"] and not rows[1]["ok"]


# 9 ---------------------------------------------------------- precision is local
def test_import_does_not_change_global_precision():
    code = "from flint import ctx; ctx.prec = 80; import lasertensor as lt; lt.laser_bound('W', level=4); print(ctx.prec)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "80"


def test_results_independent_of_caller_precision():
    from flint import ctx

    def results():
        c = next(c for c in certificates() if c.family.name == "CW(5)" and c.limit == 8 and c.mode == "full")
        v = lt.verify(c).to_json()["best"]
        r = lt.laser_bound("W", omega="9/4", level=16)
        b = lt.rate_bounds("cw3", use_laser=False).to_json()
        return v, r.exact, r.claim, b

    old = ctx.prec
    try:
        ref = results()
        ctx.prec = 53
        low = results()
        assert ctx.prec == 53
    finally:
        ctx.prec = old
    assert low == ref


# 10 --------------------------------------------------------- README renders
def test_readme_table_is_contiguous_and_links_absolute():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| Result | Source"))
    end = start
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    table = "\n".join(lines[start:end])
    assert "test_strassen_rank_7" in table and "test_paper1_intermediate_levels" in table
    assert text.index("2.371339 is the bound in the SODA 2025") > text.index(table)
    for target in re.findall(r"\]\(([^)]+)\)", text):
        assert target.startswith("https://"), target


# nits -------------------------------------------------------------------------
def test_power_one_is_a_copy():
    T = lt.W()
    P = T.power(1)
    assert P == T and P is not T and T.name == "W" and P.name == "W"
    P.name = "other"
    assert T.name == "W"


def test_format_hint():
    with pytest.raises(lt.CertificateError) as e:
        lt.Certificate.from_json({"format": "nope"})
    assert "from_paper_run" in e.value.hint and "load_paper_certificates" not in e.value.hint


@pytest.mark.parametrize("name", ["CW(5", "CW5)", "cw(3", "CW((5))", "tr", "C[x]/x^"])
def test_by_name_rejects_unbalanced(name):
    with pytest.raises(lt.NotLaserReady):
        LaserFamily.by_name(name)


def test_rank_data_with_builtin_name_rejected():
    with pytest.raises(lt.NotLaserReady, match="built in"):
        lt.laser_bound("CW5", level=2, rank_upper=7)
    with pytest.raises(lt.NotLaserReady, match="built in"):
        lt.laser_bound("W", level=2, rank_decomposition=[([1, 0], [1, 0], [1, 0])])
    with pytest.raises(lt.NotLaserReady, match="built in"):
        lt.laser_bound(lt.CW(5), level=2, rank_upper=9)


def test_assumed_rank_below_flattening_rank_rejected():
    n = 5
    R = [[1 if i == n - 1 - j else 0 for j in range(n)] for i in range(n)]
    T = lt.CW(3).restrict(R, R, R)
    T.name = "rev"
    with pytest.raises(lt.NotLaserReady, match="flattening rank"):
        lt.laser_bound(T, level=2, rank_upper=4)
    assert lt.laser_bound(T, level=2, rank_upper=5).verified


def test_new_rate_bounds():
    b = lt.rate_bounds(lt.matmul(1, 2, 3))
    assert b.interval == (0.5, 0.5) and b.lower.validity == "any"
    b = lt.rate_bounds("C[C3]", "9/4", use_laser=False)
    v = 1.584962500721156 / 2.25
    assert b.interval[0] == pytest.approx(v) and b.interval[1] == pytest.approx(v)
    assert b.lower.validity == "omega=x"
    assert lt.rate_bounds("C[C3]", "2.371339", use_laser=False).interval[0] == 0.0  # formula used only under (S)
    U = lt.Tensor.from_support([(0, 0, 0), (1, 1, 1), (0, 1, 1)], (2, 2, 2))
    b = lt.rate_bounds(U, use_laser=False)
    assert b.upper.method.startswith("flattening cap") and b.interval[1] == 0.5


def test_group_degree_tables():
    for g in ["C3", "C4", "S_3", "D8", "Q8", "A4", "S_4", "A5", "D12", "D10"]:
        assert sum(d * d for d in F.group_degrees(g)) == lt.group_algebra(g).shape[0]


def test_bounds_text_states_assumptions(capsys):
    code, out = run_cli(["bounds", "W"], capsys)
    assert code == 0 and "if omega = 9/4 exactly" in out and "if only omega <= 9/4" in out
    assert "valid if omega >= 9/4" in out


@pytest.mark.skipif(not (ROOT / ".github").is_dir(), reason="needs the git checkout (.github is not in the sdist)")
def test_packaging_metadata():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"scripts"' in text and 'license = "MIT AND CC-BY-4.0"' in text
    for wf in (ROOT / ".github/workflows").glob("*.yml"):
        y = wf.read_text(encoding="utf-8")
        assert re.search(r"^permissions:\n  contents: read", y, re.M), wf
        for use in re.findall(r"uses: (\S+)", y):
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), use
    assert "ruff format --check" in (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")


def test_schemas_validate_certificates_locally():
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    cs = json.loads((ROOT / "schema/certificate.schema.json").read_text(encoding="utf-8"))
    ts = json.loads((ROOT / "schema/tensor.schema.json").read_text(encoding="utf-8"))
    assert cs["$id"].startswith("https://raw.githubusercontent.com/DevSingh05/lasertensor/main/schema/")
    reg = referencing.Registry().with_resources([(s["$id"], referencing.Resource.from_contents(s)) for s in (cs, ts)])
    val = jsonschema.Draft202012Validator(cs, registry=reg)
    for c in certificates()[:3]:
        val.validate(c.to_json())
    n = 5
    R = [[1 if i == n - 1 - j else 0 for j in range(n)] for i in range(n)]
    T = lt.CW(3).restrict(R, R, R)
    T.name = "rev"
    d = lt.laser_bound(T, level=2).certificate.to_json()
    val.validate(d)
    d["tensor"] = {"shape": "bad"}
    with pytest.raises(jsonschema.ValidationError):
        val.validate(d)
    assert Fraction(d["rho"]) == Fraction(9, 4)
