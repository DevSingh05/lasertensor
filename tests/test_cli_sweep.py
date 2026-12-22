import json

import lasertensor as lt
from lasertensor.cli import main


def run(capsys, *args):
    code = main(list(args))
    return code, capsys.readouterr().out


def test_cli_rate_json(capsys):
    code, out = run(capsys, "rate", "W", "--level", "16", "--json")
    d = json.loads(out)
    assert code == 0 and d["ok"] and d["verified"]
    assert d["rate_lower"]["rational"] == "213552411994547/500000000000000"
    assert d["levels"][-1]["rate_lower"]["lower"] == "0.427104823989094"


def test_cli_verify_and_save(capsys, tmp_path):
    p = tmp_path / "cert.json"
    code, _ = run(capsys, "rate", "CW3", "--level", "4", "--source", "search", "--save", str(p))
    assert code == 0 and p.exists()
    code, out = run(capsys, "verify", str(p), "--json")
    d = json.loads(out)
    assert code == 0 and d["ok"] and d["certificates"][0]["verified"]


def test_cli_legall_and_cw90(capsys):
    code, out = run(capsys, "legall", "--q", "5", "--level", "4", "--rho", "2.3729269", "--json")
    d = json.loads(out)
    assert code == 0 and d["omega_upper_bound"] == "23729269/10000000"
    code, out = run(capsys, "cw90", "--q", "6", "--level", "2", "--json")
    assert json.loads(out)["float"] == 2.375477


def test_cli_errors_are_json(capsys):
    code, out = run(capsys, "rate", "notatensor", "--json")
    d = json.loads(out)
    assert code == 2 and d["ok"] is False and d["error"]["code"] and d["error"]["hint"]
    code, out = run(capsys, "rate", "W", "--omega", "abc", "--json")
    assert code == 2 and json.loads(out)["error"]["message"]


def test_cli_info_bounds_catalogue(capsys):
    code, out = run(capsys, "info", "CW3", "--json")
    d = json.loads(out)
    assert d["shape"] == [5, 5, 5] and d["symmetric"]
    code, out = run(capsys, "bounds", "A4", "--json")
    assert json.loads(out)["lower"]["value"]["lower"] == "1.0000000000"
    code, out = run(capsys, "catalogue", "tr4", "--json")
    assert json.loads(out)["rows"][0]["lower"] == "0.8400087205"


def test_cli_tensor_file(capsys, tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps(lt.CW(2).to_json()), encoding="utf-8")
    code, out = run(capsys, "rate", str(p), "--level", "2", "--json")
    assert code == 0 and json.loads(out)["verified"]


def test_sweep():
    rows = lt.sweep(["CW1", "CW2", "W", "unit3"], omega="9/4", level=4)
    assert [r["tensor"] for r in rows[:2]] == ["CW(2)", "CW(1)"]
    bad = [r for r in rows if not r["ok"]]
    assert len(bad) == 1 and bad[0]["input"] == "'unit3'" and bad[0]["error"]["hint"]
    rows = lt.sweep([lt.cw(2), lt.cw(3)], method="rates", workers=2)
    assert all(r["ok"] for r in rows) and rows[0]["rate_lower"] > rows[1]["rate_lower"] - 1
