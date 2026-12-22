"""Command line: ``lasertensor <command> ... [--json]``.

Every command accepts ``--json`` for machine-readable output with stable keys.
Exit codes: 0 success; 1 the check ran and failed (unverified bound, invalid certificate,
no rows); 2 error (bad input). Errors print ``{"ok": false, "error": {"code", "message", "hint"}}``.
A TENSOR argument is a name (W, CW5, cw3, tr4, A2, unit3, matmul(2,2,2)) or a
path to a tensor JSON file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .errors import LaserTensorError


def _tensor(arg: str):  # noqa: ANN202
    from .errors import InvalidTensor
    from .families import parse_name
    from .tensor import Tensor

    p = Path(arg)
    if p.suffix in (".json", ".gz") or "/" in arg or "\\" in arg:
        if not p.is_file():
            raise InvalidTensor(f"file not found: {arg}", "pass a tensor JSON file (Tensor.to_json) or a name like CW5")
        if p.suffix == ".gz":
            raise InvalidTensor(f"{arg}: tensor files are plain JSON", "certificates (.json.gz) go to 'lasertensor verify'")
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise InvalidTensor(f"cannot read {arg}: {e}", "pass a UTF-8 tensor JSON file") from None
        return Tensor.from_json(text)
    return parse_name(arg)


def _emit(data: dict[str, Any], as_json: bool, text: str) -> None:
    if as_json:
        print(json.dumps(data, indent=2, default=str))
    else:
        print(text)


def cmd_rate(a: argparse.Namespace) -> dict[str, Any]:
    from .laser.api import laser_bound

    kw: dict[str, Any] = {"level": a.level, "mode": a.mode, "source": a.source, "time_budget": a.time_budget}
    kw["rho" if a.rho else "omega"] = a.rho or a.omega
    T = a.tensor if _is_family_name(a.tensor) else _tensor(a.tensor)
    res = laser_bound(T, **kw)
    if a.save:
        res.save(a.save)
    out = dict(res.to_json(), ok=res.verified)
    if a.save:
        out["certificate_path"] = a.save
    fp = res.tensor_fingerprint
    lines = [res.claim, f"verified: {res.verified}   source: {res.source}" + (f"   tensor: {_fp(fp)}" if fp else "")]
    for row in res.table():
        lines.append(f"  power {row['m']:>3}: log2 V >= {row['log2_value']['lower']}   r >= {row['rate_lower']['lower']}")
    if not res.verified and res.verification and res.verification.error:
        lines.append(f"error: {res.verification.error}")
    return {"data": out, "text": "\n".join(lines), "exit": 0 if res.verified else 1}


def _fp(fp: dict[str, Any]) -> str:
    return f"{'x'.join(map(str, fp['shape']))} nnz={fp['nnz']} sha256:{fp['sha256']}"


def _is_family_name(s: str) -> bool:
    from .laser.family import LaserFamily

    try:
        LaserFamily.by_name(s)
        return True
    except LaserTensorError:
        return False


def cmd_bounds(a: argparse.Namespace) -> dict[str, Any]:
    from .rates import rate_bounds

    b = rate_bounds(_tensor(a.tensor), a.omega)
    x = b.to_json()["omega"]
    lo, hi = b.interval
    text = [
        f"{b.tensor} [{_fp(b.fingerprint)}]" if b.fingerprint else b.tensor,
        f"  if omega = {x} exactly: {lo:.10f} <= r <= {hi:.10f}"
        + ("   INCONSISTENT: these contradict, so omega = x is impossible" if b.inconsistent else ""),
    ]
    if b.lower:
        text.append(f"    lower: {b.lower.method} ({b.lower.inputs}) [{b.lower.source}]")
    if b.upper:
        text.append(f"    upper: {b.upper.method} ({b.upper.inputs}) [{b.upper.source}]")
    for assumption, label, other in (
        ("omega<=x", f"if only omega <= {x}", f"omega > {x}"),
        ("omega>=x", f"if only omega >= {x}", f"omega < {x}"),
    ):
        l2, h2 = b.interval_under(assumption)
        bad = b.inconsistent_under(assumption)
        text.append(f"  {label}: {l2:.10f} <= r <= {h2:.10f}" + (f"   INCONSISTENT: so {other}" if bad else ""))
    return {"data": dict(b.to_json(), ok=not b.inconsistent), "text": "\n".join(text), "exit": 1 if b.inconsistent else 0}


def cmd_verify(a: argparse.Namespace) -> dict[str, Any]:
    from .errors import CertificateError
    from .laser.certificate import load_certificates
    from .laser.verify import verify

    try:
        certs = load_certificates(a.path)
    except CertificateError as e:
        return {
            "data": {"ok": False, "certificates": [], "error": e.to_dict()},
            "text": f"FAIL {a.path}: {e.message} (hint: {e.hint})",
            "exit": 1,
        }
    results = [verify(c, local_optimality=a.optimality) for c in certs]
    if not results:  # load_certificates refuses empty lists; keep the CLI safe regardless
        return {"data": {"ok": False, "certificates": []}, "text": "FAIL: no certificates in file", "exit": 1}
    rows = [r.to_json() for r in results]
    text = []
    for r in results:
        c = r.certificate
        if r.ok:
            name = r.family.name  # type: ignore[union-attr]
            b = r.best
            extra = (
                "  proves omega < rho"
                if r.omega_upper_bound is not None
                else "  omega < rho IF the user-supplied rank bound holds"
                if r.conditional_omega_upper_bound is not None
                else ""
            )
            text.append(
                f"OK   {name:>10} [{_fp(r.tensor_fingerprint)}] rho={c.rho} mode={c.mode} power={b.m}: "  # type: ignore[arg-type]
                f"log2 V >= {b.to_json()['log2_value']['lower']}, rate >= {b.to_json()['rate_lower']['lower']}{extra}"
            )
        else:
            text.append(f"FAIL {ascii(c.family.name):>10} rho={c.rho}: {r.error}")
    return {
        "data": {"ok": all(r.ok for r in results), "certificates": rows},
        "text": "\n".join(text),
        "exit": 0 if all(r.ok for r in results) else 1,
    }


def cmd_legall(a: argparse.Namespace) -> dict[str, Any]:
    from .families import CW
    from .laser.api import laser_bound
    from .laser.omega import omega_upper_bound

    if a.rho:
        res = laser_bound(CW(a.q), rho=a.rho, level=a.level, mode=a.mode)
    else:
        res = omega_upper_bound(CW(a.q), a.level, digits=a.digits, mode=a.mode)
    if a.save:
        res.save(a.save)
    b = res.omega_bound
    text = f"CW_{a.q}, power {a.level}, rho = {res.rho}: verified {res.verified}; " + (
        f"proves omega < {b} ({float(b):.7f})" if b else "does not prove omega < rho"
    )
    return {"data": dict(res.to_json(), ok=res.verified), "text": text, "exit": 0 if res.verified else 1}


def cmd_cw90(a: argparse.Namespace) -> dict[str, Any]:
    from .laser.cw90 import omega_bound

    r = omega_bound(a.q, a.level, a.digits)
    return {"data": dict(r, ok=True), "text": f"CW90 level {a.level}, q = {a.q}: omega < {r['float']} (verified)"}


def cmd_info(a: argparse.Namespace) -> dict[str, Any]:
    from .decomposition import find_level_decompositions, is_free, is_tight

    T = _tensor(a.tensor)
    decs = find_level_decompositions(T)
    data = {
        "ok": True,
        "name": T.name,
        "shape": list(T.shape),
        "nnz": T.nnz,
        "flattening_ranks": list(T.flattening_ranks()),
        "tight": is_tight(T),
        "free": is_free(T.support),
        "cyclically_symmetric": T.is_cyclically_symmetric(),
        "symmetric": T.is_symmetric(),
        "level_decompositions": [d.levels[0] for d in decs],
        "tensor": T.to_json(),
    }
    text = (
        f"{T.name}: shape {T.shape}, {T.nnz} terms, flattening ranks {T.flattening_ranks()}, "
        f"tight={data['tight']}, symmetric={data['symmetric']}, levels={data['level_decompositions'][:3]}"
    )
    return {"data": data, "text": text}


def cmd_catalogue(a: argparse.Namespace) -> dict[str, Any]:
    from .catalogue import catalogue

    rows = catalogue(a.id) if a.id else catalogue()
    text = "\n".join(
        f"{r['id']:>10}  {r['lower']} <= r <= {r['upper']}  [{r['status']}, input {r['input']}]  "
        f"{r['lower_method']} / {r['upper_method']}"
        for r in rows
    )
    return {"data": {"ok": bool(rows), "rows": rows}, "text": text or "no rows", "exit": 0 if rows else 1}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lasertensor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--json", action="store_true", help="machine-readable output")

    s = sub.add_parser("rate", help="laser lower bound on r(T), verified")
    s.add_argument("tensor")
    s.add_argument("--omega", default="9/4")
    s.add_argument("--rho", default=None, help="use this rho instead of omega")
    s.add_argument("--level", type=int, default=8, help="power of T (1, 2, 4, 8, 16...)")
    s.add_argument("--mode", default="full", choices=["full", "B"])
    s.add_argument("--source", default="auto", choices=["auto", "bundled", "search"])
    s.add_argument("--time-budget", type=float, default=None)
    s.add_argument("--save", default=None, help="write the certificate JSON here")
    common(s)
    s.set_defaults(fn=cmd_rate)

    s = sub.add_parser("bounds", help="best lower/upper bounds on r(T)")
    s.add_argument("tensor")
    s.add_argument("--omega", default="9/4")
    common(s)
    s.set_defaults(fn=cmd_bounds)

    s = sub.add_parser("verify", help="re-check a certificate file from scratch")
    s.add_argument("path")
    s.add_argument("--optimality", action="store_true", help="also run paper 1's local-optimality test")
    common(s)
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("legall", help="omega bound from Le Gall's recursion on CW_q")
    s.add_argument("--q", type=int, default=5)
    s.add_argument("--level", type=int, default=4)
    s.add_argument("--rho", default=None, help="check this rho instead of searching for the best")
    s.add_argument("--digits", type=int, default=7)
    s.add_argument("--mode", default="full", choices=["full", "B"])
    s.add_argument("--save", default=None)
    common(s)
    s.set_defaults(fn=cmd_legall)

    s = sub.add_parser("cw90", help="omega bound from Coppersmith-Winograd's closed forms")
    s.add_argument("--q", type=int, default=6)
    s.add_argument("--level", type=int, default=2, choices=[1, 2])
    s.add_argument("--digits", type=int, default=7)
    common(s)
    s.set_defaults(fn=cmd_cw90)

    s = sub.add_parser("info", help="shape, ranks, tightness, level decompositions")
    s.add_argument("tensor")
    common(s)
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("catalogue", help="paper 2's catalogue rows")
    s.add_argument("id", nargs="?")
    common(s)
    s.set_defaults(fn=cmd_catalogue)

    a = p.parse_args(argv)
    try:
        out = a.fn(a)
    except LaserTensorError as e:
        _emit({"ok": False, "error": e.to_dict()}, a.json, f"error [{e.code}]: {e.message}\nhint: {e.hint}")
        return 2
    except Exception as e:  # noqa: BLE001 - the CLI never prints a traceback: every failure is an error object
        err = {"code": type(e).__name__, "message": str(e), "hint": "check the arguments; see --help"}
        _emit({"ok": False, "error": err}, a.json, f"error [{type(e).__name__}]: {e}")
        return 2
    _emit(out["data"], a.json, out["text"])
    return int(out.get("exit", 0))


if __name__ == "__main__":
    sys.exit(main())
