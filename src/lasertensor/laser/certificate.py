"""Certificates for Le Gall's recursion: rational witnesses, JSON in and out.

A certificate stores, for every interior block and every top level, a node::

    {"labels": [[leg, level], ...],          # sorted
     "factors": ["p/q", ...],                # positive; Q(u) ∝ prod_i f(i, u_i)
     "support": [[a, b, c], ...],            # the sub-blocks, sorted
     "probabilities": ["p/q", ...]}          # the law P on the support

Nothing in a certificate is trusted: :func:`lasertensor.laser.verify.verify`
rebuilds supports and leaf values from the family, checks every witness with
exact rationals, and evaluates entropies in Arb ball arithmetic.

Schema: ``schema/certificate.schema.json``.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .._numbers import frac_str, to_fraction
from ..errors import CertificateError
from .family import LaserFamily

CERT_FORMAT = "lasertensor.certificate/1"


@dataclass
class Node:
    labels: list[tuple[int, int]]
    factors: list[Fraction]
    support: list[tuple[int, int, int]]
    probabilities: list[Fraction]

    def to_json(self) -> dict[str, Any]:
        return {"labels": [list(x) for x in self.labels], "factors": [frac_str(f) for f in self.factors],
                "support": [list(s) for s in self.support],
                "probabilities": [frac_str(p) for p in self.probabilities]}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Node:
        try:
            return cls([tuple(x) for x in d["labels"]], [Fraction(f) for f in d["factors"]],  # type: ignore[misc]
                       [tuple(s) for s in d["support"]],  # type: ignore[misc]
                       [Fraction(p) for p in d["probabilities"]])
        except (KeyError, ValueError, ZeroDivisionError) as e:
            raise CertificateError(f"malformed node: {e}", "each node needs labels, factors, support, probabilities") from e


@dataclass
class Certificate:
    family: LaserFamily
    rho: Fraction
    levels: list[int]
    nodes: dict[str, Node]
    mode: str = "full"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def limit(self) -> int:
        return max(self.levels)

    def truncate(self, level: int) -> Certificate:
        """Copy keeping only powers <= level."""
        levels = [m for m in self.levels if m <= level]
        nodes = {k: Node(list(v.labels), list(v.factors), list(v.support), list(v.probabilities))
                 for k, v in self.nodes.items() if int(k.split(":")[0]) <= level}
        return Certificate(self.family, self.rho, levels, nodes, self.mode, dict(self.meta))

    def to_json(self) -> dict[str, Any]:
        return {"format": CERT_FORMAT, "kind": "legall-recursion", "family": self.family.to_json(),
                "rho": frac_str(self.rho), "levels": list(self.levels), "mode": self.mode,
                "meta": dict(self.meta), "nodes": {k: n.to_json() for k, n in self.nodes.items()}}

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Certificate:
        if d.get("format") != CERT_FORMAT:
            raise CertificateError(f"unknown certificate format {d.get('format')!r}",
                                   f"expected {CERT_FORMAT!r}; paper files load with load_paper_certificates()")
        return cls(LaserFamily.from_json(d["family"]), to_fraction(str(d["rho"])), [int(m) for m in d["levels"]],
                   {k: Node.from_json(v) for k, v in d["nodes"].items()}, d.get("mode", "full"), d.get("meta", {}))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        text = json.dumps(self.to_json(), separators=(",", ":"))
        if p.suffix == ".gz":
            p.write_bytes(gzip.compress(text.encode(), mtime=0))
        else:
            p.write_text(text)
        return p

    @classmethod
    def load(cls, path: str | Path) -> Certificate:
        return cls.from_json(_read_json(path))


def _read_json(path: str | Path) -> Any:
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


def load_certificates(path: str | Path) -> list[Certificate]:
    """Load one certificate or a JSON list of them (.json or .json.gz)."""
    data = _read_json(path)
    if isinstance(data, list):
        return [Certificate.from_json(d) for d in data]
    return [Certificate.from_json(data)]


def save_certificates(certs: list[Certificate], path: str | Path) -> Path:
    p = Path(path)
    text = json.dumps([c.to_json() for c in certs], separators=(",", ":"))
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        p.write_text(text)
    return p


# ------------------------------------------------------------ paper formats
def from_paper_run(run: dict[str, Any], family: LaserFamily, source: str = "") -> Certificate:
    """Convert one run of the papers' ``cw_certificates.json`` / ``truncated_cert.json``."""
    limit = int(run["limit"])
    levels = [m for m in (1, 2, 4, 8, 16, 32) if m <= limit]
    nodes = {}
    for key, nd in run["nodes"].items():
        m, rest = key.split(":", 1)
        nodes[f"{int(m)}:{_norm_key(rest)}"] = Node.from_json(nd)
    return Certificate(family, to_fraction(str(run["rho"])), levels, nodes, run.get("mode", "full"),
                       {"source": source, "converted_from": "paper format"})


def _norm_key(rest: str) -> str:
    if rest == "top":
        return "top"
    t = tuple(int(x) for x in rest.strip("()").split(","))
    return str(t)


def node_key(m: int, t: tuple[int, int, int] | None) -> str:
    return f"{m}:top" if t is None else f"{m}:{t}"


def cw2_to_W(cert: Certificate) -> Certificate:
    """Re-express a CW(2) certificate as a W certificate (W^(x)2m has CW_2^(x)m's blocks).

    Levels double; one extra node, the uniform top witness at W level 1, is added.
    """
    if cert.family.name != "CW(2)" or cert.family.edges != (1, 2, 1):
        raise CertificateError("not a CW(2) certificate", "only CW(2) certificates convert to W")
    W = LaserFamily.W()
    nodes = {}
    for key, nd in cert.nodes.items():
        m, rest = key.split(":", 1)
        nodes[f"{2 * int(m)}:{rest}"] = nd
    S1 = W.support(1)
    labels = sorted({(i, x) for s in S1 for i, x in enumerate(s)})
    nodes["1:top"] = Node(labels, [Fraction(1)] * len(labels), S1, [Fraction(1, len(S1))] * len(S1))
    meta = dict(cert.meta, converted_from_family="CW(2)")
    return Certificate(W, cert.rho, [1] + [2 * m for m in cert.levels], nodes, cert.mode, meta)
