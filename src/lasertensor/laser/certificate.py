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
from ..errors import CertificateError, LaserTensorError
from .family import LaserFamily

CERT_FORMAT = "lasertensor.certificate/1"


@dataclass
class Node:
    """Witness for one node: product-form factors (defining Q) and a law P on the node's support."""

    labels: list[tuple[int, int]]
    factors: list[Fraction]
    support: list[tuple[int, int, int]]
    probabilities: list[Fraction]

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict with rationals as strings."""
        return {
            "labels": [list(x) for x in self.labels],
            "factors": [frac_str(f) for f in self.factors],
            "support": [list(s) for s in self.support],
            "probabilities": [frac_str(p) for p in self.probabilities],
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Node:
        """Inverse of :meth:`to_json`."""
        try:
            return cls(
                [tuple(x) for x in d["labels"]],
                [Fraction(f) for f in d["factors"]],  # type: ignore[misc]
                [tuple(s) for s in d["support"]],  # type: ignore[misc]
                [Fraction(p) for p in d["probabilities"]],
            )
        except (KeyError, ValueError, ZeroDivisionError) as e:
            raise CertificateError(f"malformed node: {e}", "each node needs labels, factors, support, probabilities") from e


@dataclass
class Certificate:
    """Witnesses for one run of the recursion.

    ``family`` is informational: :func:`~lasertensor.laser.verify.verify` never
    trusts it. Built-in families (``W``, ``CW(q)``, ``cw(q)``, ``C[x]/x^k``) are
    rebuilt from their name; any other family must embed its ``tensor`` (JSON)
    and ``tensor_levels``, from which the family is rebuilt and checked.
    ``rank_decomposition`` (optional, list of ``[u, v, w]``) is checked exactly
    and proves an asymptotic-rank bound for custom tensors; ``assumed_rank_upper``
    is an unproved user input and only yields *conditional* omega bounds.
    """

    family: LaserFamily
    rho: Fraction
    levels: list[int]
    nodes: dict[str, Node]
    mode: str = "full"
    meta: dict[str, Any] = field(default_factory=dict)
    tensor: dict[str, Any] | None = None
    tensor_levels: list[int] | None = None
    rank_decomposition: list[Any] | None = None
    assumed_rank_upper: int | None = None

    @property
    def limit(self) -> int:
        """Largest power analysed."""
        return max(self.levels)

    def truncate(self, level: int) -> Certificate:
        """Copy keeping only powers <= level."""
        levels = [m for m in self.levels if m <= level]
        nodes = {
            k: Node(list(v.labels), list(v.factors), list(v.support), list(v.probabilities))
            for k, v in self.nodes.items()
            if int(k.split(":")[0]) <= level
        }
        return Certificate(
            self.family,
            self.rho,
            levels,
            nodes,
            self.mode,
            dict(self.meta),
            self.tensor,
            self.tensor_levels,
            self.rank_decomposition,
            self.assumed_rank_upper,
        )

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict in the ``lasertensor.certificate/1`` format."""
        out: dict[str, Any] = {
            "format": CERT_FORMAT,
            "kind": "legall-recursion",
            "family": self.family.to_json(),
            "rho": frac_str(self.rho),
            "levels": list(self.levels),
            "mode": self.mode,
            "meta": dict(self.meta),
        }
        if self.tensor is not None:
            out["tensor"] = self.tensor
            out["tensor_levels"] = list(self.tensor_levels or [])
        if self.rank_decomposition is not None:
            out["rank_decomposition"] = self.rank_decomposition
        if self.assumed_rank_upper is not None:
            out["assumed_rank_upper"] = self.assumed_rank_upper
        out["nodes"] = {k: n.to_json() for k, n in self.nodes.items()}
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> Certificate:
        """Parse a ``lasertensor.certificate/1`` dict (no mathematical checks; see :func:`verify`)."""
        if not isinstance(d, dict):
            raise CertificateError(
                f"a certificate must be a JSON object, got {type(d).__name__}", "see schema/certificate.schema.json"
            )
        if d.get("format") != CERT_FORMAT:
            raise CertificateError(
                f"unknown certificate format {d.get('format')!r}",
                f"expected {CERT_FORMAT!r}; the papers' own run files convert with "
                "lasertensor.laser.certificate.from_paper_run()",
            )
        try:
            ar = d.get("assumed_rank_upper")
            return cls(
                LaserFamily.from_json(d["family"]),
                to_fraction(str(d["rho"])),
                [int(m) for m in d["levels"]],
                {k: Node.from_json(v) for k, v in d["nodes"].items()},
                d.get("mode", "full"),
                d.get("meta", {}),
                d.get("tensor"),
                d.get("tensor_levels"),
                d.get("rank_decomposition"),
                int(ar) if ar is not None else None,
            )
        except CertificateError:
            raise
        except LaserTensorError as e:
            raise CertificateError(f"invalid family data: {e.message}", e.hint) from e
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
            raise CertificateError(f"malformed certificate: {type(e).__name__}: {e}", "see schema/certificate.schema.json") from e

    def save(self, path: str | Path) -> Path:
        """Write JSON (gzip-compressed if the name ends in .gz). Returns the path."""
        p = Path(path)
        text = json.dumps(self.to_json(), separators=(",", ":"))
        if p.suffix == ".gz":
            p.write_bytes(gzip.compress(text.encode(), mtime=0))
        else:
            p.write_text(text, encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> Certificate:
        """Read a certificate from .json or .json.gz."""
        return cls.from_json(_read_json(path))


def _read_json(path: str | Path) -> Any:
    p = Path(path)
    try:
        raw = p.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw)
    except (OSError, EOFError, gzip.BadGzipFile, UnicodeDecodeError, ValueError) as e:
        raise CertificateError(f"cannot read {p}: {type(e).__name__}: {e}", "give a .json or .json.gz certificate file") from e


def load_certificates(path: str | Path) -> list[Certificate]:
    """Load one certificate or a non-empty JSON list of them (.json or .json.gz).

    Raises :class:`CertificateError` for unreadable files, bad JSON, a list that is empty or
    holds non-objects, and anything that is not a certificate.
    """
    data = _read_json(path)
    if isinstance(data, list):
        if not data:
            raise CertificateError(
                f"{path} holds an empty list: no certificates to check",
                "a certificate file holds one certificate object or a non-empty list",
            )
        return [Certificate.from_json(d) for d in data]
    return [Certificate.from_json(data)]


def save_certificates(certs: list[Certificate], path: str | Path) -> Path:
    """Write a JSON list of certificates (gzip if the name ends in .gz)."""
    p = Path(path)
    text = json.dumps([c.to_json() for c in certs], separators=(",", ":"))
    if p.suffix == ".gz":
        p.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        p.write_text(text, encoding="utf-8")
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
    return Certificate(
        family,
        to_fraction(str(run["rho"])),
        levels,
        nodes,
        run.get("mode", "full"),
        {"source": source, "converted_from": "paper format"},
    )


def _norm_key(rest: str) -> str:
    if rest == "top":
        return "top"
    t = tuple(int(x) for x in rest.strip("()").split(","))
    return str(t)


def node_key(m: int, t: tuple[int, int, int] | None) -> str:
    """Key of a node in ``Certificate.nodes``: ``"m:top"`` or ``"m:(a, b, c)"``."""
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
