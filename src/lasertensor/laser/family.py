"""The block structure that Le Gall's recursion needs ("CW-like" families).

A :class:`LaserFamily` records, for a symmetric tensor ``T`` with a
constant-sum level decomposition of total ``D``:

* ``edges[l]``: the size of the nonsingular pairing in block ``(0, l, D-l)``
  (0 if that block is absent). Level 0 must be one-dimensional on each leg.
* ``base_support``: all level triples with a nonzero block.
* ``rank_upper``: an upper bound on the asymptotic rank of ``T`` (border rank
  suffices), used only to turn a value bound into an ω bound. ``None`` if unknown.

From these, every block of ``T^{(x)m}`` with a zero level is a pairing of
length ``[z^b] (sum_l edges[l] z^l)^m`` (value ``tau*log2`` of it), and every
block with all levels positive at ``m = 1`` gets value 0 (any nonzero tensor
has value >= 1). That is exactly the leaf rule of both source papers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache
from itertools import permutations
from typing import Any

from flint import arb

from .._numbers import log2
from ..errors import NotLaserReady

Triple = tuple[int, int, int]


def _polypow(coeffs: tuple[int, ...], m: int) -> list[int]:
    out = [1]
    for _ in range(m):
        new = [0] * (len(out) + len(coeffs) - 1)
        for i, a in enumerate(out):
            if a:
                for j, b in enumerate(coeffs):
                    new[i + j] += a * b
        out = new
    return out


@dataclass(frozen=True)
class LaserFamily:
    name: str
    D: int
    edges: tuple[int, ...]
    base_support: tuple[Triple, ...]
    rank_upper: int | None = None
    cyclic_symmetric: bool = True
    note: str = ""
    unit_blocks: tuple[tuple[Triple, int], ...] = ()
    """All-positive base blocks (sorted triple) that restrict to a unit tensor <r>: leaf value log2 r."""
    _cache: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.edges) != self.D + 1:
            raise NotLaserReady("edges must have D+1 entries", "edges[l] is the pairing size of block (0,l,D-l)")
        if tuple(reversed(self.edges)) != self.edges:
            raise NotLaserReady("edge sizes must be palindromic", "the block structure must be leg-symmetric")
        sup = set(self.base_support)
        for t in sup:
            if sum(t) != self.D:
                raise NotLaserReady(f"block {t} does not sum to D={self.D}", "levels must have constant total")
            if any(tuple(t[p] for p in perm) not in sup for perm in permutations(range(3))):
                raise NotLaserReady(f"block support is not symmetric at {t}",
                                    "the recursion copies values across leg permutations")
        for l, e in enumerate(self.edges):
            if ((0, l, self.D - l) in sup) != (e > 0):
                raise NotLaserReady(f"edges[{l}] inconsistent with base support", "set edges[l]=0 iff block absent")

    # ------------------------------------------------------------------ named
    @classmethod
    def CW(cls, q: int) -> LaserFamily:
        sup = tuple(sorted(set(permutations((0, 0, 2))) | set(permutations((0, 1, 1)))))
        return cls(f"CW({q})", 2, (1, q, 1), sup, q + 2, True, "big Coppersmith-Winograd; border rank q+2 (CW90)")

    @classmethod
    def cw(cls, q: int) -> LaserFamily:
        sup = tuple(sorted(set(permutations((0, 1, 1)))))
        return cls(f"cw({q})", 2, (0, q, 0), sup, q + 2, True, "small Coppersmith-Winograd; border rank q+2 (CW90)")

    @classmethod
    def W(cls) -> LaserFamily:
        sup = tuple(sorted(set(permutations((0, 0, 1)))))
        return cls("W", 1, (1, 1), sup, 2, True, "W tensor; W^(x)2m has the block structure of CW_2^(x)m")

    @classmethod
    def truncated(cls, k: int) -> LaserFamily:
        D = k - 1
        sup = tuple((i, j, D - i - j) for i in range(k) for j in range(k - i))
        return cls(f"C[x]/x^{k}", D, (1,) * k, tuple(sorted(sup)), k, True, "truncated polynomial multiplication")

    @classmethod
    def by_name(cls, name: str) -> LaserFamily:
        import re

        n = name.replace(" ", "")
        if n == "W":
            return cls.W()
        for pat, ctor in ((r"CW\(?(\d+)\)?", cls.CW), (r"cw\(?(\d+)\)?", cls.cw),
                          (r"C\[x\]/x\^(\d+)", cls.truncated), (r"tr(\d+)", cls.truncated)):
            m = re.fullmatch(pat, n)
            if m:
                return ctor(int(m.group(1)))
        raise NotLaserReady(f"no built-in laser family {name!r}",
                            "use W, CW(q), cw(q), C[x]/x^k, or LaserFamily.from_decomposition(...)")

    @classmethod
    def from_decomposition(cls, dec: Any, name: str | None = None, rank_upper: int | None = None) -> LaserFamily:
        """Check a :class:`LevelDecomposition` and build the family. Raises with a hint if unsuitable."""
        T = dec.tensor
        if not (dec.levels[0] == dec.levels[1] == dec.levels[2]):
            raise NotLaserReady("levels differ between legs", "use LevelDecomposition.symmetric(T, levels)")
        if not dec.is_tight():
            raise NotLaserReady(f"block totals {sorted(dec.totals())} are not constant",
                                "try find_level_decompositions(T) for constant-sum levels")
        D = dec.totals().pop()
        sup = dec.block_support()
        if any(tuple(t[p] for p in perm) not in set(sup) for t in sup for perm in permutations(range(3))):
            raise NotLaserReady("block support is not symmetric under leg permutations",
                                "symmetrise first (T.cyclic_symmetrisation()) or choose other levels")
        parts = dec.parts(0)
        edges = [0] * (D + 1)
        for t in sup:
            if 0 not in t:
                continue
            if len(parts.get(0, [])) != 1:
                raise NotLaserReady("level 0 must be one basis vector per leg",
                                    "the edge-block rule needs a one-dimensional shared leg")
            if t[0] != 0:
                continue
            l = t[1]
            B = dec.block(t)
            a, b, c = B.shape
            if not (b == c and B.flattening_ranks() == (1, b, c)):
                raise NotLaserReady(f"block {t} is not a nonsingular pairing (shape {B.shape})",
                                    "edge blocks (0,l,D-l) must be full-rank square matrices on two legs")
            edges[l] = b
        units: dict[Triple, int] = {}
        for t in sup:
            if 0 in t:
                continue
            r = _unit_size(dec.block(t))
            s = tuple(sorted(t))
            units[s] = min(units.get(s, r), r)  # type: ignore[index]
        fam = cls(name or (T.name or "custom"), D, tuple(edges), tuple(sup), rank_upper,
                  T.is_cyclically_symmetric(), "from decomposition",
                  tuple(sorted((t, r) for t, r in units.items() if r > 1)))
        return fam

    # -------------------------------------------------------------- structure
    def support(self, m: int) -> list[Triple]:
        """Level triples of nonzero blocks of ``T^{(x)m}`` (m a power of two)."""
        key = ("S", m)
        if key not in self._cache:
            if m == 1:
                S = set(self.base_support)
            else:
                if m % 2:
                    raise NotLaserReady("levels must be powers of two", "use level 1, 2, 4, 8, 16, ...")
                H = self.support(m // 2)
                S = {(a[0] + b[0], a[1] + b[1], a[2] + b[2]) for a in H for b in H}
            self._cache[key] = sorted(S)
        return list(self._cache[key])

    def splits(self, m: int, t: Triple) -> list[Triple]:
        """Half-level blocks ``s`` with ``s`` and ``t - s`` both in ``support(m/2)``."""
        H = set(self.support(m // 2))
        return sorted(s for s in H if (t[0] - s[0], t[1] - s[1], t[2] - s[2]) in H)

    def edge_length(self, m: int, b: int) -> int:
        return _edge_poly(self.edges, m)[b]

    def leaf(self, m: int, t: Triple, tau: arb) -> arb | None:
        """Value (log2, bits) of a leaf block, or None if the block needs a witness."""
        s = tuple(sorted(t))
        if s[0] == 0:
            return tau * log2(self.edge_length(m, s[1]))
        if m == 1:
            r = dict(self.unit_blocks).get(s, 1)  # type: ignore[call-overload]
            return log2(r) if r > 1 else arb(0)
        return None

    def leaf_float(self, m: int, t: Triple, tau: float) -> float | None:
        s = tuple(sorted(t))
        if s[0] == 0:
            return tau * math.log2(self.edge_length(m, s[1]))
        if m == 1:
            return math.log2(dict(self.unit_blocks).get(s, 1))  # type: ignore[call-overload]
        return None

    # ---------------------------------------------------------------- JSON
    def to_json(self) -> dict[str, Any]:
        out = {"name": self.name, "D": self.D, "edges": list(self.edges),
               "base_support": [list(t) for t in self.base_support], "rank_upper": self.rank_upper,
               "cyclic_symmetric": self.cyclic_symmetric, "note": self.note}
        if self.unit_blocks:
            out["unit_blocks"] = [[list(t), r] for t, r in self.unit_blocks]
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LaserFamily:
        return cls(d["name"], int(d["D"]), tuple(int(x) for x in d["edges"]),
                   tuple(sorted(tuple(int(y) for y in t) for t in d["base_support"])),  # type: ignore[misc]
                   d.get("rank_upper"), bool(d.get("cyclic_symmetric", True)), d.get("note", ""),
                   tuple((tuple(int(y) for y in t), int(r)) for t, r in d.get("unit_blocks", [])))  # type: ignore[misc]


def _unit_size(B: Any) -> int:
    """r if block B is a (possibly scaled) unit tensor <r> in its basis: distinct coords, nonzero diagonal."""
    S = B.support
    if all(len({s[i] for s in S}) == len(S) for i in range(3)):
        return len(S)
    return 1


@cache
def _edge_poly(edges: tuple[int, ...], m: int) -> list[int]:
    return _polypow(edges, m)
