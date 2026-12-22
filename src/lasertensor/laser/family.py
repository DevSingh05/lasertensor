"""The block structure that Le Gall's recursion needs ("CW-like" families).

A :class:`LaserFamily` records, for a symmetric tensor ``T`` with a
constant-sum level decomposition of total ``D``:

* ``edges[l]``: the size of the nonsingular pairing in block ``(0, l, D-l)``
  (0 if that block is absent). Level 0 must be one-dimensional on each leg.
* ``base_support``: all level triples with a nonzero block.
* ``rank_upper``: an upper bound on the asymptotic rank of ``T`` (border rank
  suffices), used only to turn a value bound into an ω bound. ``None`` if unknown.
  ``rank_status`` says where it comes from: ``"proved"`` (built-in families, or
  an exact rank decomposition checked by :func:`~lasertensor.verify_decomposition`)
  or ``"assumed"`` (a number the user supplied; ω bounds from it are conditional).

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

from .._numbers import frac_str, log2, precise, to_fraction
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
    """Block data of a symmetric tensor with a constant-sum level decomposition (see module docstring).

    Build it with :meth:`CW`, :meth:`cw`, :meth:`W`, :meth:`truncated`, :meth:`by_name` or
    :meth:`from_decomposition`. Custom families remember their tensor and levels so that
    certificates can embed them and the verifier can rebuild the family independently.
    """

    name: str
    D: int
    edges: tuple[int, ...]
    base_support: tuple[Triple, ...]
    rank_upper: int | None = None
    cyclic_symmetric: bool = True
    note: str = field(default="", compare=False)
    unit_blocks: tuple[tuple[Triple, int], ...] = ()
    """All-positive base blocks (sorted triple) that restrict to a unit tensor <r>: leaf value log2 r."""
    _cache: dict = field(default_factory=dict, compare=False, hash=False, repr=False)
    rank_status: str | None = field(default=None, compare=False)
    """``"proved"``, ``"assumed"`` or None (no rank bound)."""
    tensor: Any = field(default=None, compare=False, hash=False, repr=False)
    """The source :class:`~lasertensor.Tensor` for custom families (None for built-ins)."""
    tensor_levels: tuple[int, ...] | None = field(default=None, compare=False, hash=False, repr=False)
    rank_decomposition: Any = field(default=None, compare=False, hash=False, repr=False)
    """Exact rank decomposition ``[[u, v, w], ...]`` proving ``rank_upper`` (custom families)."""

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
                raise NotLaserReady(
                    f"block support is not symmetric at {t}", "the recursion copies values across leg permutations"
                )
        for l, e in enumerate(self.edges):
            if ((0, l, self.D - l) in sup) != (e > 0):
                raise NotLaserReady(f"edges[{l}] inconsistent with base support", "set edges[l]=0 iff block absent")

    # ------------------------------------------------------------------ named
    @classmethod
    def CW(cls, q: int) -> LaserFamily:
        """Big Coppersmith-Winograd tensor CW_q (border rank q + 2)."""
        _check_param("q", q, 1)
        sup = tuple(sorted(set(permutations((0, 0, 2))) | set(permutations((0, 1, 1)))))
        return cls(
            f"CW({q})", 2, (1, q, 1), sup, q + 2, True, "big Coppersmith-Winograd; border rank q+2 (CW90)", rank_status="proved"
        )

    @classmethod
    def cw(cls, q: int) -> LaserFamily:
        """Small Coppersmith-Winograd tensor cw_q (border rank q + 2)."""
        _check_param("q", q, 1)
        sup = tuple(sorted(set(permutations((0, 1, 1)))))
        return cls(
            f"cw({q})", 2, (0, q, 0), sup, q + 2, True, "small Coppersmith-Winograd; border rank q+2 (CW90)", rank_status="proved"
        )

    @classmethod
    def W(cls) -> LaserFamily:
        """The W tensor (border rank 2)."""
        sup = tuple(sorted(set(permutations((0, 0, 1)))))
        return cls(
            "W",
            1,
            (1, 1),
            sup,
            2,
            True,
            "W tensor; border rank 2; W^(x)2m has the block structure of CW_2^(x)m",
            rank_status="proved",
        )

    @classmethod
    def truncated(cls, k: int) -> LaserFamily:
        """Multiplication in C[x]/(x^k) (border rank k), k >= 2."""
        _check_param("k", k, 2)
        D = k - 1
        sup = tuple((i, j, D - i - j) for i in range(k) for j in range(k - i))
        return cls(
            f"C[x]/x^{k}",
            D,
            (1,) * k,
            tuple(sorted(sup)),
            k,
            True,
            "truncated polynomial multiplication; border rank k",
            rank_status="proved",
        )

    @classmethod
    def by_name(cls, name: str) -> LaserFamily:
        """Built-in family from its name: ``W``, ``CW(q)``/``CW5``, ``cw(q)``, ``C[x]/x^k``/``tr4``.

        Numbers must be written canonically (``CW(5)``, not ``CW(05)``).
        """
        import re

        n = name.replace(" ", "")
        if n == "W":
            return cls.W()
        for pat, ctor in (
            (r"CW(?:\((0|[1-9]\d*)\)|(0|[1-9]\d*))", cls.CW),
            (r"cw(?:\((0|[1-9]\d*)\)|(0|[1-9]\d*))", cls.cw),
            (r"C\[x\]/x\^(0|[1-9]\d*)()", cls.truncated),
            (r"tr(0|[1-9]\d*)()", cls.truncated),
        ):
            m = re.fullmatch(pat, n)
            if m:
                return ctor(int(m.group(1) or m.group(2)))
        raise NotLaserReady(
            f"no built-in laser family {name!r}", "use W, CW(q), cw(q), C[x]/x^k, or LaserFamily.from_decomposition(...)"
        )

    def builtin_tensor(self) -> Any:
        """The tensor of a built-in family (W, CW(q), cw(q), C[x]/x^k), from the package's builders."""
        import re

        from .. import families as F

        for pat, ctor in (
            (r"W", lambda: F.W()),
            (r"CW\((\d+)\)", F.CW),
            (r"cw\((\d+)\)", F.cw),
            (r"C\[x\]/x\^(\d+)", F.truncated_polynomial),
        ):
            m = re.fullmatch(pat, self.name)
            if m:
                return ctor(*map(int, m.groups()))
        raise NotLaserReady(f"{self.name!r} is not a built-in family", "custom families carry .tensor")

    @classmethod
    def from_decomposition(
        cls, dec: Any, name: str | None = None, rank_upper: int | None = None, rank_decomposition: Any = None
    ) -> LaserFamily:
        """Check a :class:`LevelDecomposition` and build the family. Raises with a hint if unsuitable.

        The recursion gives every leg permutation of a block the same value, so ``T`` must be
        symmetric under all six leg permutations, coefficients included (``T.is_symmetric()``),
        with the same levels on every leg.

        ``rank_decomposition`` (a list of ``(u, v, w)``) is checked exactly and proves
        ``rank_upper = len(rank_decomposition)``. A bare ``rank_upper`` is recorded as an
        assumption: omega bounds derived from it are reported as conditional.
        """
        from ..tensor import verify_decomposition

        T = dec.tensor
        if not dec.levels[0] or min(dec.levels[0]) != 0:
            raise NotLaserReady("the smallest level must be 0", "level 0 is the one-dimensional shared leg; e.g. [0, 1, 1, 2]")
        if not (dec.levels[0] == dec.levels[1] == dec.levels[2]):
            raise NotLaserReady("levels differ between legs", "use LevelDecomposition.symmetric(T, levels)")
        require_symmetric(T)
        if not dec.is_tight():
            raise NotLaserReady(
                f"block totals {sorted(dec.totals())} are not constant",
                "try find_level_decompositions(T) for constant-sum levels",
            )
        D = dec.totals().pop()
        sup = dec.block_support()
        parts = dec.parts(0)
        edges = [0] * (D + 1)
        for t in sup:
            if 0 not in t:
                continue
            if len(parts.get(0, [])) != 1:
                raise NotLaserReady(
                    "level 0 must be one basis vector per leg", "the edge-block rule needs a one-dimensional shared leg"
                )
            # T is symmetric, so checking (0, l, D-l) covers every permutation of it.
            if t[0] != 0:
                continue
            l = t[1]
            B = dec.block(t)
            a, b, c = B.shape
            if not (b == c and B.flattening_ranks() == (1, b, c)):
                raise NotLaserReady(
                    f"block {t} is not a nonsingular pairing (shape {B.shape})",
                    "edge blocks (0,l,D-l) must be full-rank square matrices on two legs",
                )
            edges[l] = b
        units: dict[Triple, int] = {}
        for t in sup:
            if 0 in t:
                continue
            r = _unit_size(dec.block(t))
            s = tuple(sorted(t))
            units[s] = min(units.get(s, r), r)  # type: ignore[index]
        status = None
        terms = None
        if rank_decomposition is not None:
            terms = [[list(map(frac_str, map(to_fraction, vec))) for vec in term] for term in rank_decomposition]
            if not verify_decomposition(T, terms):
                raise NotLaserReady(
                    "rank_decomposition does not sum to the tensor", "give terms (u, v, w) with T == sum u (x) v (x) w exactly"
                )
            if rank_upper is not None and rank_upper != len(terms):
                raise NotLaserReady("rank_upper disagrees with rank_decomposition", "give only one of them")
            rank_upper, status = len(terms), "proved"
        elif rank_upper is not None:
            if isinstance(rank_upper, bool) or not isinstance(rank_upper, int) or rank_upper < 1:
                raise NotLaserReady(f"rank_upper must be a positive integer, got {rank_upper!r}", "e.g. rank_upper=5")
            fr = max(T.flattening_ranks())
            if rank_upper < fr:
                raise NotLaserReady(
                    f"rank_upper = {rank_upper} is below the largest flattening rank {fr}",
                    "the asymptotic rank is at least every flattening rank, so this cannot hold",
                )
            status = "assumed"
        label = custom_label(name or T.name or "tensor")
        known = match_builtin(T)
        if known is not None:
            probe = cls(
                label, D, tuple(edges), tuple(sup), None, True, "", tuple(sorted((t, r) for t, r in units.items() if r > 1))
            )
            if known.same_structure(probe):
                if rank_decomposition is not None or rank_upper is not None:
                    raise NotLaserReady(
                        f"this tensor is the built-in {known.name}, whose rank bound {known.rank_upper} is already proved",
                        "drop rank_upper / rank_decomposition",
                    )
                return known  # the tensor IS a built-in: use its canonical name and proved rank bound
        fam = cls(
            label,
            D,
            tuple(edges),
            tuple(sup),
            rank_upper,
            True,
            "from decomposition",
            tuple(sorted((t, r) for t, r in units.items() if r > 1)),
            rank_status=status,
            tensor=T,
            tensor_levels=tuple(dec.levels[0]),
            rank_decomposition=terms,
        )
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
        """Size of the pairing in block ``(0, b, mD-b)`` of ``T^{(x)m}``: ``[z^b] (sum_l edges[l] z^l)^m``."""
        return _edge_poly(self.edges, m)[b]

    @precise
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
        """Float version of :meth:`leaf`, used by the search."""
        s = tuple(sorted(t))
        if s[0] == 0:
            return tau * math.log2(self.edge_length(m, s[1]))
        if m == 1:
            return math.log2(dict(self.unit_blocks).get(s, 1))  # type: ignore[call-overload]
        return None

    # ---------------------------------------------------------------- JSON
    def same_structure(self, other: LaserFamily) -> bool:
        """Same block data (D, edges, support, unit blocks, symmetry); names and rank bounds ignored."""
        return (self.D, self.edges, tuple(sorted(self.base_support)), tuple(sorted(self.unit_blocks)), self.cyclic_symmetric) == (
            other.D,
            other.edges,
            tuple(sorted(other.base_support)),
            tuple(sorted(other.unit_blocks)),
            other.cyclic_symmetric,
        )

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict. Informational inside certificates: the verifier rebuilds the family."""
        out = {
            "name": self.name,
            "D": self.D,
            "edges": list(self.edges),
            "base_support": [list(t) for t in self.base_support],
            "rank_upper": self.rank_upper,
            "cyclic_symmetric": self.cyclic_symmetric,
            "note": self.note,
        }
        if self.unit_blocks:
            out["unit_blocks"] = [[list(t), r] for t, r in self.unit_blocks]
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LaserFamily:
        """Inverse of :meth:`to_json` (no checks against a tensor; see :func:`verify`)."""
        return cls(
            d["name"],
            int(d["D"]),
            tuple(int(x) for x in d["edges"]),
            tuple(sorted(tuple(int(y) for y in t) for t in d["base_support"])),  # type: ignore[misc]
            d.get("rank_upper"),
            bool(d.get("cyclic_symmetric", True)),
            d.get("note", ""),
            tuple((tuple(int(y) for y in t), int(r)) for t, r in d.get("unit_blocks", [])),
        )  # type: ignore[misc]


def _check_param(name: str, v: object, least: int) -> None:
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise NotLaserReady(f"{name} must be an integer >= {least}, got {v!r}", f"e.g. {name}={least + 1}")


def require_symmetric(T: Any) -> None:
    """Raise :class:`NotLaserReady` (naming an offending entry) unless ``T.is_symmetric()``."""
    if T.is_symmetric():
        return
    bad = _asymmetry_witness(T)
    raise NotLaserReady(
        f"{T.name or 'tensor'} is not symmetric under all leg permutations"
        + (f": T{list(bad[0])} = {bad[1]} but T{list(bad[2])} = {bad[3]}" if bad else f" (shape {T.shape})"),
        "Le Gall's recursion gives every reordering of a block's levels the same value, which is only valid "
        "when T[i,j,k] is unchanged by every reordering of (i,j,k). Write T in a basis where it is symmetric "
        "(check T.is_symmetric()), or use rate_bounds() for support and quantum bounds",
    )


CUSTOM_SUFFIX = " (custom)"
_ASCII_MAP = {"⊗": "(x)", "⊕": "(+)", "×": "x"}


def clean_name(name: str, *, strict: bool = False) -> str:
    """A display name: NFKC-normalised, printable ASCII only, at most 80 characters.

    With ``strict=False`` (names supplied in code) ``⊗``/``⊕`` become ``(x)``/``(+)`` and
    surrounding space is stripped; with ``strict=True`` (names read from a certificate) the
    name must already be in that form. Anything else raises :class:`NotLaserReady`, so a
    name can never hide characters that look like a different tensor's name.
    """
    import unicodedata

    if not isinstance(name, str):
        raise NotLaserReady("a name must be a string", "e.g. 'myT'")
    n = name
    if not strict:
        for a, b in _ASCII_MAP.items():
            n = n.replace(a, b)
        n = unicodedata.normalize("NFKC", n).strip()
    ok = (
        n == unicodedata.normalize("NFKC", n)
        and n == n.strip()
        and 0 < len(n) <= 80
        and all(" " <= ch <= "~" for ch in n)
        and "  " not in n
    )
    if not ok:
        raise NotLaserReady(
            f"name {name!r} is not plain printable ASCII",
            "use letters, digits, spaces and ASCII punctuation only (no lookalike or invisible "
            "characters, no leading/trailing or double spaces)",
        )
    return n


def match_builtin(T: Any) -> LaserFamily | None:
    """The built-in family whose builder gives exactly ``T`` (same basis), else None."""
    from .. import families as F

    n = T.shape[0]
    if F.W() == T:
        return LaserFamily.W()
    if n >= 3 and F.CW(n - 2) == T:
        return LaserFamily.CW(n - 2)
    if n >= 2 and F.cw(n - 1) == T:
        return LaserFamily.cw(n - 1)
    if n >= 3 and F.truncated_polynomial(n) == T:
        return LaserFamily.truncated(n)
    return None


DEFAULT_CUSTOM = "tensor" + CUSTOM_SUFFIX


def custom_label(name: Any) -> str:
    """Display name of a custom family: the cleaned name plus ``" (custom)"`` (added exactly once).

    This is for names of in-memory tensors, and it never refuses: a name that is not a string,
    not printable ASCII after cleaning, or longer than 80 characters becomes ``"tensor (custom)"``.
    The name only labels results; it never changes a bound. (Names read from a certificate
    file are checked strictly by the verifier instead.)
    """
    try:
        base = clean_name(name)
        while base.endswith(CUSTOM_SUFFIX):
            base = base[: -len(CUSTOM_SUFFIX)].rstrip()
        return clean_name(base) + CUSTOM_SUFFIX
    except NotLaserReady:
        return DEFAULT_CUSTOM


def _asymmetry_witness(T: Any) -> tuple | None:
    for k, v in T.entries.items():
        for perm in permutations(range(3)):
            u = tuple(k[p] for p in perm)
            if T[u] != v:
                return k, frac_str(v), u, frac_str(T[u])
    return None  # only the shapes differ


def _unit_size(B: Any) -> int:
    """r if block B is a (possibly scaled) unit tensor <r> in its basis: distinct coords, nonzero diagonal."""
    S = B.support
    if all(len({s[i] for s in S}) == len(S) for i in range(3)):
        return len(S)
    return 1


@cache
def _edge_poly(edges: tuple[int, ...], m: int) -> list[int]:
    return _polypow(edges, m)
