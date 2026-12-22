"""Supports, tightness and level (block) decompositions.

A *level decomposition* assigns an integer level to every basis vector of
every leg. The blocks of ``T`` are the subtensors on (level-a, level-b,
level-c) basis vectors. It is *tight* (in the laser-method sense) when every
nonzero block has the same level total ``D``.

A support ``S`` is *tight* (Strassen) if there are injective integer labels
``a, b, c`` on the three legs with ``a(i) + b(j) + c(k) = 0`` on ``S``. For tight
supports the asymptotic subrank is ``max_P min_i 2^{H(P_i)}`` (Strassen 1991).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from math import lcm
from typing import Any

from .errors import NotLaserReady
from .tensor import Index, Tensor


# ------------------------------------------------------------- linear algebra
def _nullspace(rows: list[list[Fraction]], ncols: int) -> list[list[Fraction]]:
    """Exact basis of {x : R x = 0}."""
    return _nullspace_free(rows, ncols)[0]


def _nullspace_free(rows: list[list[Fraction]], ncols: int) -> tuple[list[list[Fraction]], list[int]]:
    """Nullspace basis and the free column of each basis vector (1 there, 0 at other free columns)."""
    R = [list(r) for r in rows]
    piv: list[int] = []
    r = 0
    for c in range(ncols):
        p = next((i for i in range(r, len(R)) if R[i][c] != 0), None)
        if p is None:
            continue
        R[r], R[p] = R[p], R[r]
        inv = 1 / R[r][c]
        R[r] = [x * inv for x in R[r]]
        for i in range(len(R)):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [a - f * b for a, b in zip(R[i], R[r])]
        piv.append(c)
        r += 1
        if r == len(R):
            break
    free = [c for c in range(ncols) if c not in piv]
    basis = []
    for f in free:
        v = [Fraction(0)] * ncols
        v[f] = Fraction(1)
        for i, c in enumerate(piv):
            v[c] = -R[i][f]
        basis.append(v)
    return basis, free


def _integral(v: Sequence[Fraction]) -> list[int]:
    d = lcm(*(x.denominator for x in v)) if v else 1
    w = [int(x * d) for x in v]
    from math import gcd

    g = 0
    for x in w:
        g = gcd(g, x)
    return [x // g for x in w] if g else w


def tight_labels(support: Sequence[Index]) -> tuple[list[int], list[int], list[int]] | None:
    """Injective integer labels with ``a(i)+b(j)+c(k) = 0`` on the support, or None.

    Implements the method of paper 2 (check_supports.py): a generic integer
    combination of a nullspace basis is injective whenever any combination is.
    """
    S = list(support)
    if not S:
        return None
    dims = [max(s[t] for s in S) + 1 for t in range(3)]
    off = [0, dims[0], dims[0] + dims[1]]
    n = sum(dims)
    rows = []
    for s in S:
        r = [Fraction(0)] * n
        for t in range(3):
            r[off[t] + s[t]] = Fraction(1)
        rows.append(r)
    basis = _nullspace(rows, n)
    if not basis:
        return None
    used = [sorted({s[t] for s in S}) for t in range(3)]
    for tval in range(1, n * max(1, len(basis)) + 2):
        w = [sum((Fraction(tval) ** j * v[i] for j, v in enumerate(basis)), Fraction(0)) for i in range(n)]
        labs = [[w[off[t] + x] for x in range(dims[t])] for t in range(3)]
        if all(len({labs[t][x] for x in used[t]}) == len(used[t]) for t in range(3)):
            iw = _integral(w)
            return tuple([iw[off[t] + x] for x in range(dims[t])] for t in range(3))  # type: ignore[return-value]
    return None


def is_tight(T: Tensor | Sequence[Index]) -> bool:
    """Strassen tightness of the support (in the given basis)."""
    S = T.support if isinstance(T, Tensor) else list(T)
    return tight_labels(S) is not None


def is_free(support: Sequence[Index]) -> bool:
    """Any two coordinates of a support triple determine the third."""
    S = list(support)
    return all(len({(s[i], s[j]) for s in S}) == len(S) for i, j in ((0, 1), (0, 2), (1, 2)))


# --------------------------------------------------------- level decompositions
@dataclass
class LevelDecomposition:
    """Levels per basis vector on each leg. ``levels[t][x]`` is the level of ``e_x`` on leg t."""

    tensor: Tensor
    levels: tuple[list[int], list[int], list[int]]
    _blocks: dict[Index, Tensor] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if len(self.levels) == 1:
            self.levels = (list(self.levels[0]),) * 3  # type: ignore[assignment]
        self.levels = tuple(list(lv) for lv in self.levels)  # type: ignore[assignment]
        for lv in self.levels:
            if any(isinstance(x, bool) or not isinstance(x, int) for x in lv):
                raise NotLaserReady(f"levels must be integers, got {lv!r}", "e.g. levels=[0, 1, 1, 2]")
            if lv and min(lv) < 0:
                raise NotLaserReady(f"levels must be >= 0, got {lv!r}", "shift them so the smallest level is 0")
        for t in range(3):
            if len(self.levels[t]) != self.tensor.shape[t]:
                raise NotLaserReady(f"leg {t} has {self.tensor.shape[t]} basis vectors but "
                                    f"{len(self.levels[t])} levels", "give one level per basis vector")

    @classmethod
    def symmetric(cls, T: Tensor, levels: Sequence[int]) -> LevelDecomposition:
        """Same level list on all three legs."""
        return cls(T, (list(levels), list(levels), list(levels)))

    def parts(self, leg: int) -> dict[int, list[int]]:
        """Level -> basis indices with that level, on one leg."""
        out: dict[int, list[int]] = {}
        for x, lv in enumerate(self.levels[leg]):
            out.setdefault(lv, []).append(x)
        return dict(sorted(out.items()))

    def block_support(self) -> list[Index]:
        """Sorted level triples of the nonzero blocks."""
        return sorted({tuple(self.levels[t][k[t]] for t in range(3)) for k in self.tensor.support})  # type: ignore[misc]

    def blocks(self) -> dict[Index, Tensor]:
        """Nonzero blocks, reindexed, keyed by level triple."""
        if not self._blocks:
            P = [self.parts(t) for t in range(3)]
            for b in self.block_support():
                self._blocks[b] = self.tensor.subtensor([P[t][b[t]] for t in range(3)])
        return dict(self._blocks)

    def block(self, levels: Sequence[int]) -> Tensor:
        """The block at a level triple, reindexed (possibly zero)."""
        P = [self.parts(t) for t in range(3)]
        return self.tensor.subtensor([P[t].get(levels[t], []) for t in range(3)])

    def totals(self) -> set[int]:
        """Set of level totals of the nonzero blocks."""
        return {sum(b) for b in self.block_support()}

    def is_tight(self) -> bool:
        """All nonzero blocks have the same level total (constant-sum decomposition)."""
        return len(self.totals()) == 1

    def power(self, n: int) -> LevelDecomposition:
        """Decomposition of ``T^{(x)n}`` with levels summed over positions."""
        T = self.tensor.power(n)
        lv = []
        for t in range(3):
            d = self.tensor.shape[t]
            lv.append([sum(self.levels[t][(x // d**p) % d] for p in range(n)) for x in range(d**n)])
        return LevelDecomposition(T, tuple(lv))  # type: ignore[arg-type]

    def laser_family(self, name: str | None = None, rank_upper: int | None = None,  # noqa: ANN201
                     rank_decomposition: Any = None):
        """Check the Le Gall recursion's hypotheses and return a :class:`LaserFamily`."""
        from .laser.family import LaserFamily

        return LaserFamily.from_decomposition(self, name=name, rank_upper=rank_upper,
                                              rank_decomposition=rank_decomposition)


def find_level_decompositions(T: Tensor, max_level: int = 8) -> list[LevelDecomposition]:
    """Symmetric constant-sum level decompositions of ``T`` (same levels on every leg).

    Solves ``l(i) + l(j) + l(k) = D`` on the support for integer ``l`` with
    ``min l = 0``, modulo the trivial constant solution. Returns candidates that
    use at least two levels, coarsest first. Requires a cube-shaped tensor.
    """
    a, b, c = T.shape
    if not a == b == c:
        return []
    n = a
    rows = []
    for s in T.support:
        r = [Fraction(0)] * (n + 1)
        for t in range(3):
            r[s[t]] += 1
        r[n] = Fraction(-1)
        rows.append(r)
    basis = _nullspace(rows, n + 1)
    const = [Fraction(1)] * n + [Fraction(3)]
    # project out the constant solution by fixing l(argmin) = 0 later
    cands: list[list[int]] = []
    rng = range(-2, 3)
    for coeffs in product(rng, repeat=min(len(basis), 3)):
        if not any(coeffs):
            continue
        v = [sum((cf * basis[j][i] for j, cf in enumerate(coeffs)), Fraction(0)) for i in range(n + 1)]
        if all(v[i] * const[n] == const[i] * v[n] for i in range(n + 1)):
            continue
        lv = v[:n]
        m = min(lv)
        lv = [x - m for x in lv]
        iv = _integral(lv)
        if len(set(iv)) < 2 or max(iv) > max_level or min(iv) < 0:
            continue
        if iv not in cands:
            cands.append(iv)
    out = []
    for lv in cands:
        d = LevelDecomposition.symmetric(T, lv)
        if d.is_tight():
            out.append(d)
    # coarsest first, then smallest level total (prefers 0,1,1,2 over its reversal 2,1,1,0)
    out.sort(key=lambda d: (len(set(d.levels[0])), max(d.levels[0]), min(d.totals()), d.levels[0]))
    return out
