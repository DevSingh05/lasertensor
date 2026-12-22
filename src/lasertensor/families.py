"""Standard tensors.

Conventions (as in the two source papers):

* ``matmul(l, m, n)`` is ``<l,m,n> = sum e_ij (x) e_jk (x) e_ki`` (the trace form
  tr(ABC)); index of ``e_ij`` is ``i*m + j``, of ``e_jk`` is ``j*n + k``, of ``e_ki`` is ``k*l + i``.
* ``unit(r)`` is ``<r> = sum e_i (x) e_i (x) e_i``.
* ``W()`` is ``e_100 + e_010 + e_001`` (multiplication in k[x]/x^2).
* ``CW(q)`` (big Coppersmith-Winograd) uses basis ``e_0, e_1..e_q, e_{q+1}``.
* ``cw(q)`` (small CW) is CW(q) without the three ``e_{q+1}`` terms, on ``q+1`` dims.
* ``truncated_polynomial(k)`` is multiplication in ``C[x]/x^k`` with the output
  index reversed, support ``{(i, j, l): i+j+l = k-1}``. ``truncated_polynomial(2) == W()``.
* ``null_algebra(q)`` is the square-zero radical algebra ``k ⊕ k^q`` with radical^2 = 0,
  support ``(0,0,0), (i,0,i), (0,i,i)`` for i = 1..q (paper 2's ``A_q``).

Each builder has a :data:`LEVELS` entry giving the standard level (block)
decomposition used by the laser method, when there is one.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

from .errors import InvalidTensor
from .tensor import Tensor


def matmul(l: int, m: int | None = None, n: int | None = None) -> Tensor:
    """Matrix multiplication tensor ``<l,m,n>``; ``matmul(n)`` is square."""
    m = l if m is None else m
    n = l if n is None else n
    if min(l, m, n) < 1:
        raise InvalidTensor("matrix sizes must be >= 1", "e.g. matmul(2, 2, 2)")
    ent = {(i * m + j, j * n + k, k * l + i): 1 for i in range(l) for j in range(m) for k in range(n)}
    return Tensor(ent, (l * m, m * n, n * l), f"<{l},{m},{n}>")


def unit(r: int) -> Tensor:
    """Unit tensor ``<r>`` (GHZ state for r = 2)."""
    if r < 1:
        raise InvalidTensor("r must be >= 1", "unit(2) is the GHZ tensor")
    return Tensor({(i, i, i): 1 for i in range(r)}, (r, r, r), f"<{r}>")


def W() -> Tensor:
    """The W tensor ``e_100 + e_010 + e_001``."""
    return Tensor.from_support([(1, 0, 0), (0, 1, 0), (0, 0, 1)], (2, 2, 2), "W")


def cw(q: int) -> Tensor:
    """Small Coppersmith-Winograd tensor ``cw_q`` on ``q+1`` dims per leg."""
    if q < 1:
        raise InvalidTensor("q must be >= 1", "cw(1) is W up to isomorphism-free relabel; try q >= 2")
    sup = [t for i in range(1, q + 1) for t in ((0, i, i), (i, 0, i), (i, i, 0))]
    return Tensor.from_support(sup, (q + 1,) * 3, f"cw({q})")


def CW(q: int) -> Tensor:
    """Big Coppersmith-Winograd tensor ``CW_q`` on ``q+2`` dims per leg."""
    if q < 1:
        raise InvalidTensor("q must be >= 1", "CW(1) is C[x]/x^3; CW(2) has the block structure of W (x) W")
    s = q + 1
    sup = [t for i in range(1, q + 1) for t in ((0, i, i), (i, 0, i), (i, i, 0))]
    sup += [(0, 0, s), (0, s, 0), (s, 0, 0)]
    return Tensor.from_support(sup, (q + 2,) * 3, f"CW({q})")


def truncated_polynomial(k: int) -> Tensor:
    """Multiplication in ``C[x]/x^k`` (output reversed): support ``i+j+l = k-1``."""
    if k < 1:
        raise InvalidTensor("k must be >= 1", "truncated_polynomial(2) == W()")
    sup = [(i, j, k - 1 - i - j) for i in range(k) for j in range(k - i)]
    return Tensor.from_support(sup, (k, k, k), f"C[x]/x^{k}")


def null_algebra(q: int) -> Tensor:
    """Square-zero radical (null) algebra ``A_q``: unit e_0, radical e_1..e_q with e_i e_j = 0."""
    if q < 1:
        raise InvalidTensor("q must be >= 1", "null_algebra(2) is paper 2's A2")
    sup = [(0, 0, 0)] + [(i, 0, i) for i in range(1, q + 1)] + [(0, i, i) for i in range(1, q + 1)]
    return Tensor.from_support(sup, (q + 1,) * 3, f"A{q}")


def strassen_decomposition() -> list[tuple[list[int], list[int], list[int]]]:
    """Strassen's rank-7 decomposition of ``matmul(2)`` in this package's convention.

    Use with :func:`lasertensor.verify_decomposition` to check it exactly.
    """

    def A(*pairs: tuple[int, int, int]) -> list[int]:
        v = [0] * 4
        for i, j, c in pairs:
            v[2 * i + j] += c
        return v

    def Cv(*pairs: tuple[int, int, int]) -> list[int]:
        # coefficient of the product in (AB)_{ik} sits at index of e_ki = 2k + i
        v = [0] * 4
        for i, k, c in pairs:
            v[2 * k + i] += c
        return v

    a11, a12, a21, a22 = (0, 0), (0, 1), (1, 0), (1, 1)

    def L(*terms: tuple[tuple[int, int], int]) -> list[int]:
        return A(*[(p[0], p[1], c) for p, c in terms])

    M = [
        (L((a11, 1), (a22, 1)), L((a11, 1), (a22, 1))),
        (L((a21, 1), (a22, 1)), L((a11, 1))),
        (L((a11, 1)), L((a12, 1), (a22, -1))),
        (L((a22, 1)), L((a21, 1), (a11, -1))),
        (L((a11, 1), (a12, 1)), L((a22, 1))),
        (L((a21, 1), (a11, -1)), L((a11, 1), (a12, 1))),
        (L((a12, 1), (a22, -1)), L((a21, 1), (a22, 1))),
    ]
    # C11 = M1+M4-M5+M7, C12 = M3+M5, C21 = M2+M4, C22 = M1-M2+M3+M6
    uses = {
        0: [(0, 0, 1), (1, 1, 1)],
        1: [(1, 0, 1), (1, 1, -1)],
        2: [(0, 1, 1), (1, 1, 1)],
        3: [(0, 0, 1), (1, 0, 1)],
        4: [(0, 0, -1), (0, 1, 1)],
        5: [(1, 1, 1)],
        6: [(0, 0, 1)],
    }
    return [(u, v, Cv(*uses[r])) for r, (u, v) in enumerate(M)]


# --------------------------------------------------------------------- registry
LEVELS: dict[str, Callable[[int], list[int]]] = {
    "W": lambda _: [0, 1],
    "CW": lambda q: [0] + [1] * q + [2],
    "cw": lambda q: [0] + [1] * q,
    "truncated_polynomial": lambda k: list(range(k)),
}

FAMILIES: dict[str, dict[str, Any]] = {
    "W": dict(builder=lambda: W(), params=[], doc="W tensor e100+e010+e001", asymptotic_rank="2", asymptotic_subrank="2^h(1/3)"),
    "unit": dict(builder=unit, params=["r"], doc="unit tensor <r>", asymptotic_rank="r", asymptotic_subrank="r"),
    "matmul": dict(
        builder=matmul,
        params=["l", "m", "n"],
        doc="matrix multiplication <l,m,n>",
        asymptotic_rank="(lmn)^(omega/3) for square",
        asymptotic_subrank="n^2 for <n,n,n>",
    ),
    "CW": dict(builder=CW, params=["q"], doc="big Coppersmith-Winograd CW_q", asymptotic_rank="q+2", asymptotic_subrank=None),
    "cw": dict(
        builder=cw,
        params=["q"],
        doc="small Coppersmith-Winograd cw_q",
        asymptotic_rank="between q+1 and q+2",
        asymptotic_subrank="2^h(1/3) q^(2/3)",
    ),
    "truncated_polynomial": dict(
        builder=truncated_polynomial, params=["k"], doc="C[x]/x^k", asymptotic_rank="k", asymptotic_subrank=None
    ),
    "null_algebra": dict(
        builder=null_algebra,
        params=["q"],
        doc="square-zero radical algebra A_q",
        asymptotic_rank="q+1",
        asymptotic_subrank="2 sqrt(q) for q >= 4 (Strassen 1991)",
    ),
}


# ------------------------------------------------------------ group algebras
def _perm_group(gens: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    n = len(gens[0])
    e = tuple(range(n))
    seen = {e}
    frontier = [e]
    while frontier:
        nxt = []
        for g in frontier:
            for h in gens:
                gh = tuple(g[h[i]] for i in range(n))
                if gh not in seen:
                    seen.add(gh)
                    nxt.append(gh)
        frontier = nxt
    return sorted(seen)


def _group_table(name: str) -> tuple[list[Any], Any, Any]:
    """(elements, multiply, identity) for C<n>, S_<n>, A<n>, D<2n>, Q8."""
    import re
    from itertools import permutations as perms

    n = name.replace("_", "")
    if n == "Q8":
        # quaternion units as (sign, unit) with unit in 1, i, j, k
        tab = {("1", u): (1, u) for u in "1ijk"} | {(u, "1"): (1, u) for u in "1ijk"}
        tab |= {
            ("i", "i"): (-1, "1"),
            ("j", "j"): (-1, "1"),
            ("k", "k"): (-1, "1"),
            ("i", "j"): (1, "k"),
            ("j", "k"): (1, "i"),
            ("k", "i"): (1, "j"),
            ("j", "i"): (-1, "k"),
            ("k", "j"): (-1, "i"),
            ("i", "k"): (-1, "j"),
        }
        els = [(s, u) for s in (1, -1) for u in "1ijk"]

        def mul_q(a: Any, b: Any) -> Any:
            s, u = tab[a[1], b[1]]
            return (a[0] * b[0] * s, u)

        return els, mul_q, (1, "1")
    m = re.fullmatch(r"([CSAD])([1-9]\d*)", n)
    if not m:
        raise InvalidTensor(f"unknown group {name!r}", "groups: C<n>, S_<n>, A<n>, D<2n> (order 2n), Q8; e.g. C[S_3]")
    kind, k = m.group(1), int(m.group(2))
    if kind == "C":
        gens = [tuple((i + 1) % k for i in range(k))]
        els = _perm_group(gens) if k > 1 else [(0,)]
    elif kind in "SA":
        if k > 6:
            raise InvalidTensor(f"{kind}{k} is too large here", "use k <= 6")
        allp = sorted(perms(range(k)))
        if kind == "S":
            els = allp
        else:

            def sign(p: tuple[int, ...]) -> int:
                return (-1) ** sum(1 for i in range(k) for j in range(i + 1, k) if p[i] > p[j])

            els = [p for p in allp if sign(p) == 1]
    else:
        if k % 2 or k < 4:
            raise InvalidTensor("D<m> needs even order m >= 4", "D8 is the symmetry group of a square")
        r = k // 2
        els = _perm_group([tuple((i + 1) % r for i in range(r)), tuple((-i) % r for i in range(r))])
    size = len(els[0])

    def mul_p(a: Any, b: Any) -> Any:
        return tuple(a[b[i]] for i in range(size))

    return els, mul_p, tuple(range(size))


def group_algebra(group: str) -> Tensor:
    """Structure tensor of the group algebra C[G]: ``sum_{g h k = 1} e_g (x) e_h (x) e_k``.

    ``group`` is ``"C<n>"``, ``"S_<n>"``, ``"A<n>"``, ``"D<2n>"`` or ``"Q8"`` (e.g. ``"A4"``).
    The tensor is cyclically symmetric; its rate is paper 2's ``log2(sum_i d_i^omega)/omega``.
    """
    els, mul, e = _group_table(group)
    idx = {g: i for i, g in enumerate(els)}
    inv = {g: next(h for h in els if mul(g, h) == e) for g in els}
    ent = {}
    for g in els:
        for h in els:
            ent[(idx[g], idx[h], idx[inv[mul(g, h)]])] = Fraction(1)
    N = len(els)
    return Tensor(ent, (N, N, N), name=f"C[{group}]")


GROUP_DEGREES: dict[str, list[int]] = {
    "S_3": [1, 1, 2],
    "D8": [1, 1, 1, 1, 2],
    "Q8": [1, 1, 1, 1, 2],
    "A4": [1, 1, 1, 3],
    "S_4": [1, 1, 2, 3, 3],
    "A5": [1, 3, 3, 4, 5],
}
"""Irreducible degrees of the non-abelian groups :func:`group_algebra` builds (C<n>: n ones)."""


def group_degrees(group: str) -> list[int]:
    """Irreducible character degrees of a group :func:`group_algebra` knows."""
    import re

    m = re.fullmatch(r"C(\d+)", group)
    if m:
        return [1] * int(m.group(1))
    m = re.fullmatch(r"D(\d+)", group)
    if m and int(m.group(1)) % 2 == 0 and int(m.group(1)) >= 4:
        r = int(m.group(1)) // 2
        return [1, 1] + [2] * ((r - 1) // 2) if r % 2 else [1, 1, 1, 1] + [2] * ((r - 2) // 2)
    key = group if group in GROUP_DEGREES else group.replace("S", "S_") if re.fullmatch(r"S\d", group) else group
    if key in GROUP_DEGREES:
        return list(GROUP_DEGREES[key])
    raise InvalidTensor(f"irreducible degrees of {group!r} are not tabulated", f"known: C<n>, D<2n>, {', '.join(GROUP_DEGREES)}")


def identify(T: Tensor) -> dict[str, Any] | None:
    """Recognise ``T`` as a member of a built-in family *in this exact basis*.

    Returns ``{"family", "params", "name"}`` (``name`` is the canonical display name, e.g.
    ``"CW(5)"``), or None. The tensor's own ``name`` attribute is ignored.
    """
    import math

    a, b, c = T.shape
    n = a
    cands: list[tuple[str, tuple[int, ...], str, Callable[[], Tensor]]] = []
    if a == b == c:
        cands += [("W", (), "W", W)] if n == 2 else []
        cands += [("unit", (n,), f"<{n}>", lambda: unit(n))]
        if n >= 3:
            cands += [
                ("CW", (n - 2,), f"CW({n - 2})", lambda: CW(n - 2)),
                ("truncated_polynomial", (n,), f"C[x]/x^{n}", lambda: truncated_polynomial(n)),
            ]
        if n >= 2:
            cands += [
                ("cw", (n - 1,), f"cw({n - 1})", lambda: cw(n - 1)),
                ("null_algebra", (n - 1,), f"A{n - 1}", lambda: null_algebra(n - 1)),
            ]
        orders = {
            3: ["C3"],
            4: ["C4"],
            6: ["C6", "S_3"],
            8: ["C8", "D8", "Q8"],
            12: ["C12", "D12", "A4"],
            24: ["C24", "D24", "S_4"],
            60: ["C60", "D60", "A5"],
        }
        for g in orders.get(n, [f"C{n}"] if 2 <= n <= 64 else []):
            cands.append(("group_algebra", (), f"C[{g}]", lambda g=g: group_algebra(g)))
    # rectangular matmul <l,m,n>: shape (l*m, m*n, n*l)
    if a * b * c:
        lmn = math.isqrt(a * b * c)
        if lmn * lmn == a * b * c and lmn % b == 0 and lmn % c == 0 and lmn % a == 0:
            l_, m_, n_ = lmn // b, lmn // c, lmn // a
            if l_ * m_ == a and m_ * n_ == b and n_ * l_ == c:
                cands.append(("matmul", (l_, m_, n_), f"<{l_},{m_},{n_}>", lambda: matmul(l_, m_, n_)))
    for fam, params, name, build in cands:
        try:
            if build() == T:
                if fam == "group_algebra":
                    params = (name[2:-1],)  # type: ignore[assignment]
                return {"family": fam, "params": params, "name": name}
        except InvalidTensor:
            continue
    return None


def make(name: str, *params: int) -> Tensor:
    """Build a family member by name, e.g. ``make("CW", 5)`` or ``make("matmul", 2, 2, 2)``."""
    key = {k.lower(): k for k in FAMILIES}.get(name.lower())
    if name in FAMILIES:
        key = name
    if key is None:
        raise InvalidTensor(f"unknown family {name!r}", f"known: {', '.join(FAMILIES)}")
    spec = FAMILIES[key]
    try:
        return spec["builder"](*params)
    except TypeError as e:
        raise InvalidTensor(f"{key} takes parameters {spec['params']}", f"e.g. make({key!r}, 2)") from e


def parse_name(text: str) -> Tensor:
    """Parse ``"W"``, ``"CW5"``, ``"CW(5)"``, ``"cw3"``, ``"matmul(2,2,2)"``, ``"unit4"``, ``"A2"``, ``"C[A4]"``.

    ``A<q>`` is the null algebra A_q; a group algebra is written ``C[G]`` (``"C[A4]"``, ``"C[S_3]"``).
    """
    import re

    t = text.strip()
    g = re.fullmatch(r"C\[\s*([A-Za-z_0-9]+)\s*\]", t)
    if g:
        return group_algebra(g.group(1))
    aliases = {"A": "null_algebra", "tr": "truncated_polynomial", "P": "truncated_polynomial", "<": "matmul", "MM": "matmul"}
    m = (
        re.fullmatch(r"([A-Za-z_]+?)\(\s*([\d,\s]*)\)", t)
        or re.fullmatch(r"([A-Za-z_]+?)(\d[\d,]*)?", t)
        or re.fullmatch(r"(<)\s*([\d,\s]+)>", t)
    )
    if not m:
        raise InvalidTensor(f"cannot parse tensor name {text!r}", "try W, CW5, cw(3), matmul(2,2,2), unit(4), A2, tr4")
    raw = [x for x in (m.group(2) or "").replace(" ", "").split(",") if x]
    if any(len(x) > 1 and x[0] == "0" for x in raw):
        raise InvalidTensor(f"cannot parse tensor name {text!r}: write numbers without leading zeros", "e.g. CW5, not CW05")
    head, args = m.group(1), [int(x) for x in raw]
    head = aliases.get(head, head)
    return make(head, *args)


# ------------------------------------------------------------- qutrit strata
# Normal forms of the 31 concise 3x3x3 strata (paper 2, Section 7; orbits.py).
_U = ["000 111 222", "012 120 201", "021 210 102"]
_N = {
    "N01": "012 021 102 111 120 200",
    "N02": "012 021 102 110 111 200",
    "N03": "002 011 020 101 112 200",
    "N04": "002 011 101 110 220",
    "N05": "002 020 021 110 201",
    "N06": "002 011 101 120 210",
    "N07": "002 011 020 101 210",
    "N08": "002 020 111 200",
    "N10": "002 011 020 101 110 200",
    "N11": "002 020 101 210",
    "N14": "002 010 021 100 201",
}
_M = {
    "M21": "021 102",
    "M22": "021",
    "M31": "012 021 102 120",
    "M32": "012 021 102",
    "M34": "012 021",
    "M35": "012 120",
    "M37": "012",
    "M41": "002 020 111 200",
    "M42": "002 011 020 101 110 200",
    "M43": "000 111",
    "M44": "001 010 100",
    "M45": "000",
}
_TIGHT = {"S3", "N08", "M37", "N11", "N14", "M34", "N07", "N04", "N06", "M35", "N10", "M32", "N01", "S2", "S4", "M22", "M45"}
_MINIMAL = {"S3", "N08", "N10", "N14"}


def _triples(words: str) -> list[tuple[int, int, int]]:
    return [(int(w[0]), int(w[1]), int(w[2])) for w in words.split()]


def qutrit_strata() -> list[dict[str, Any]]:
    """The 31 concise 3x3x3 strata of paper 2: id, name, support, tight flag, border rank.

    Supports are those of the normal form at generic parameters (a, b, c) = (1, 2, 3).
    """
    out = []
    for base in (*_N, "S1", "S2", "S3", "S4", *_M):
        kind = {"S": "Semisimple", "M": "Mixed", "N": "Nilpotent"}[base[0]]
        split = base in ("S1", "S2", "M21", "M22")
        for suffix in ("e", "f") if split else ("",):
            if base in _N:
                sup = _triples(_N[base])
            else:
                params = {"1": (1, 2, 3), "2": (1, 2, 0), "3": (1, 0, 0), "4": (0, 1, -1)}[base[1]]
                sup = [x for D, t in zip(_U, params) if t != 0 for x in _triples(D)]
                sup += _triples(_M.get(base, ""))
            br = 3 if base in _MINIMAL else (5 if suffix == "f" or base[1] == "4" else 4)
            label = {"e": " (repeated cube)", "f": " (distinct cubes)", "": ""}[suffix]
            out.append(
                dict(
                    id=base + suffix,
                    name=f"{kind} {base[1:]}{label}",
                    support=sorted(set(sup)),
                    tight=base in _TIGHT,
                    border_rank=br,
                )
            )
    return out
