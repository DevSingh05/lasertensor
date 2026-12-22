"""Coppersmith-Winograd 1990 closed forms (levels 1 and 2), rigorous.

Level 1 (``CW_q``): weight ``a`` on each block (0,0,2) and ``b`` on each (0,1,1), 3a + 3b = 1::

    log2 V(CW_q) >= H(2a+b, 2b, a) + rho * b * log2 q

Level 2 (``CW_q^(x)2``, blocks 004, 013, 022, 112 with weights a, b, c, d; 3a+6b+3c+3d = 1)::

    log2 V >= H(P) + 6b V013 + 3c V022 + 3d V112,   P = (2a+2b+c, 2b+2d, 2c+d, 2b, a)
    V013 = tau log2(2q),  V022 = tau log2(q^2+2),  V112 = 2/3 + tau log2 q + log2(q^{3 tau} + 2)/3

with ``tau = rho/3``. The penalty is zero by symmetry (paper 1, Theorem 5.2).
Every evaluation at a rational point is a rigorous lower bound.
"""

from __future__ import annotations

import math
from fractions import Fraction

from flint import arb

from .._numbers import ball, entropy, frac_str, log2, precise, to_fraction
from ..errors import NotLaserReady, SearchFailed


@precise
def level1_log2_value(q: int, rho: object, b: object) -> arb:
    """Ball enclosing the level-1 bound on log2 V_{rho/3}(CW_q) at weight b."""
    r, bb = to_fraction(rho), to_fraction(b)
    a = Fraction(1, 3) - bb
    if a < 0 or bb < 0:
        raise SearchFailed("need 0 <= b <= 1/3", "b is the weight of each (0,1,1) block")
    return entropy([2 * a + bb, 2 * bb, a]) + ball(r) * ball(bb) * log2(q)


@precise
def level2_log2_value(q: int, rho: object, b: object, c: object, d: object) -> arb:
    """Ball enclosing the level-2 bound on log2 V_{rho/3}(CW_q^(x)2) at weights (b, c, d)."""
    r = to_fraction(rho)
    bb, cc, dd = (to_fraction(x) for x in (b, c, d))
    a = (1 - 6 * bb - 3 * cc - 3 * dd) / 3
    if min(a, bb, cc, dd) < 0:
        raise SearchFailed("weights must be nonnegative with 3a+6b+3c+3d = 1", "lower b, c or d")
    tau = ball(r) / 3
    P = [2 * a + 2 * bb + cc, 2 * bb + 2 * dd, 2 * cc + dd, 2 * bb, a]
    v013 = tau * log2(2 * q)
    v022 = tau * log2(q * q + 2)
    v112 = arb(2) / 3 + tau * log2(q) + log2((3 * tau * arb(q).log()).exp() + 2) / 3
    return entropy(P) + 6 * ball(bb) * v013 + 3 * ball(cc) * v022 + 3 * ball(dd) * v112


# ------------------------------------------------------------- float helpers
def _H(ps: list[float]) -> float:
    if min(ps) < -1e-15:
        return -math.inf
    return -sum(p * math.log2(p) for p in ps if p > 0)


def _f1(q: int, rho: float, b: float) -> float:
    a = 1 / 3 - b
    if a < 0 or b < 0:
        return -math.inf
    return _H([2 * a + b, 2 * b, a]) + rho * b * math.log2(q)


def _f2(q: int, rho: float, x: list[float]) -> float:
    b, c, d = x
    a = (1 - 6 * b - 3 * c - 3 * d) / 3
    if min(a, b, c, d) < 0:
        return -math.inf
    tau = rho / 3
    P = [2 * a + 2 * b + c, 2 * b + 2 * d, 2 * c + d, 2 * b, a]
    return (
        _H(P)
        + 6 * b * tau * math.log2(2 * q)
        + 3 * c * tau * math.log2(q * q + 2)
        + 3 * d * (2 / 3 + tau * math.log2(q) + math.log2(q ** (3 * tau) + 2) / 3)
    )


def best_level1(q: int, rho: float) -> tuple[float, float]:
    """Float optimum (value, b) of the level-1 bound."""
    lo, hi = 0.0, 1 / 3
    for _ in range(200):  # golden section; concave in b
        m1, m2 = lo + (hi - lo) * 0.381966, lo + (hi - lo) * 0.618034
        if _f1(q, rho, m1) < _f1(q, rho, m2):
            lo = m1
        else:
            hi = m2
    b = (lo + hi) / 2
    return _f1(q, rho, b), b


def _nelder_mead(f, x0: list[float], iters: int = 4000) -> list[float]:  # noqa: ANN001
    n = len(x0)
    pts = [list(x0)] + [[x0[j] + (0.01 if j == i else 0) for j in range(n)] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = sorted(range(n + 1), key=lambda i: -vals[i])
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        cen = [sum(p[j] for p in pts[:-1]) / n for j in range(n)]
        xr = [cen[j] + (cen[j] - pts[-1][j]) for j in range(n)]
        fr = f(xr)
        if fr > vals[0]:
            xe = [cen[j] + 2 * (cen[j] - pts[-1][j]) for j in range(n)]
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe > fr else (xr, fr)
        elif fr > vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = [cen[j] + 0.5 * (pts[-1][j] - cen[j]) for j in range(n)]
            fc = f(xc)
            if fc > vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                    vals[i] = f(pts[i])
        if max(abs(v - vals[0]) for v in vals) < 1e-16:
            break
    return pts[max(range(n + 1), key=lambda i: vals[i])]


def best_level2(q: int, rho: float) -> tuple[float, list[float]]:
    """Float optimum (value, [b, c, d]) of the level-2 bound (deterministic restarts)."""
    best = (-math.inf, [0.0, 0.0, 0.0])
    for x0 in ([0.05, 0.08, 0.14], [0.01, 0.1, 0.1], [0.03, 0.03, 0.2], [0.001, 0.002, 0.003]):
        x = _nelder_mead(lambda y: _f2(q, rho, y), x0)
        v = _f2(q, rho, x)
        if v > best[0]:
            best = (v, x)
    return best


def _rat(x: float) -> Fraction:
    return Fraction(round(x * 10**15), 10**15)


@precise
def omega_bound(q: int, level: int = 1, digits: int = 7) -> dict[str, object]:
    """Certified ``omega < rho`` from CW90's level-1 or level-2 analysis of ``CW_q``.

    Finds the float threshold, rounds rho up at ``digits`` decimals, and proves
    ``log2 V > level * log2(q+2)`` at a rational weight point in ball arithmetic.
    """
    if isinstance(q, bool) or not isinstance(q, int) or q < 1:
        raise NotLaserReady(f"q must be an integer >= 1, got {q!r}", "CW90 analyses CW_q for q = 1, 2, 3, ...; e.g. --q 6")
    if level not in (1, 2):
        raise SearchFailed("closed forms exist for levels 1 and 2", "use omega_upper_bound(CW(q), level) for 4, 8, 16")

    def gap(rho: float) -> float:
        v = best_level1(q, rho)[0] if level == 1 else best_level2(q, rho)[0]
        return v - level * math.log2(q + 2)

    lo, hi = 2.0, 3.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if gap(mid) > 0 else (mid, hi)
    scale = 10**digits
    rho = Fraction(math.ceil(hi * scale), scale)
    for _ in range(20):
        if level == 1:
            b = _rat(best_level1(q, float(rho))[1])
            val = level1_log2_value(q, rho, b)
            point = {"b": frac_str(b)}
        else:
            x = [_rat(t) for t in best_level2(q, float(rho))[1]]
            val = level2_log2_value(q, rho, *x)
            point = dict(zip("bcd", map(frac_str, x)))
        if val - level * log2(q + 2) > 0:
            return {
                "q": q,
                "level": level,
                "omega_upper_bound": frac_str(rho),
                "float": float(rho),
                "point": point,
                "log2_value_lower": float(val.lower()),
                "verified": True,
            }
        rho += Fraction(1, scale)
    raise SearchFailed("could not certify a bound", "increase digits")
