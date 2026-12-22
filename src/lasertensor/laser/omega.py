"""Upper bounds on omega from Le Gall's recursion: find the smallest certifiable rho."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from .._numbers import frac_str, precise
from ..errors import NotLaserReady, SearchFailed
from .api import LaserResult, check_level, laser_bound, resolve_family
from .search import search


@precise
def omega_upper_bound(
    tensor: Any,
    level: int,
    *,
    digits: int = 7,
    mode: str = "full",
    lo: float = 2.0,
    hi: float | None = None,
    time_budget: float | None = None,
) -> LaserResult:
    """Smallest ``rho`` (rounded up at ``digits`` decimals) with a verified proof of ``omega < rho``.

    Needs an asymptotic-rank upper bound (``family.rank_upper``), e.g. ``CW(q)`` (q + 2).
    Returns the verified :class:`LaserResult`; ``result.omega_bound`` is the bound. If the rank
    bound was user-supplied (not proved), only ``result.conditional_omega_bound`` is set.
    """
    check_level(level)
    if mode not in ("full", "B"):
        raise NotLaserReady(f"mode must be 'full' or 'B', got {mode!r}", "mode='B' is Le Gall's simplified algorithm")
    fam = resolve_family(tensor)
    if fam.rank_upper is None:
        raise NotLaserReady(
            f"{fam.name} has no known asymptotic-rank bound",
            "pass rank_upper=... to resolve_family / laser_bound (e.g. a border rank)",
        )
    target = level * math.log2(fam.rank_upper)

    def gap(rho: float) -> float:
        c = search(fam, Fraction(rho).limit_denominator(10**12), level, mode, time_budget=time_budget)
        from .verify import verify

        v = verify(c)
        return float(v.best.log2_value.mid()) - target

    def safe_gap(rho: float) -> float:
        try:
            return gap(rho)
        except SearchFailed:
            return -math.inf

    for h in [hi] if hi is not None else [2.4, 2.6, 3.0]:
        if safe_gap(h) > 0:
            hi = h
            break
    else:
        raise SearchFailed(f"no certifiable bound below rho={hi or 3.0} at level {level}", "try another level or mode='B'")
    assert hi is not None
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if safe_gap(mid) > 0 else (mid, hi)
        if hi - lo < 10 ** -(digits + 2):
            break
    scale = 10**digits
    rho = Fraction(math.ceil(hi * scale), scale)
    for _ in range(10):
        res = laser_bound(fam, rho=frac_str(rho), level=level, mode=mode, source="search")
        if res.verified and (res.omega_bound or res.conditional_omega_bound) is not None:
            return res
        rho += Fraction(1, scale)
    raise SearchFailed("could not certify near the float threshold", "increase digits or level")
