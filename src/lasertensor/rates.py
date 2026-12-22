"""Rate bounds: the spectral sandwich, support and quantum-functional bounds, known formulas.

Conventions. ``r(T)`` is the matrix-multiplication rate: the supremum of
``log2 N / n`` over ``<N,N,N> ≲ T^{(x)n}`` (bits of matrix side per copy).
All logs are base 2. ``omega`` is the exponent, and every ``omega`` input must lie in [2, 3].

Which way a bound computed at ``omega = x`` stays valid depends on its form, and every
:class:`Bound` records it in ``validity``:

* ``"any"``: no omega input (quantum functionals, exact formulas); valid for every omega.
* ``"omega<=x"``: lower bounds of the form ``(something)/omega`` or laser bounds at
  ``rho = x``; they remain valid whenever ``omega <= x``.
* ``"omega>=x"``: upper bounds ``log2 R~/omega``; they remain valid whenever ``omega >= x``.

:class:`RateBounds` reports the interval for ``omega = x`` exactly, and also the one-sided
intervals that hold if only ``omega <= x`` (or ``omega >= x``) is known.

* Sandwich (paper 1, Prop. 3.1): ``log2 Q~(T)/omega <= r(T) <= log2 R~(T)/omega``.
* Tight supports (Strassen 1991; CVZ Cor. 4.5): ``log2 Q~(T) >= min_i H(P_i)`` for every law P
  on the support, so ``r(T) >= min_i H(P_i)/omega``.
* Quantum functionals (CVZ; paper 2, eq. (dual)): for every probability vector theta and positive
  marginal guesses m_i, ``r(T) <= (1/2) max_{u in S} sum_i -theta_i log2 m_i(u_i)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from flint import arb

from ._numbers import ball, binary_entropy, check_omega, enclosure, entropy, frac_str, log2, precise, to_fraction
from .decomposition import is_tight
from .errors import InconsistentBounds, InvalidOmega, InvalidTensor, LaserTensorError
from .tensor import Index, Tensor

W_STAR = {Fraction(9, 4): Fraction("0.427104823989094"), Fraction("2.371339"): Fraction("0.414293282739670")}
"""Certified r(W) lower bounds of paper 1 (Theorem 5.4), keyed by omega."""


VALIDITY = ("any", "omega<=x", "omega>=x", "omega=x")
_INPUTS = {
    "any": "valid for every omega",
    "omega<=x": "valid if omega <= {x}",
    "omega>=x": "valid if omega >= {x}",
    "omega=x": "valid only if omega = {x} exactly",
}
_ALLOWED = {
    "omega=x": {"any", "omega<=x", "omega>=x", "omega=x"},
    "omega<=x": {"any", "omega<=x"},
    "omega>=x": {"any", "omega>=x"},
}


@dataclass
class Bound:
    """One rigorous bound on r(T): an Arb ball ``value``, the method, its source, and when it is valid.

    ``validity`` is ``"any"`` (every omega), ``"omega<=x"``, ``"omega>=x"`` or ``"omega=x"``
    (a theorem stated only for omega = x, such as paper 2's results under omega = 9/4), where x
    is the omega input of the :class:`RateBounds` it belongs to. ``inputs`` says the same in words.
    """

    value: arb
    method: str
    validity: str = "any"
    source: str = ""
    inputs: str = ""

    def __post_init__(self) -> None:
        if self.validity not in VALIDITY:
            raise ValueError(f"validity must be one of {VALIDITY}")

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict (value as an outward-rounded enclosure)."""
        return {
            "value": enclosure(self.value, 10),
            "method": self.method,
            "validity": self.validity,
            "inputs": self.inputs,
            "source": self.source,
        }


@dataclass
class RateBounds:
    """Bounds on r(T) computed with omega input ``x = self.omega``.

    ``lower``, ``upper`` and ``interval`` are the best bounds **if omega = x exactly** (every
    bound applies then). If you only know an inequality, use :meth:`under`:
    ``under("omega<=x")`` keeps lower bounds valid for omega <= x and only omega-free upper
    bounds; ``under("omega>=x")`` the reverse. ``candidates`` lists every bound with its validity.

    ``inconsistent`` is True when the best lower bound exceeds the best upper bound at omega = x.
    All bounds are proved, so this means the assumption omega = x is impossible (for example
    W at omega = 3: the laser gives r(W) >= 0.3669 for all omega <= 3, while omega = 3 would force
    r(W) <= 1/3). ``fingerprint`` identifies the tensor independently of its name.
    """

    tensor: str
    omega: Fraction
    lower: Bound | None = None
    upper: Bound | None = None
    candidates: list[Bound] = field(default_factory=list)
    kinds: dict[int, str] = field(default_factory=dict)
    fingerprint: dict[str, Any] | None = None

    def add(self, b: Bound, kind: str) -> None:
        """Record bound ``b`` (``kind`` is ``"lower"`` or ``"upper"``), keeping the best of each kind."""
        if kind not in ("lower", "upper"):
            raise ValueError("kind is 'lower' or 'upper'")
        if (kind, b.validity) in (("lower", "omega>=x"), ("upper", "omega<=x")):
            raise ValueError(f"a {kind} bound with validity {b.validity} is not one this package produces")
        b.inputs = _INPUTS[b.validity].format(x=frac_str(self.omega))
        self.candidates.append(b)
        self.kinds[id(b)] = kind
        if kind == "lower" and (self.lower is None or b.value.lower() > self.lower.value.lower()):
            self.lower = b
        if kind == "upper" and (self.upper is None or b.value.upper() < self.upper.value.upper()):
            self.upper = b

    def under(self, assumption: str = "omega=x") -> tuple[Bound | None, Bound | None]:
        """Best (lower, upper) valid under ``"omega=x"``, ``"omega<=x"`` or ``"omega>=x"``."""
        ok = _ALLOWED
        if assumption not in ok:
            raise ValueError("assumption is 'omega=x', 'omega<=x' or 'omega>=x'")
        lows = [b for b in self.candidates if self.kinds[id(b)] == "lower" and b.validity in ok[assumption]]
        ups = [b for b in self.candidates if self.kinds[id(b)] == "upper" and b.validity in ok[assumption]]
        lo = max(lows, key=lambda b: b.value.lower(), default=None)  # type: ignore[arg-type,return-value]
        hi = min(ups, key=lambda b: b.value.upper(), default=None)  # type: ignore[arg-type,return-value]
        return lo, hi

    @precise
    def interval_under(self, assumption: str = "omega=x") -> tuple[float, float]:
        """:meth:`under` as floats rounded outward; 0 / inf where no bound applies."""
        lo, hi = self.under(assumption)
        return (float(lo.value.lower()) if lo else 0.0, float(hi.value.upper()) if hi else math.inf)

    @property
    @precise
    def interval(self) -> tuple[float, float]:
        """(best lower, best upper) if omega = x exactly, as floats rounded outward; (0, inf) if none."""
        return self.interval_under("omega=x")

    @precise
    def inconsistent_under(self, assumption: str = "omega=x") -> bool:
        """True if, under ``assumption``, the best lower bound exceeds the best upper bound.

        All bounds are proved, so this means the assumption itself is false: ``"omega>=x"``
        inconsistent means omega < x; ``"omega<=x"`` inconsistent means omega > x.
        """
        lo, hi = self.under(assumption)
        return bool(lo and hi and lo.value.lower() > hi.value.upper())

    @property
    def inconsistent(self) -> bool:
        """True if the bounds at omega = x contradict each other, i.e. omega = x is impossible."""
        return self.inconsistent_under("omega=x")

    def check_consistent(self) -> None:
        """Raise :class:`InconsistentBounds` if :attr:`inconsistent`."""
        if self.inconsistent:
            lo, hi = self.lower, self.upper
            assert lo is not None and hi is not None
            raise InconsistentBounds(
                f"at omega = {frac_str(self.omega)} the lower bound {float(lo.value.lower()):.10f} ({lo.method}, "
                f"{lo.inputs}) exceeds the upper bound {float(hi.value.upper()):.10f} ({hi.method}, {hi.inputs})",
                f"all bounds are proved, so omega = {frac_str(self.omega)} is impossible; "
                f"under('omega<=x') / under('omega>=x') still give valid one-sided bounds",
            )

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict: the interval if omega = x exactly, the one-sided intervals, every candidate."""

        def side(a: str) -> dict[str, Any]:
            lo, hi = self.under(a)
            return {"lower": lo.to_json() if lo else None, "upper": hi.to_json() if hi else None}

        return {
            "tensor": self.tensor,
            "fingerprint": self.fingerprint,
            "omega": frac_str(self.omega),
            "inconsistent": self.inconsistent,
            "inconsistent_if_omega_at_most": self.inconsistent_under("omega<=x"),
            "inconsistent_if_omega_at_least": self.inconsistent_under("omega>=x"),
            "lower": self.lower.to_json() if self.lower else None,
            "upper": self.upper.to_json() if self.upper else None,
            "if_omega_at_most": side("omega<=x"),
            "if_omega_at_least": side("omega>=x"),
            "all": [dict(b.to_json(), kind=self.kinds[id(b)]) for b in self.candidates],
        }

    @precise
    def __repr__(self) -> str:
        lo, hi = self.interval
        tag = "; INCONSISTENT: omega = x is impossible" if self.inconsistent else ""
        return f"RateBounds({self.tensor}: {lo:.10f} <= r <= {hi:.10f} if omega = {frac_str(self.omega)} exactly{tag})"


# ------------------------------------------------------------ general bounds
@precise
def sandwich(log2_subrank_lower: object, log2_rank_upper: object, omega: object) -> tuple[arb, arb]:
    """``(log2 Q~/omega, log2 R~/omega)`` as balls. Inputs may be rationals or balls.

    The lower bound stays valid for any true omega <= the input, the upper for any true omega >= it.
    """
    w = ball(check_omega(omega))
    lq = log2_subrank_lower if isinstance(log2_subrank_lower, arb) else ball(to_fraction(log2_subrank_lower))
    lr = log2_rank_upper if isinstance(log2_rank_upper, arb) else ball(to_fraction(log2_rank_upper))
    return lq / w, lr / w


def _marginals(S: list[Index], P: list[Fraction]) -> list[dict[int, Fraction]]:
    M: list[dict[int, Fraction]] = [{}, {}, {}]
    for s, p in zip(S, P):
        for i in range(3):
            M[i][s[i]] = M[i].get(s[i], Fraction(0)) + p
    return M


@precise
def support_lower_bound(support: list[Index], P: list[object], omega: object) -> arb:
    """``min_i H(P_i)/omega`` for a law P on a TIGHT support (raises if not tight)."""
    S = [tuple(s) for s in support]
    if not is_tight(S):  # type: ignore[arg-type]
        raise InvalidTensor("support is not tight", "the subrank formula needs tightness; use quantum_upper_bound only")
    w = check_omega(omega)
    PP = [to_fraction(p) if not isinstance(p, int) else Fraction(p) for p in P]
    if len(PP) != len(S):
        raise InvalidTensor("P needs one weight per support element", f"got {len(PP)} for {len(S)}")
    if min(PP) < 0:
        raise InvalidTensor("P has negative entries", "give nonnegative weights")
    tot = sum(PP)
    if tot == 0:
        raise InvalidTensor("P has total weight 0", "give nonnegative weights, not all zero")
    PP = [p / tot for p in PP]
    M = _marginals(S, PP)  # type: ignore[arg-type]
    hs = [entropy(list(m.values())) for m in M]
    lo = min(hs, key=lambda h: h.lower())
    return lo / ball(w)


@precise
def quantum_upper_bound(support: list[Index], theta: list[object], marginals: list[dict[int, object]]) -> arb:
    """``(1/2) max_{u in S} sum_i -theta_i log2 m_i(u_i)``: a rate upper bound valid for every omega.

    ``theta`` (nonnegative, not all zero) is normalised to sum 1. Each ``marginals[i]``
    (label -> positive weight) is normalised to a probability vector over its labels,
    as the bound requires; passing counts is fine.
    """
    th = [Fraction(t) if isinstance(t, int) else to_fraction(t) for t in theta]
    if len(th) != 3 or min(th) < 0 or sum(th) <= 0:
        raise InvalidTensor("theta must be three nonnegative weights, not all zero", "e.g. theta=[1, 1, 1]")
    z = sum(th)
    th = [t / z for t in th]
    probs: list[dict[int, Fraction]] = []
    for i in range(3):
        mi = {int(k): to_fraction(v) for k, v in marginals[i].items()}
        if any(v <= 0 for v in mi.values()):
            raise InvalidTensor(f"marginal guess for leg {i} has a nonpositive weight", "weights must be positive")
        tot = sum(mi.values(), Fraction(0))
        probs.append({k: v / tot for k, v in mi.items()})
    best = None
    for u in support:
        v = arb(0)
        for i in range(3):
            m = probs[i].get(u[i])
            if m is None:
                raise InvalidTensor(f"marginal guess for leg {i}, label {u[i]} is missing", "use P's marginals")
            v -= ball(th[i]) * log2(ball(m))
        best = v if best is None or v.upper() > best.upper() else best
    if best is None:
        raise InvalidTensor("empty support", "")
    return best / 2


def optimise_support_witness(support: list[Index], iters: int = 3000) -> dict[str, Any]:
    """Numerical witness ``{"counts": [...], "theta": [...]}`` in paper 2's format.

    ``counts`` (positive ints) define a law P (smoothed max-min marginal entropy,
    continuation in the smoothing parameter) for the lower bound; ``theta`` (ints)
    and optional ``upper_counts`` (marginal guesses) give the quantum-functional
    upper bound, improved by alternating theta and argmax_P sum_i theta_i H(P_i).
    Deterministic. Pass it to :func:`support_bounds` for rigorous numbers.
    """
    import numpy as np

    S = [tuple(s) for s in support]
    n = len(S)
    labels = [sorted({s[i] for s in S}) for i in range(3)]
    idx = [{x: k for k, x in enumerate(labels[i])} for i in range(3)]
    A = [np.zeros((len(labels[i]), n)) for i in range(3)]
    for j, s in enumerate(S):
        for i in range(3):
            A[i][idx[i][s[i]], j] = 1

    def objective(x: Any, beta: float) -> tuple[float, Any]:
        p = np.exp(x - x.max())
        p /= p.sum()
        H, G = [], []
        for i in range(3):
            m = np.maximum(A[i] @ p, 1e-300)
            H.append(float(-(m * np.log2(m)).sum()))
            G.append(-(A[i].T @ (np.log2(m) + 1 / math.log(2))))
        Ha = np.array(H)
        e = np.exp(-beta * (Ha - Ha.min()))
        w = e / e.sum()
        g = sum(wi * gi for wi, gi in zip(w, G))
        return float(Ha.min() - math.log(e.sum()) / beta), p * (g - p @ g)

    x = np.zeros(n)
    for beta in (10.0, 1e2, 1e3, 1e4, 1e5, 1e6):
        eta = 1.0
        v, g = objective(x, beta)
        for _ in range(iters):
            xn = x + eta * g
            vn, gn = objective(xn, beta)
            if vn >= v:
                x, v, g = xn, vn, gn
                eta *= 1.2
            else:
                eta *= 0.5
                if eta < 1e-14:
                    break
    p = np.exp(x - x.max())
    p /= p.sum()
    counts = np.maximum(1, np.rint(p * 10**10)).astype(int)

    def theta_for(cnt: Any) -> tuple[list[float], float]:
        m = [A[i] @ cnt / cnt.sum() for i in range(3)]
        cost = np.array([[-math.log2(m[i][idx[i][s[i]]]) for i in range(3)] for s in S])
        th = _minimax_theta(cost)
        return th, float((cost @ np.array(th)).max())

    theta, best = theta_for(counts)
    upper_counts = counts
    # alternate: P_theta = argmax sum_i theta_i H(P_i), then re-optimise theta at its marginals
    y = x.copy()
    for _ in range(6):
        th = np.array(theta)

        def weighted(z: Any, th: Any = th) -> tuple[float, Any]:
            q = np.exp(z - z.max())
            q /= q.sum()
            val, g = 0.0, np.zeros(n)
            for i in range(3):
                m = np.maximum(A[i] @ q, 1e-300)
                val += th[i] * float(-(m * np.log2(m)).sum())
                g += th[i] * -(A[i].T @ (np.log2(m) + 1 / math.log(2)))
            return val, q * (g - q @ g)

        eta = 1.0
        v, g = weighted(y)
        for _ in range(iters):
            yn = y + eta * g
            vn, gn = weighted(yn)
            if vn >= v:
                y, v, g = yn, vn, gn
                eta *= 1.2
            else:
                eta *= 0.5
                if eta < 1e-14:
                    break
        q = np.exp(y - y.max())
        q /= q.sum()
        cnt = np.maximum(1, np.rint(q * 10**10)).astype(int)
        th2, val2 = theta_for(cnt)
        if val2 < best - 1e-15:
            theta, best, upper_counts = th2, val2, cnt
        else:
            break
    out: dict[str, Any] = {"counts": [int(c) for c in counts], "theta": [int(round(t * 10**9)) for t in theta]}
    if upper_counts is not counts:
        out["upper_counts"] = [int(c) for c in upper_counts]
    return out


def _minimax_theta(cost: Any) -> list[float]:
    """argmin over the 2-simplex of max_u theta . cost[u] (exact enumeration of vertices)."""
    import numpy as np

    C = np.unique(np.round(cost, 12), axis=0)
    cands = [np.eye(3)[i] for i in range(3)]
    k = len(C)
    for a in range(k):
        for b in range(a + 1, k):
            d = C[a] - C[b]
            for i, j in ((0, 1), (0, 2), (1, 2)):  # edges theta_i + theta_j = 1
                den = d[i] - d[j]
                if abs(den) > 1e-15:
                    t = -d[j] / den
                    if 0 <= t <= 1:
                        th = np.zeros(3)
                        th[i], th[j] = t, 1 - t
                        cands.append(th)
            if k <= 40:
                for c in range(b + 1, k):
                    M = np.array([C[a] - C[b], C[a] - C[c], [1.0, 1.0, 1.0]])
                    if abs(np.linalg.det(M)) > 1e-14:
                        th = np.linalg.solve(M, [0, 0, 1])
                        if th.min() >= -1e-15:
                            cands.append(np.maximum(th, 0))
    vals = [float((C @ th).max()) for th in cands]
    return list(cands[int(np.argmin(vals))])


@precise
def support_bounds(support: list[Index], witness: dict[str, Any], omega: object) -> tuple[arb | None, arb]:
    """Rigorous ``(lower, upper)`` from a witness: lower is None unless the support is tight."""
    S = [tuple(s) for s in support]
    n = witness["counts"]
    tot = sum(n)
    P = [Fraction(x, tot) for x in n]
    nu = witness.get("upper_counts", n)
    M = _marginals(S, [Fraction(x, sum(nu)) for x in nu])  # type: ignore[arg-type]
    up = quantum_upper_bound(S, list(witness["theta"]), M)  # type: ignore[arg-type]
    lo = support_lower_bound(S, P, omega) if is_tight(S) else None  # type: ignore[arg-type]
    return lo, up


# ------------------------------------------------------------- known formulas
@precise
def pair_transfer(q: int, omega: object = "9/4") -> arb:
    """Paper 2, Thm 6.2: ``r(cw_q) >= w* + log2(q)/3``, also for CW_q.

    Paper 2 states it only under (S), omega = 9/4 exactly, so other values are refused.
    """
    w = check_omega(omega)
    if w != Fraction(9, 4):
        raise InvalidOmega(
            f"pair transfer is stated only for omega = 9/4, not {frac_str(w)}",
            "paper 2, Thm 6.2 is conditional on (S): omega = 9/4",
        )
    return ball(W_STAR[w]) + log2(q) / 3


@precise
def cw_binary_support_upper(q: int) -> arb:
    """Paper 2: ``r(cw_q) <= h(1/3)/2 + log2(q)/3`` (quantum functionals, any omega)."""
    return binary_entropy(Fraction(1, 3)) / 2 + log2(q) / 3


@precise
def CW_degree_tilt_upper(q: int) -> arb:
    """Paper 2: ``r(CW_q) <= [log2(1+qt+t^2) - (2/3) log2 t]/2`` at ``t = (sqrt(q^2+32)-q)/8``."""
    t = ((arb(q * q + 32)).sqrt() - q) / 8
    return (log2(1 + q * t + t * t) - 2 * log2(t) / 3) / 2


@precise
def null_algebra_rate(q: int) -> arb:
    """Paper 2, Thm 5.1 (proved, no omega input), q >= 4: ``r(A_q) = 1/2 + log2(q)/4``."""
    if q < 4:
        raise InvalidTensor("the exact formula needs q >= 4", "use rate_bounds(null_algebra(q)) for q = 2, 3")
    return arb(1) / 2 + log2(q) / 4


@precise
def group_algebra_rate(degrees: list[int], omega: object = "9/4") -> arb:
    """Paper 2 (under (S), omega = 9/4): ``r(C[G]) = log2(sum_i d_i^omega)/omega`` for irrep degrees d_i.

    The same formula is the rate of any direct sum of squares ``(+)_i <d_i,d_i,d_i>``. Paper 2
    states it under (S); ``rate_bounds`` therefore uses it only at omega = 9/4.
    """
    w = ball(check_omega(omega))
    z = sum(((w * arb(d).log()).exp() for d in degrees), arb(0))
    return log2(z) / w


@precise
def rectangle_rate(a: int, b: int, c: int) -> arb:
    """Paper 2 (proved): ``r(<a,b,c>) = log2(xy)/2`` with x <= y the two smallest of a, b, c."""
    x, y, _ = sorted((a, b, c))
    return log2(x * y) / 2


def _paper_witness(S: list[Index]) -> dict[str, Any] | None:
    """Paper 2's shipped witness if S is exactly the support of one of its rows."""
    from . import families as F
    from .bundled import support_witnesses

    data = support_witnesses()
    for q in (2, 3):
        if sorted(S) == F.null_algebra(q).support:
            # paper 2 lists A_q's support as (0,0,0), (i,0,i)..., (0,i,i)...; reorder to S
            order = [(0, 0, 0)] + [(i, 0, i) for i in range(1, q + 1)] + [(0, i, i) for i in range(1, q + 1)]
            w = data[f"A{q}"]
            cnt = dict(zip(order, w["counts"]))
            return {"counts": [cnt[tuple(t)] for t in S], "theta": w["theta"]}
    for r in F.qutrit_strata():
        if sorted(S) == r["support"] and r["id"] in data:
            return data[r["id"]]  # type: ignore[no-any-return]
    return None


# ------------------------------------------------------------------ dispatcher
@precise
def rate_bounds(
    tensor: Tensor | str, omega: object = "9/4", *, laser_level: int | None = None, use_laser: bool = True, strict: bool = False
) -> RateBounds:
    """Best known/computable bounds on ``r(T)`` from everything in this package.

    Known families (W, CW_q, cw_q, C[x]/x^k, A_q, unit, matmul ``<l,m,n>``, group algebras
    C[G]) use the formulas and shipped certificates of the two papers; every tensor gets the
    flattening cap and support/quantum bounds (and a laser bound if a suitable level
    decomposition exists). Each bound records which way it stays valid in omega (see
    :class:`Bound`). The tensor is named by :func:`~lasertensor.families.identify` if it is a
    built-in family member, otherwise ``"<its name> (custom)"``; its own name is never trusted.

    ``omega`` must lie in [2, 3]. If the bounds contradict each other at omega = x the result
    has ``inconsistent = True`` (omega = x is impossible); with ``strict=True`` that raises
    :class:`~lasertensor.InconsistentBounds` instead.
    """
    from . import families as F

    T = F.parse_name(tensor) if isinstance(tensor, str) else tensor
    w = check_omega(omega)
    wb = ball(w)
    ident = F.identify(T)
    out = RateBounds(ident["name"] if ident else _custom_name(T), w, fingerprint=T.fingerprint())
    fam, params = (ident["family"], ident["params"]) if ident else (None, ())
    S = T.support
    if not S:
        out.add(Bound(arb(0), "zero tensor"), "lower")
        out.add(Bound(arb(0), "zero tensor"), "upper")
        return out
    if fam == "unit":
        v = log2(params[0]) / wb
        out.add(Bound(v, "unit tensor: log2 Q~/omega, Q~ = r", "omega<=x", "paper 1, Prop. 3.1"), "lower")
        out.add(Bound(v, "unit tensor: log2 R~/omega, R~ = r", "omega>=x", "paper 1, Prop. 3.1"), "upper")
        return _finish(out, strict)
    if fam == "matmul":
        v = rectangle_rate(*params)
        out.add(Bound(v, "rectangle: half the smaller cut (exact)", "any", "paper 2, Lemma (root), proved"), "lower")
        out.add(Bound(v, "rectangle: half the smaller cut (exact)", "any", "paper 2, Lemma (root), proved"), "upper")
        return _finish(out, strict)
    # every tensor: r(T) <= log2 Q~/2 <= (1/2) log2 (min flattening rank)
    fr = min(T.flattening_ranks())
    out.add(
        Bound(
            log2(fr) / 2,
            "flattening cap: (1/2) log2 min flattening rank",
            "any",
            "paper 2, Prop. (spectral duality): r <= log2 Q~/2, and Q~ <= every flattening rank",
        ),
        "upper",
    )
    # generic: support/quantum
    witnesses = [("paper 2 witness", _paper_witness(S)), ("optimised witness", None)]
    for label, wit in witnesses:
        try:
            wit = wit if wit is not None else (optimise_support_witness(S) if label.startswith("opt") else None)
            if wit is None:
                continue
            lo, up = support_bounds(S, wit, w)
            out.add(Bound(up, f"quantum functional ({label})", "any", "CVZ 2023; paper 2 eq. (dual)"), "upper")
            if lo is not None:
                out.add(
                    Bound(lo, f"tight support: min_i H(P_i)/omega ({label})", "omega<=x", "Strassen 1991; paper 2 §6"), "lower"
                )
        except InvalidTensor:
            pass
    s9 = w == Fraction(9, 4)  # (S): results paper 2 states only for omega = 9/4
    if fam == "W":
        out.add(Bound(log2(2) / wb, "log2 R~(W)/omega, R~(W) = 2", "omega>=x", "paper 1, Cor. 4.1"), "upper")
    if fam == "cw":
        q = params[0]
        out.add(Bound(log2(q + 2) / wb, "log2 R~/omega, border rank q+2", "omega>=x", "CW90; paper 1, Prop. 6.1"), "upper")
        out.add(Bound(cw_binary_support_upper(q), "binary support", "any", "paper 2 §6"), "upper")
        if s9:
            out.add(Bound(pair_transfer(q, w), "pair transfer from W", "omega=x", "paper 2, Thm 6.2 (under (S))"), "lower")
    if fam == "CW":
        q = params[0]
        out.add(Bound(log2(q + 2) / wb, "log2 R~/omega, border rank q+2", "omega>=x", "CW90"), "upper")
        out.add(Bound(CW_degree_tilt_upper(q), "degree tilt", "any", "paper 2 §6"), "upper")
        if s9:
            out.add(
                Bound(pair_transfer(q, w), "pair transfer (CW_q restricts to cw_q)", "omega=x", "paper 2, Thm 6.2 (under (S))"),
                "lower",
            )
    if fam == "truncated_polynomial":
        out.add(Bound(log2(params[0]) / wb, "log2 R~/omega, asymptotic rank k", "omega>=x", "paper 2 §6"), "upper")
    if fam == "null_algebra":
        q = params[0]
        if q >= 4:
            v = null_algebra_rate(q)
            out.add(Bound(v, "shared leg (exact)", "any", "paper 2, Thm 5.1"), "lower")
            out.add(Bound(v, "quantum (exact)", "any", "paper 2, Thm 5.1"), "upper")
        else:
            out.add(Bound(log2(q) / 2, "partial sum", "any", "paper 2"), "lower")
            out.add(Bound(log2(q + 1) / wb, "log2 R~/omega, smoothing R~ = q+1", "omega>=x", "Strassen 1991"), "upper")
    if fam == "group_algebra" and s9:
        v = group_algebra_rate(F.group_degrees(params[0]), w)
        src = "paper 2, Applications (Wedderburn; under (S))"
        out.add(Bound(v, "group algebra: log2(sum d_i^omega)/omega (exact)", "omega=x", src), "lower")
        out.add(Bound(v, "group algebra: log2(sum d_i^omega)/omega (exact)", "omega=x", src), "upper")
    if use_laser:
        try:
            from .laser.api import laser_bound

            level = laser_level or (16 if fam == "W" else 8)
            tries = [laser_bound(T, omega=frac_str(w), level=level)]
            for lv in (4, 2):
                if lv < level:
                    r2 = laser_bound(T, omega=frac_str(w), level=lv, source="auto")
                    if r2.source.startswith("bundled"):
                        tries.append(r2)
                        break
            for res in tries:
                if res.verified:
                    out.add(
                        Bound(
                            res.verification.best.rate,
                            f"laser (Le Gall recursion, power {res.level})",  # type: ignore[union-attr]
                            "omega<=x",
                            res.source,
                        ),
                        "lower",
                    )
        except LaserTensorError:  # the laser part is optional: no level structure, search failed, ...
            pass
    return _finish(out, strict)


def _finish(out: RateBounds, strict: bool) -> RateBounds:
    if strict:
        out.check_consistent()
    return out


def _custom_name(T: Tensor) -> str:
    from .laser.family import custom_label

    return custom_label(T.name or "tensor")
