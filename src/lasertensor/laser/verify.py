"""Exact checker for Le Gall recursion certificates.

For each node with support ``S``, values ``v_s`` (from the previous level) and
witness ``(f, P)`` the checker:

1. rebuilds ``S`` and the label set from the family (the certificate's copy
   must match);
2. forms ``Q(u) ∝ prod_i f(i, u_i)`` exactly and checks that ``P`` is a positive
   probability vector whose three marginals equal those of ``Q`` exactly, so
   ``Q`` is the maximum-entropy law with ``P``'s marginals and
   ``H(Q) - H(P) = D(P || Q)``;
3. evaluates the laser bound
   ``v >= (1/3) sum_i H(P_i) + sum_s P_s v_s - D(P || Q)``
   in 256-bit Arb ball arithmetic (all logs base 2).

The top node at power ``m`` bounds ``log2 V_{rho/3}(T^{(x)m})``. Mode ``B``
(Le Gall's Algorithm B) additionally requires ``P == Q``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from itertools import permutations
from math import prod
from typing import Any

from flint import arb

from .._numbers import LN2, ball, enclosure, log2
from ..errors import CertificateError
from .certificate import Certificate, Node, node_key

Triple = tuple[int, int, int]


def _require(ok: bool, msg: str, hint: str = "") -> None:
    if not ok:
        raise CertificateError(msg, hint or "the certificate does not prove the claimed bound; re-run the search")


def check_witness(node: Node, S: list[Triple], mode: str, where: str) -> tuple[list[Fraction], list[Fraction], dict]:
    _require(list(map(tuple, node.support)) == S, f"{where}: support mismatch",
             "node support must equal the family's sub-blocks in sorted order")
    labels = sorted({(i, x) for s in S for i, x in enumerate(s)})
    _require([tuple(x) for x in node.labels] == labels, f"{where}: label mismatch")
    _require(len(node.factors) == len(labels), f"{where}: wrong number of factors")
    f = dict(zip(labels, node.factors))
    _require(min(f.values()) > 0, f"{where}: nonpositive factor")
    w = [prod(f[i, x] for i, x in enumerate(s)) for s in S]
    Z = sum(w)
    Q = [x / Z for x in w]
    P = list(node.probabilities)
    _require(len(P) == len(S) and min(P) > 0 and sum(P) == 1, f"{where}: P is not a positive probability vector")
    if mode == "B":
        _require(P == Q, f"{where}: Algorithm B requires P = Q")
    M: dict[tuple[int, int], Fraction] = {}
    for i, x in labels:
        J = [j for j, s in enumerate(S) if s[i] == x]
        M[i, x] = sum((P[j] for j in J), Fraction(0))
        _require(M[i, x] == sum((Q[j] for j in J), Fraction(0)), f"{where}: marginals of P and Q differ",
                 "P must have exactly the marginals of the product-form Q")
    return P, Q, M


def score(node: Node, S: list[Triple], values: list[arb], mode: str, where: str) -> tuple[arb, arb, dict[str, Any]]:
    """Laser lower bound (bits) at one node, the penalty D(P||Q) (bits), and diagnostics."""
    P, Q, M = check_witness(node, S, mode, where)
    h = arb(0)
    for x in M.values():
        b = ball(x)
        h -= b * log2(b)
    h /= 3
    penalty = arb(0)
    for p, q in zip(P, Q):
        if p != q:
            penalty += ball(p) * log2(ball(p / q))
    val = h + sum((ball(p) * v for p, v in zip(P, values)), arb(0)) - penalty
    return val, penalty, {"P": P, "Q": Q, "M": M}


@dataclass
class LevelResult:
    m: int
    log2_value: arb                 # ball for the lower bound on log2 V_tau(T^{(x)m})
    penalty: arb
    rate: arb                       # log2_value / (m * rho)
    margin: arb | None              # 2^{log2_value} - rank_upper^m

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"m": self.m, "log2_value": enclosure(self.log2_value),
                               "rate_lower": enclosure(self.rate), "penalty_bits": enclosure(self.penalty, 18)}
        if self.margin is not None:
            out["value_minus_rank"] = enclosure(self.margin, 12)
            out["proves_omega_below_rho"] = bool(self.margin > 0)
        return out


@dataclass
class Verification:
    """Outcome of :func:`verify`. ``ok`` is True only if every check passed."""

    ok: bool
    certificate: Certificate
    levels: dict[int, LevelResult] = field(default_factory=dict)
    block_values: dict[str, arb] = field(default_factory=dict)
    error: dict[str, str] | None = None
    optimality: dict[str, str] = field(default_factory=dict)

    @property
    def best(self) -> LevelResult:
        """The power with the largest certified rate (every power's bound is valid)."""
        return max(self.levels.values(), key=lambda r: (r.rate.lower(), r.m))

    def to_json(self) -> dict[str, Any]:
        c = self.certificate
        out: dict[str, Any] = {"verified": self.ok, "family": c.family.name, "rho": str(c.rho),
                               "mode": c.mode, "levels": [r.to_json() for r in self.levels.values()]}
        if self.ok:
            b = self.best
            out["best"] = b.to_json()
            out["omega_upper_bound"] = str(c.rho) if b.margin is not None and b.margin > 0 else None
        if self.error:
            out["error"] = self.error
        if self.optimality:
            out["optimality"] = self.optimality
        return out


def verify(cert: Certificate, *, local_optimality: bool = False) -> Verification:
    """Re-check a certificate from scratch. Never raises on a bad certificate: see ``.ok`` / ``.error``."""
    res = Verification(False, cert)
    try:
        _run(cert, res, local_optimality)
        res.ok = True
    except CertificateError as e:
        res.error = e.to_dict()
    return res


def _run(cert: Certificate, res: Verification, local_optimality: bool) -> None:
    fam = cert.family
    _require(cert.mode in ("full", "B"), f"unknown mode {cert.mode!r}", "mode is 'full' or 'B'")
    _require(cert.rho > 0, "rho must be positive")
    expected = [2**j for j in range(len(cert.levels))]
    _require(cert.levels == expected, f"levels must be {expected}", "the recursion doubles: 1, 2, 4, 8, ...")
    rho = ball(cert.rho)
    tau = rho / 3
    used: set[str] = set()
    prev: dict[Triple, arb] = {}
    for m in cert.levels:
        S = fam.support(m)
        curr: dict[Triple, arb] = {}
        for t in S:
            if t != tuple(sorted(t)):
                continue
            val = fam.leaf(m, t, tau)
            if val is None:
                key = node_key(m, t)
                _require(key in cert.nodes, f"missing node {key}")
                used.add(key)
                sub = fam.splits(m, t)
                v = [prev[s] + prev[(t[0] - s[0], t[1] - s[1], t[2] - s[2])] for s in sub]
                val, _, diag = score(cert.nodes[key], sub, v, cert.mode, key)
                if local_optimality:
                    res.optimality[key] = _optimality(sub, v, diag)
            res.block_values[node_key(m, t)] = val
            for u in set(permutations(t)):
                curr[u] = val  # type: ignore[index]
        key = node_key(m, None)
        _require(key in cert.nodes, f"missing node {key}")
        used.add(key)
        total, pen, diag = score(cert.nodes[key], S, [curr[s] for s in S], cert.mode, key)
        if local_optimality:
            res.optimality[key] = _optimality(S, [curr[s] for s in S], diag)
        margin = None
        if fam.rank_upper is not None:
            margin = (total * LN2).exp() - arb(fam.rank_upper) ** m
        res.levels[m] = LevelResult(m, total, pen, total / (m * rho), margin)
        prev = curr
    extra = set(cert.nodes) - used
    _require(not extra, f"unexpected nodes {sorted(extra)[:3]}", "remove nodes the family does not use")


def _optimality(S: list[Triple], values: list[arb], diag: dict[str, Any]) -> str:
    """Paper 1's local-optimality test for the recursive objective (nats). Diagnostic only."""
    P, Q, M = diag["P"], diag["Q"], diag["M"]
    logM = {k: ball(x).log() for k, x in M.items()}
    g = [v * LN2 - ball(p / q).log() - sum(logM[k] for k in enumerate(s)) / 3
         for v, p, q, s in zip(values, P, Q, S)]
    if P == Q and all(abs(x - g[0]) < arb("1e-12") for x in g):
        return "global tangent"
    if not min(Q) > Fraction(4, 10**12):
        return "not checked: local radius too large"
    if not all(Fraction(96, 100) < p / q < Fraction(106, 100) for p, q in zip(P, Q)):
        return "not checked: ratio outside range"
    if not _spectrum_ok(S, Q, M):
        return "not checked: spectral test failed"
    mean = sum((ball(q) * x for q, x in zip(Q, g)), arb(0))
    var = sum((ball(q) * (x - mean) ** 2 for q, x in zip(Q, g)), arb(0))
    return "local ball" if var < arb("1e-24") else "not checked: weighted gradient too large"


def _spectrum_ok(S: list[Triple], Q: list[Fraction], M: dict) -> bool:
    from flint import arb_mat, fmpq_mat

    A = [[int(s[i] == x) for s in S] for i, x in M]
    echelon, rank = fmpq_mat(A).transpose().rref()
    piv = [next(j for j in range(len(A)) if echelon[i, j] != 0) for i in range(rank)]
    R = arb_mat([A[j] for j in piv])
    RQ = arb_mat([[x * ball(a) for x, a in zip(A[j], Q)] for j in piv])
    T = RQ * arb_mat(A).transpose()
    L = arb_mat([[T[i, j] / ball(a) for j, a in enumerate(M.values())] for i in range(rank)])
    C = L * T.transpose() - (RQ * R.transpose()) * (arb(2) / 5)
    for k in range(rank):
        if not C[k, k] > 0:
            return False
        for i in range(k + 1, rank):
            factor = C[i, k] / C[k, k]
            for j in range(k + 1, i + 1):
                C[i, j] = C[i, j] - factor * C[j, k]
    return True
