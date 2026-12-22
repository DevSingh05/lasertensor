"""Numerical witness search for Le Gall's recursion (numpy only).

The search proposes rational witnesses; it proves nothing. Always pass its
output to :func:`lasertensor.laser.verify.verify` (``laser_bound`` does this
for you and sets ``verified``).

Port of the papers' ``cw_search.py``: at each node solve the stationarity
equations of the laser objective by homotopy continuation from the uniform
law (Levenberg-Marquardt with central-difference Jacobians), then round the
product-form factors to 16 significant digits and correct ``P`` inside the
exact rational kernel of the marginal map, so the marginals match exactly.
The procedure is deterministic: no random numbers are used.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from fractions import Fraction
from itertools import permutations
from math import log
from typing import Any

from .._numbers import to_fraction
from ..decomposition import _nullspace_free
from ..errors import SearchFailed, SearchTimeout
from .certificate import Certificate, Node, node_key
from .family import LaserFamily

Triple = tuple[int, int, int]
Progress = Callable[[dict[str, Any]], None]


def _np():  # noqa: ANN202
    import numpy as np

    return np


def _softmax(x):  # noqa: ANN001, ANN202
    np = _np()
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def _features(S: list[Triple], target: Triple | None):  # noqa: ANN202
    np = _np()
    labels = sorted({(i, s[i]) for s in S for i in range(3)})
    A = np.array([[int(s[i] == x) for s in S] for i, x in labels], dtype=float)

    def key(i: int, x: int) -> tuple[int, int]:
        return (target[i], min(x, target[i] - x)) if target else (0, x)

    keys = [key(*lab) for lab in labels]
    uniq = sorted(set(keys))
    B = np.array([[int(k == u) for u in uniq] for k in keys], dtype=float)
    X = A.T @ B
    _, sv, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
    U = B @ vt[sv > 1e-9].T
    return labels, A, U


def _lm(fun, z0, max_iter: int = 100, tol: float = 1e-13):  # noqa: ANN001, ANN202
    """Levenberg-Marquardt with central differences (deterministic)."""
    np = _np()
    z = np.array(z0, dtype=float)
    r = fun(z)
    cost = float(r @ r)
    lam = 1e-3
    n = len(z)
    for _ in range(max_iter):
        if cost < tol**2:
            break
        J = np.empty((len(r), n))
        for k in range(n):
            h = 1e-6 * max(1.0, abs(z[k]))
            e = np.zeros(n)
            e[k] = h
            J[:, k] = (fun(z + e) - fun(z - e)) / (2 * h)
        g = J.T @ r
        Hm = J.T @ J
        improved = False
        for _ in range(30):
            try:
                step = np.linalg.solve(Hm + lam * np.diag(np.diag(Hm) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            zn = z + step
            rn = fun(zn)
            cn = float(rn @ rn)
            if np.isfinite(cn) and cn < cost:
                z, r, cost = zn, rn, cn
                lam = max(lam / 10, 1e-15)
                improved = True
                break
            lam *= 10
        if not improved or float(np.max(np.abs(step))) < 1e-15 * (1 + float(np.max(np.abs(z)))):
            break
    return z


def _rational_pair(A, theta, p, mode: str, labels, S: list[Triple], target: Triple | None):  # noqa: ANN001, ANN202
    np = _np()
    tied: dict[tuple[int, int], Fraction] = {}
    factors = []
    for (i, x), val in zip(labels, np.exp(theta)):
        key = (target[i], min(x, target[i] - x)) if target else (0, x)
        factors.append(tied.setdefault(key, Fraction(format(float(val), ".16g"))))
    weights = []
    for col in A.T:
        w = Fraction(1)
        for j in np.flatnonzero(col):
            w *= factors[j]
        weights.append(w)
    Z = sum(weights)
    q = [w / Z for w in weights]
    if mode == "B":
        return factors, q
    groups: dict[Any, list[int]] = {}
    perms = [u for u in permutations(range(3)) if not target or tuple(target[i] for i in u) == target]
    for j, s in enumerate(S):
        pair = (s, tuple(a - b for a, b in zip(target, s))) if target else (s,)
        key = min(tuple(t[i] for i in u) for u in perms for t in pair)
        groups.setdefault(key, []).append(j)
    ids = list(groups.values())
    M = [[Fraction(int(sum(A[r, j] for j in g))) for g in ids] for r in range(A.shape[0])]
    basis, free = _nullspace_free(M, len(ids))
    # free coordinates take the rounded float correction; pivots keep M h = 0 exactly
    h = [Fraction(0)] * len(ids)
    for v, f in zip(basis, free):
        c = Fraction(format(float(p[ids[f][0]] - float(q[ids[f][0]])), ".16g"))
        h = [a + c * b for a, b in zip(h, v)]
    out = list(q)
    for g, delta in zip(ids, h):
        for j in g:
            out[j] += delta
    if min(out) <= 0 or float(np.max(np.abs(np.array([float(x) for x in out]) - p))) > 1e-8:
        raise SearchFailed("rational correction too large", "try mode='B' or a smaller level")
    return factors, out


def solve_node(S: list[Triple], values: list[float], target: Triple | None, mode: str = "full"):  # noqa: ANN201
    """Optimise one node. ``values`` in bits. Returns (value in bits, Node)."""
    np = _np()
    labels, A, U = _features(S, target)
    vbits = np.array(values, dtype=float)
    X = A.T @ U

    def equations(z, v, details: bool = False):  # noqa: ANN001, ANN202
        theta = U @ z
        logits = X @ z
        q = _softmax(logits)
        m = A @ q
        g = v - A.T @ np.log(m) / 3
        if mode == "B":
            p = q
            res = A @ (q * g) / m - q @ g
        else:
            p = _softmax(logits + g)
            res = np.log(A @ p) - np.log(m)
        if details:
            return theta, p, q, res
        return res

    vn = vbits * log(2)
    v0 = A.T @ np.log(A.mean(axis=1)) / 3
    z = np.zeros(X.shape[1])
    if X.shape[1]:
        for t in np.linspace(0, 1, 13)[1:]:
            v = (1 - t) * v0 + t * vn
            z = _lm(lambda zz, v=v: equations(zz, v), z)
            if np.max(np.abs(equations(z, v))) > 1e-8 or np.max(np.abs(z)) > 100:
                raise SearchFailed(
                    f"continuation stalled at node {target} (t={t:.2f})", "use a uniform witness for this node or try mode='B'"
                )
    theta, p, q, res = equations(z, vn, True)
    err = float(np.max(np.abs(res))) if len(res) else 0.0
    if err > 1e-9:
        raise SearchFailed(f"residual {err:.2e} at node {target}", "try mode='B'")
    factors, point = _rational_pair(A, theta, p, mode, labels, S, target)
    a = A @ p
    val = float(p @ vn - a @ np.log(a) / 3 - p @ np.log(p / q)) / log(2)
    return val, Node(labels, factors, list(S), point)


def uniform_node(S: list[Triple]) -> Node:
    """Always-valid fallback witness: P = Q = product of empirical-marginal-free uniform factors."""
    labels = sorted({(i, x) for s in S for i, x in enumerate(s)})
    n = len(S)
    # Q with all factors 1 is uniform on S; P = Q.
    return Node(labels, [Fraction(1)] * len(labels), list(S), [Fraction(1, n)] * n)


def search(
    family: LaserFamily,
    rho: object,
    level: int,
    mode: str = "full",
    *,
    time_budget: float | None = None,
    progress: Progress | None = None,
    fallback_uniform: bool = True,
) -> Certificate:
    """Search witnesses for powers 1, 2, 4, ..., ``level``. Result is UNVERIFIED.

    ``time_budget`` (seconds) raises :class:`SearchTimeout` when exceeded;
    ``progress`` is called with a dict after each level.
    """
    rho_f = to_fraction(rho) if not isinstance(rho, Fraction) else rho
    tau = float(rho_f) / 3
    t0 = time.monotonic()
    levels = [2**j for j in range(level.bit_length()) if 2**j <= level]
    if levels[-1] != level:
        raise SearchFailed(f"level {level} is not a power of two", "use 1, 2, 4, 8, 16, ...")
    nodes: dict[str, Node] = {}
    prev: dict[Triple, float] = {}
    fallbacks = []
    for m in levels:
        S = family.support(m)
        curr: dict[Triple, float] = {}
        for t in S:
            if t != tuple(sorted(t)):
                continue
            if time_budget is not None and time.monotonic() - t0 > time_budget:
                raise SearchTimeout(f"time budget {time_budget}s exceeded at power {m}", "raise time_budget or lower the level")
            v = family.leaf_float(m, t, tau)
            if v is None:
                sub = family.splits(m, t)
                vals = [prev[s] + prev[(t[0] - s[0], t[1] - s[1], t[2] - s[2])] for s in sub]
                try:
                    v, nd = solve_node(sub, vals, t, mode)
                except SearchFailed:
                    if not fallback_uniform:
                        raise
                    nd = uniform_node(sub)
                    v = _uniform_value(sub, vals)
                    fallbacks.append(node_key(m, t))
                nodes[node_key(m, t)] = nd
            for u in set(permutations(t)):
                curr[u] = v  # type: ignore[index]
        try:
            total, nodes[node_key(m, None)] = solve_node(S, [curr[s] for s in S], None, mode)
        except SearchFailed:
            if not fallback_uniform:
                raise
            nodes[node_key(m, None)] = uniform_node(S)
            total = _uniform_value(S, [curr[s] for s in S])
            fallbacks.append(node_key(m, None))
        if progress:
            progress(
                {
                    "power": m,
                    "log2_value_float": total,
                    "rate_float": total / (m * float(rho_f)),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
            )
        prev = curr
    meta = {"produced_by": "lasertensor.search", "status": "unverified", "uniform_fallback_nodes": fallbacks}
    return certificate_for(family, rho_f, levels, nodes, mode, meta)


def certificate_for(family: LaserFamily, rho: Fraction, levels: list[int], nodes: dict, mode: str, meta: dict) -> Certificate:
    """Wrap witnesses in a Certificate, embedding the tensor and rank data of custom families."""
    if family.tensor is None:
        return Certificate(family, rho, levels, nodes, mode, meta)
    assumed = family.rank_upper if family.rank_status == "assumed" else None
    return Certificate(
        family,
        rho,
        levels,
        nodes,
        mode,
        meta,
        family.tensor.to_json(),
        list(family.tensor_levels or []),
        family.rank_decomposition,
        assumed,
    )


def _uniform_value(S: list[Triple], vals: list[float]) -> float:
    import math

    n = len(S)
    h = 0.0
    for i in range(3):
        counts: dict[int, int] = {}
        for s in S:
            counts[s[i]] = counts.get(s[i], 0) + 1
        h -= sum(c / n * math.log2(c / n) for c in counts.values())
    return h / 3 + sum(vals) / n
