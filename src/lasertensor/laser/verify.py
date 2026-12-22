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

Nothing structural is taken from the file. The family is rebuilt by name for
built-ins (``W``, ``CW(q)``, ``cw(q)``, ``C[x]/x^k``) or from the embedded
tensor and levels for custom families, and the file's family data must equal
the rebuilt one. The asymptotic-rank bound used for omega claims is the
built-in one, or the length of an embedded rank decomposition that is checked
exactly; a user-supplied ``assumed_rank_upper`` only gives a conditional claim.
``rho`` must lie in ``[2, 3]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import permutations
from math import prod
from typing import Any

from flint import arb

from .._numbers import LN2, ball, enclosure, log2, precise
from ..errors import CertificateError, LaserTensorError
from .certificate import Certificate, Node, node_key
from .family import LaserFamily, clean_name, match_builtin

Triple = tuple[int, int, int]


def _require(ok: bool, msg: str, hint: str = "") -> None:
    if not ok:
        raise CertificateError(msg, hint or "the certificate does not prove the claimed bound; re-run the search")


def trusted_family(cert: Certificate) -> LaserFamily:
    """Rebuild the certificate's family independently of the file's family data.

    Returns the rebuilt family, whose name, ``rank_upper`` and ``rank_status`` are
    derived, never read from the file. Built-ins are rebuilt from their name; an
    embedded tensor is matched against the built-in builders (so an embedded CW_5 is
    called ``CW(5)``) and otherwise named ``"<name> (custom)"``. Raises
    :class:`CertificateError` if the file's family data differs from the rebuilt one.
    """
    f = cert.family
    try:
        clean_name(f.name, strict=True)
    except LaserTensorError as e:
        raise CertificateError(
            f"family name {ascii(f.name)} is not plain printable ASCII", "names may not contain lookalike or invisible characters"
        ) from e
    if cert.tensor is None:
        _require(
            cert.tensor_levels is None,
            "certificate has 'tensor_levels' but no 'tensor'",
            "give both (custom family) or neither (built-in family)",
        )
        try:
            built = LaserFamily.by_name(f.name)
        except LaserTensorError as e:
            raise CertificateError(
                f"family {f.name!r} is not built in and the certificate embeds no tensor",
                "custom-family certificates must carry 'tensor' and 'tensor_levels' (laser_bound and search write them)",
            ) from e
        _require(
            built.name == f.name,
            f"family name {f.name!r} is not the canonical {built.name!r}",
            "built-in families are named W, CW(q), cw(q), C[x]/x^k",
        )
        _require(
            cert.rank_decomposition is None and cert.assumed_rank_upper is None,
            f"{f.name} is built in; the certificate must not carry its own rank data",
            "remove 'rank_decomposition' / 'assumed_rank_upper'",
        )
        _require(
            built.same_structure(f),
            f"family data in the file does not match built-in {built.name}",
            "D, edges, base_support, unit_blocks are fixed by the name; the file was altered",
        )
        _require(
            f.rank_upper == built.rank_upper,
            f"rank_upper {f.rank_upper} in the file differs from the proved bound {built.rank_upper} for {built.name}",
            "rank_upper is not read from certificates; the file was altered",
        )
        return built
    from ..decomposition import LevelDecomposition
    from ..tensor import Tensor

    try:
        T = Tensor.from_json(cert.tensor)
        lv = cert.tensor_levels
        _require(
            isinstance(lv, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in lv),
            "'tensor_levels' must be a list of integers",
            "one level per basis vector, e.g. [0, 1, 1, 2]",
        )
        dec = LevelDecomposition.symmetric(T, lv)  # type: ignore[arg-type]
        custom = LaserFamily.from_decomposition(
            dec, name=f.name, rank_upper=cert.assumed_rank_upper, rank_decomposition=cert.rank_decomposition
        )
    except CertificateError:
        raise
    except LaserTensorError as e:
        raise CertificateError(f"embedded tensor does not give a valid family: {e.message}", e.hint) from e
    known = match_builtin(T)
    if known is not None and known.same_structure(custom):
        _require(
            cert.rank_decomposition is None and cert.assumed_rank_upper is None,
            f"the embedded tensor is the built-in {known.name}; the certificate must not carry rank data",
            "remove 'rank_decomposition' / 'assumed_rank_upper'",
        )
        built = replace(known, tensor=T, tensor_levels=custom.tensor_levels)
    else:
        built = custom
    _require(
        built.name == f.name,
        f"family name {f.name!r} does not match {built.name!r}",
        "the verifier names families itself: built-in tensors by their canonical name, others as '<name> (custom)'",
    )
    _require(
        built.same_structure(f),
        "family data in the file does not match the embedded tensor",
        "D, edges, base_support, unit_blocks are derived from 'tensor' and 'tensor_levels'",
    )
    _require(
        f.rank_upper == built.rank_upper,
        f"rank_upper {f.rank_upper} in the file is not backed by the certificate",
        "give 'rank_decomposition' (checked exactly) or 'assumed_rank_upper' (conditional)",
    )
    return built


def family_tensor(fam: LaserFamily) -> Any:
    """The tensor a (rebuilt) family describes: the embedded one, or the built-in builder's."""
    return fam.tensor if fam.tensor is not None else fam.builtin_tensor()


def check_witness(node: Node, S: list[Triple], mode: str, where: str) -> tuple[list[Fraction], list[Fraction], dict]:
    """Exact checks on one node; returns (P, Q, marginals). Raises CertificateError."""
    _require(
        list(map(tuple, node.support)) == S,
        f"{where}: support mismatch",
        "node support must equal the family's sub-blocks in sorted order",
    )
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
        _require(
            M[i, x] == sum((Q[j] for j in J), Fraction(0)),
            f"{where}: marginals of P and Q differ",
            "P must have exactly the marginals of the product-form Q",
        )
    return P, Q, M


@precise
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
    """Certified bounds at one power ``m`` of the tensor."""

    m: int
    log2_value: arb  # ball for the lower bound on log2 V_tau(T^{(x)m})
    penalty: arb
    rate: arb  # log2_value / (m * rho)
    margin: arb | None  # 2^{log2_value} - rank_upper^m
    rank_status: str | None = None  # "proved" or "assumed"

    @property
    def proves_omega(self) -> bool:
        """True if this power proves omega < rho unconditionally."""
        return self.rank_status == "proved" and self.margin is not None and bool(self.margin > 0)

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dict with outward-rounded decimal enclosures."""
        out: dict[str, Any] = {
            "m": self.m,
            "log2_value": enclosure(self.log2_value),
            "rate_lower": enclosure(self.rate),
            "penalty_bits": enclosure(self.penalty, 18),
        }
        if self.margin is not None:
            out["value_minus_rank"] = enclosure(self.margin, 12)
            if self.rank_status == "proved":
                out["proves_omega_below_rho"] = bool(self.margin > 0)
            else:
                out["omega_below_rho_if_rank_assumption_holds"] = bool(self.margin > 0)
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
    family: LaserFamily | None = None
    """The family as rebuilt by the verifier (None if rebuilding failed)."""
    tensor_fingerprint: dict[str, Any] | None = None
    """Shape, nnz and short sha256 of the tensor the claim is about (see ``Tensor.fingerprint``)."""
    assumptions: list[str] = field(default_factory=list)

    @property
    def best(self) -> LevelResult:
        """The power with the largest certified rate (every power's bound is valid)."""
        return max(self.levels.values(), key=lambda r: (r.rate.lower(), r.m))

    @property
    def omega_upper_bound(self) -> Fraction | None:
        """``rho`` if some power proves omega < rho with a proved rank bound, else None."""
        if self.ok and any(r.proves_omega for r in self.levels.values()):
            return self.certificate.rho
        return None

    @property
    def conditional_omega_upper_bound(self) -> Fraction | None:
        """``rho`` if omega < rho follows from an *assumed* rank bound (see ``assumptions``)."""
        if self.ok and any(r.rank_status == "assumed" and r.margin is not None and r.margin > 0 for r in self.levels.values()):
            return self.certificate.rho
        return None

    def to_json(self) -> dict[str, Any]:
        """JSON-ready summary: ``verified``, per-power bounds, ``best``, omega bound, errors."""
        c = self.certificate
        name = self.family.name if self.family is not None else ascii(c.family.name)
        out: dict[str, Any] = {
            "verified": self.ok,
            "family": name,
            "tensor": self.tensor_fingerprint,
            "rho": str(c.rho),
            "mode": c.mode,
            "levels": [r.to_json() for r in self.levels.values()],
            "assumptions": list(self.assumptions),
        }
        if self.family is not None:
            out["rank_upper"] = self.family.rank_upper
            out["rank_status"] = self.family.rank_status
        if self.ok:
            b = self.best
            out["best"] = b.to_json()
            ob = self.omega_upper_bound
            out["omega_upper_bound"] = str(ob) if ob is not None else None
            cb = self.conditional_omega_upper_bound
            if cb is not None:
                out["conditional_omega_upper_bound"] = str(cb)
        if self.error:
            out["error"] = self.error
        if self.optimality:
            out["optimality"] = self.optimality
        return out


@precise
def verify(cert: Certificate, *, local_optimality: bool = False) -> Verification:
    """Re-check a certificate from scratch. Never raises on a bad certificate: see ``.ok`` / ``.error``."""
    res = Verification(False, cert)
    try:
        _run(cert, res, local_optimality)
        res.ok = True
    except CertificateError as e:
        res.error = e.to_dict()
    except LaserTensorError as e:
        res.error = CertificateError(e.message, e.hint).to_dict()
    except Exception as e:  # noqa: BLE001 - verify promises never to raise: anything else is a failure too
        res.error = CertificateError(
            f"malformed certificate: {type(e).__name__}: {e}", "see schema/certificate.schema.json"
        ).to_dict()
    if not res.ok:
        res.levels = {}
    return res


def _run(cert: Certificate, res: Verification, local_optimality: bool) -> None:
    _require(cert.mode in ("full", "B"), f"unknown mode {cert.mode!r}", "mode is 'full' or 'B'")
    _require(
        2 <= cert.rho <= 3,
        f"rho = {cert.rho} is outside [2, 3]",
        "rho is an upper bound on omega, and 2 <= omega <= 3; use e.g. rho = 9/4",
    )
    fam = trusted_family(cert)
    res.family = fam
    res.tensor_fingerprint = family_tensor(fam).fingerprint()
    if fam.rank_status == "assumed":
        res.assumptions.append(f"asymptotic rank of {fam.name} <= {fam.rank_upper} (user-supplied, not proved)")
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
        res.levels[m] = LevelResult(m, total, pen, total / (m * rho), margin, fam.rank_status if margin is not None else None)
        prev = curr
    extra = set(cert.nodes) - used
    _require(not extra, f"unexpected nodes {sorted(extra)[:3]}", "remove nodes the family does not use")


def _optimality(S: list[Triple], values: list[arb], diag: dict[str, Any]) -> str:
    """Paper 1's local-optimality test for the recursive objective (nats). Diagnostic only."""
    P, Q, M = diag["P"], diag["Q"], diag["M"]
    logM = {k: ball(x).log() for k, x in M.items()}
    g = [v * LN2 - ball(p / q).log() - sum(logM[k] for k in enumerate(s)) / 3 for v, p, q, s in zip(values, P, Q, S)]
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
