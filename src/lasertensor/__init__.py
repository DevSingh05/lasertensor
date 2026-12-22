"""lasertensor: the laser method and matrix-multiplication rates of tensors, with exact certificates.

Conventions
-----------
* Tensors have three legs (parties) and rational coefficients; see :class:`Tensor`.
* ``omega`` is the matrix-multiplication exponent; omega and rho inputs must lie in [2, 3].
  ``rho`` is the value of omega used inside an analysis (a bound on ``V_{rho/3}``). A bound
  computed at x keeps holding when omega moves in one direction only: laser bounds and
  lower bounds ``log2 Q~/omega`` whenever ``omega <= x``, upper bounds ``log2 R~/omega``
  whenever ``omega >= x``; quantum-functional bounds hold for every omega. Each
  :class:`Bound` records its ``validity``; ``RateBounds.interval`` is for omega = x exactly
  and ``RateBounds.under("omega<=x")`` gives the one-sided version. ``RateBounds.inconsistent``
  means the bounds contradict, so omega = x is impossible.
* Names in results come from the package (``identify``, ``"<name> (custom)"``), never from a
  tensor's own ``name``; every result carries a ``fingerprint`` of the tensor.
* Arb precision is set locally (256 bits) and python-flint's global ``ctx.prec`` is restored.
  Pass exact values: ``"9/4"``, ``"2.371339"``.
* ``r(T)``, the *rate*, is ``sup log2 N / n`` over ``<N,N,N> ≲ T^{(x)n}``: bits of
  square matrix side per copy of T. ``r(<n,n,n>) = log2 n``.
* The *value* ``V_tau(T)`` is Coppersmith-Winograd's; for symmetric T,
  ``log2 V_{omega/3}(T) = omega * r(T)``. All logs are base 2.
* Sandwich: ``log2 Q~(T)/omega <= r(T) <= log2 R~(T)/omega`` (asymptotic subrank / rank).

Main API
--------
Tensors:      Tensor, Tensor.from_support/from_array/from_json, .kron (@), .power (**),
              .direct_sum, .restrict, .zero_out, .subtensor, .permute, .cyclic,
              .cyclic_symmetrisation, .flattening_ranks, verify_decomposition
Families:     matmul, unit, W, CW, cw, truncated_polynomial, null_algebra, group_algebra, make, parse_name,
              strassen_decomposition, qutrit_strata
Structure:    LevelDecomposition, find_level_decompositions, is_tight, tight_labels
Laser:        laser_bound(T, omega=..., level=...) -> LaserResult (.verified, .value, .exact,
              .claim, .certificate, .verify(), .to_json()); omega_upper_bound(CW(5), level=4);
              search (unverified witnesses), verify (exact checker), LaserFamily, Certificate
CW90:         lasertensor.laser.cw90.omega_bound(q, level=1 | 2)
Rates:        rate_bounds(T, omega) -> RateBounds; sandwich, support_lower_bound,
              quantum_upper_bound, optimise_support_witness; formulas in lasertensor.rates
Data:         catalogue(), lookup(id), lasertensor.bundled.certificates()
Batch:        sweep([...], method="laser" | "rates", workers=4)

Example
-------
>>> import lasertensor as lt
>>> res = lt.laser_bound(lt.W(), omega="9/4", level=16)
>>> res.verified, res.exact
(True, Fraction(213552411994547, 500000000000000))

Search output is never trusted: ``laser_bound`` always runs the exact checker,
and ``verified`` is False if any check fails. Errors carry ``.hint``.
"""

from __future__ import annotations

from .catalogue import catalogue, lookup
from .decomposition import LevelDecomposition, find_level_decompositions, is_free, is_tight, tight_labels
from .errors import (
    CertificateError,
    InconsistentBounds,
    InvalidOmega,
    InvalidTensor,
    LaserTensorError,
    NotLaserReady,
    SearchFailed,
    SearchTimeout,
)
from .families import (
    CW,
    W,
    cw,
    group_algebra,
    identify,
    make,
    matmul,
    null_algebra,
    parse_name,
    qutrit_strata,
    strassen_decomposition,
    truncated_polynomial,
    unit,
)
from .laser import (
    Certificate,
    LaserFamily,
    LaserResult,
    Verification,
    laser_bound,
    load_certificates,
    omega_upper_bound,
    save_certificates,
    search,
    verify,
)
from .rates import (
    RateBounds,
    optimise_support_witness,
    quantum_upper_bound,
    rate_bounds,
    sandwich,
    support_bounds,
    support_lower_bound,
)
from .sweep import sweep
from .tensor import Tensor, verify_decomposition

__version__ = "0.1.0"

__all__ = [
    "CW",
    "Certificate",
    "CertificateError",
    "InvalidTensor",
    "LaserFamily",
    "LaserResult",
    "InconsistentBounds",
    "InvalidOmega",
    "LaserTensorError",
    "LevelDecomposition",
    "NotLaserReady",
    "RateBounds",
    "SearchFailed",
    "SearchTimeout",
    "Tensor",
    "Verification",
    "W",
    "catalogue",
    "cw",
    "find_level_decompositions",
    "is_free",
    "is_tight",
    "laser_bound",
    "load_certificates",
    "lookup",
    "make",
    "matmul",
    "group_algebra",
    "identify",
    "null_algebra",
    "omega_upper_bound",
    "optimise_support_witness",
    "parse_name",
    "quantum_upper_bound",
    "qutrit_strata",
    "rate_bounds",
    "sandwich",
    "save_certificates",
    "search",
    "strassen_decomposition",
    "support_bounds",
    "support_lower_bound",
    "sweep",
    "tight_labels",
    "truncated_polynomial",
    "unit",
    "verify",
    "verify_decomposition",
]
