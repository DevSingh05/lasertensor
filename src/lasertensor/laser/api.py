"""``laser_bound``: one call from a tensor to a verified rate bound."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .._numbers import check_omega, floor_dec, frac_str, precise
from ..errors import NotLaserReady
from ..tensor import Tensor
from .certificate import Certificate
from .family import LaserFamily
from .search import Progress, search
from .verify import Verification, verify

DEFAULT_OMEGA = "9/4"


def resolve_family(
    obj: Any, levels: list[int] | None = None, rank_upper: int | None = None, rank_decomposition: Any = None
) -> LaserFamily:
    """Turn a name, Tensor or LaserFamily into a LaserFamily, finding levels if needed.

    For a custom tensor, ``rank_decomposition`` (list of ``(u, v, w)``) proves a rank bound
    exactly; a bare ``rank_upper`` is recorded as an unproved assumption.
    """
    if isinstance(obj, LaserFamily):
        if rank_upper is not None or rank_decomposition is not None:
            raise NotLaserReady(
                "rank data cannot be attached to an existing LaserFamily",
                "pass the Tensor instead, or use LaserFamily.from_decomposition(...)",
            )
        return obj
    has_rank = rank_upper is not None or rank_decomposition is not None
    if isinstance(obj, str):
        try:
            fam = LaserFamily.by_name(obj)
        except NotLaserReady as e:
            if not e.message.startswith("no built-in laser family"):
                raise  # a built-in name with a bad parameter, e.g. tr0
            fam = None
        if fam is not None:
            if has_rank:
                raise NotLaserReady(
                    f"{fam.name} is built in with proved rank bound {fam.rank_upper}",
                    "drop rank_upper / rank_decomposition; built-in families use their proved bound",
                )
            return fam
        else:
            from ..families import parse_name

            obj = parse_name(obj)
    if not isinstance(obj, Tensor):
        raise NotLaserReady(f"cannot use {type(obj).__name__} here", "pass a Tensor, a name like 'CW5', or a LaserFamily")
    from ..decomposition import LevelDecomposition, find_level_decompositions

    if levels is not None:
        return LaserFamily.from_decomposition(
            LevelDecomposition.symmetric(obj, levels), name=obj.name, rank_upper=rank_upper, rank_decomposition=rank_decomposition
        )
    known = _match_known(obj)
    if known is None:
        from .family import require_symmetric

        require_symmetric(obj)
    if known is not None:
        if has_rank:
            raise NotLaserReady(
                f"{known.name} is built in with proved rank bound {known.rank_upper}",
                "drop rank_upper / rank_decomposition; built-in families use their proved bound",
            )
        return known
    errors = []
    for dec in find_level_decompositions(obj):
        try:
            fam = LaserFamily.from_decomposition(dec, name=obj.name, rank_upper=rank_upper, rank_decomposition=rank_decomposition)
            return fam
        except NotLaserReady as e:
            errors.append(str(e))
    raise NotLaserReady(
        "no level decomposition of this tensor satisfies the recursion's hypotheses"
        + (f" (tried {len(errors)}: {errors[0]})" if errors else " (no constant-sum levels found)"),
        "give levels=[...] explicitly, or use rate_bounds() for support/quantum bounds",
    )


def check_level(level: object) -> int:
    """``level`` must be a power of two >= 1 (the recursion doubles: 1, 2, 4, 8, ...)."""
    if isinstance(level, bool) or not isinstance(level, int) or level < 1 or level & (level - 1):
        raise NotLaserReady(f"level must be a power of two >= 1, got {level!r}", "use 1, 2, 4, 8 or 16")
    return level


def _match_known(T: Tensor) -> LaserFamily | None:
    from .family import match_builtin

    return match_builtin(T)


@dataclass
class LaserResult:
    """Outcome of :func:`laser_bound`.

    ``value`` is the rigorous lower bound on the rate as a float (rounded down);
    ``exact`` is the same bound as a Fraction. Both are meaningful only when
    ``verified`` is True. ``claim`` states exactly what is proved.
    """

    family: LaserFamily
    rho: Fraction
    level: int
    certificate: Certificate
    source: str
    verification: Verification | None = None
    assumptions: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        """True only if the exact checker accepted the certificate."""
        return bool(self.verification and self.verification.ok)

    def verify(self) -> bool:
        """Re-run the exact checker from scratch."""
        self.verification = verify(self.certificate)
        return self.verified

    def _best(self):  # noqa: ANN202
        if not self.verified:
            raise NotLaserReady("result is not verified", "call .verify() and inspect .verification.error")
        return self.verification.best  # type: ignore[union-attr]

    @property
    def tensor_fingerprint(self) -> dict[str, Any] | None:
        """Shape, nnz and short sha256 of the tensor the claim is about (None until verified)."""
        return self.verification.tensor_fingerprint if self.verification else None

    @property
    def exact(self) -> Fraction:
        """Rate lower bound as a Fraction (rounded down at 15 decimals)."""
        return Fraction(floor_dec(self._best().rate, 15))

    @property
    def value(self) -> float:
        """Rate lower bound as a float (see :attr:`exact`)."""
        return float(self.exact)

    @property
    def log2_value(self) -> Fraction:
        """Lower bound on log2 V_{rho/3}(T^{(x)level})."""
        return Fraction(floor_dec(self._best().log2_value, 15))

    @property
    def omega_bound(self) -> Fraction | None:
        """``rho`` if the certificate proves omega < rho (with a proved rank bound), else None."""
        self._best()
        return self.verification.omega_upper_bound  # type: ignore[union-attr]

    @property
    def conditional_omega_bound(self) -> Fraction | None:
        """``rho`` if omega < rho follows from the user-supplied (unproved) rank bound."""
        self._best()
        return self.verification.conditional_omega_upper_bound  # type: ignore[union-attr]

    @property
    def claim(self) -> str:
        """One sentence stating exactly what is proved, and under which assumptions."""
        if not self.verified:
            return "UNVERIFIED: no claim"
        s = f"r({self.family.name}) >= {floor_dec(self._best().rate)} assuming omega <= {frac_str(self.rho)}"
        if self.omega_bound is not None:
            s += f"; and omega < {frac_str(self.rho)} (asymptotic rank <= {self.family.rank_upper}, proved)"
        elif self.conditional_omega_bound is not None:
            s += (
                f"; and omega < {frac_str(self.rho)} IF the asymptotic rank is <= {self.family.rank_upper}"
                " (user-supplied, not proved)"
            )
        return s

    def table(self) -> list[dict[str, Any]]:
        """Per-power bounds (one dict per power 1, 2, 4, ...)."""
        if not self.verification:
            return []
        return [r.to_json() for r in self.verification.levels.values()]

    def to_json(self) -> dict[str, Any]:
        """JSON-ready summary; numbers only when ``verified``."""
        out: dict[str, Any] = {
            "verified": self.verified,
            "status": "verified" if self.verified else "unverified",
            "family": self.family.name,
            "rho": frac_str(self.rho),
            "level": self.level,
            "mode": self.certificate.mode,
            "source": self.source,
            "assumptions": self.assumptions,
            "tensor": self.tensor_fingerprint,
        }
        if self.verified:
            out.update(
                claim=self.claim,
                rate_lower={"rational": frac_str(self.exact), "float": self.value},
                log2_value_lower={"rational": frac_str(self.log2_value), "float": float(self.log2_value)},
                omega_upper_bound=frac_str(self.omega_bound) if self.omega_bound else None,
                levels=self.table(),
            )
            if self.conditional_omega_bound is not None:
                out["conditional_omega_upper_bound"] = frac_str(self.conditional_omega_bound)
        elif self.verification and self.verification.error:
            out["error"] = self.verification.error
        return out

    def save(self, path: str | Path) -> Path:
        """Write the certificate (JSON, or gzip for .gz) so anyone can re-check it with ``verify``."""
        return self.certificate.save(path)

    def __repr__(self) -> str:
        if self.verified:
            return f"LaserResult({self.claim}; source={self.source})"
        return f"LaserResult(UNVERIFIED {self.family.name}, rho={frac_str(self.rho)}, level={self.level})"


@precise
def laser_bound(
    tensor: Any,
    *,
    omega: object = None,
    rho: object = None,
    level: int = 8,
    mode: str = "full",
    levels: list[int] | None = None,
    rank_upper: int | None = None,
    rank_decomposition: Any = None,
    source: str = "auto",
    time_budget: float | None = None,
    progress: Progress | None = None,
) -> LaserResult:
    """Lower-bound the matrix-multiplication rate of ``tensor`` by Le Gall's recursion on ``T^{(x)level}``.

    Args:
        tensor: a :class:`Tensor`, a name (``"W"``, ``"CW5"``, ``"tr4"``) or a :class:`LaserFamily`.
        omega / rho: the exponent value assumed (``rho`` >= omega). Exact: ``"9/4"``, ``"2.371339"``.
            Default ``omega="9/4"``. For an omega bound pass ``rho`` slightly above the threshold.
        level: power of T analysed (1, 2, 4, 8, 16, ...). For W, level 16 is Le Gall on CW_2^(x)8.
        mode: ``"full"`` (Le Gall's penalised recursion) or ``"B"`` (no penalty, P = Q).
        levels: level of each basis vector (same on every leg), if not auto-detected.
        rank_upper: for a custom tensor, an asymptotic-rank bound you vouch for. It is recorded in
            ``assumptions`` and any omega bound from it is reported as conditional.
        rank_decomposition: for a custom tensor, terms ``(u, v, w)`` summing exactly to it; proves
            ``rank_upper = len(terms)``, so omega bounds are unconditional.
        source: ``"auto"`` (shipped paper certificate if one matches, else search), ``"bundled"``, ``"search"``.
        time_budget: seconds for the search; raises SearchTimeout if exceeded.

    The result is always verified by the exact checker before it is returned;
    check ``result.verified``.
    """
    if rho is not None and omega is not None:
        raise NotLaserReady("give omega or rho, not both", "rho is the omega value used inside the analysis")
    r = check_omega(
        rho if rho is not None else (omega if omega is not None else DEFAULT_OMEGA), "rho" if rho is not None else "omega"
    )
    check_level(level)
    if mode not in ("full", "B"):
        raise NotLaserReady(f"unknown mode {mode!r}", "mode is 'full' or 'B'")
    if source not in ("auto", "bundled", "search"):
        raise NotLaserReady(f"unknown source {source!r}", "source is 'auto', 'bundled' or 'search'")
    fam = resolve_family(tensor, levels, rank_upper, rank_decomposition)
    assumptions = [f"omega <= {frac_str(r)} (for the rate bound)"]
    if omega is None and rho is None:
        assumptions.append("default omega = 9/4 (OpenAI 2026, taken as given)")
    if fam.rank_status == "assumed":
        assumptions.append(
            f"asymptotic rank of {fam.name} <= {fam.rank_upper} (user-supplied, not proved; omega bounds from it are conditional)"
        )
    cert = None
    used = "search"
    if source in ("auto", "bundled"):
        from ..bundled import find

        found = find(fam.name, r, level, mode)
        if found is not None and found.family == fam:
            cert, used = found.truncate(level), "bundled:" + str(found.meta.get("source", ""))
        elif source == "bundled":
            raise NotLaserReady(
                f"no bundled certificate for {fam.name} at rho={frac_str(r)}, level {level}",
                "use source='search' (fast: under a second for level 8)",
            )
    if cert is None:
        cert = search(fam, r, level, mode, time_budget=time_budget, progress=progress)
    res = LaserResult(fam, r, level, cert, used, None, assumptions)
    res.verify()
    return res
