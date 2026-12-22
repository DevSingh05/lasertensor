"""Run a bound over many tensors, optionally in parallel; returns a list of dict rows."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from typing import Any

from .errors import LaserTensorError
from .tensor import Tensor


def _label(t: Any) -> str:
    """Input label for error rows (never used as a claim)."""
    return ascii(t) if isinstance(t, str) else (ascii(getattr(t, "name", None)) if getattr(t, "name", None) else repr(t))


def _laser_row(t: Any, kw: dict[str, Any]) -> dict[str, Any]:
    from .laser.api import laser_bound

    try:
        r = laser_bound(t, **kw)
        return {
            "tensor": r.family.name,
            "fingerprint": r.tensor_fingerprint,
            "input": _label(t),
            "ok": r.verified,
            "verified": r.verified,
            "rate_lower": r.value if r.verified else None,
            "omega_upper_bound": float(r.omega_bound) if r.verified and r.omega_bound else None,
            "level": r.level,
            "source": r.source,
        }
    except Exception as e:  # noqa: BLE001 - one bad tensor must not stop the sweep
        return _error_row(t, e)


def _rate_row(t: Any, kw: dict[str, Any]) -> dict[str, Any]:
    from .rates import rate_bounds

    try:
        b = rate_bounds(t, **kw)
        lo, hi = b.interval
        return {
            "tensor": b.tensor,
            "fingerprint": b.fingerprint,
            "input": _label(t),
            "ok": not b.inconsistent,
            "inconsistent": b.inconsistent,
            "rate_lower": lo,
            "rate_upper": hi,
            "lower_method": b.lower.method if b.lower else None,
            "upper_method": b.upper.method if b.upper else None,
            "gap": hi - lo,
        }
    except Exception as e:  # noqa: BLE001
        return _error_row(t, e)


def _error_row(t: Any, e: Exception) -> dict[str, Any]:
    err = e.to_dict() if isinstance(e, LaserTensorError) else {"code": type(e).__name__, "message": str(e), "hint": ""}
    return {"tensor": None, "input": _label(t), "ok": False, "verified": False, "error": err}


def _call(args: tuple[str, Any, dict[str, Any]]) -> dict[str, Any]:
    kind, t, kw = args
    return {"laser": _laser_row, "rates": _rate_row}[kind](t, kw)


def sweep(
    tensors: Iterable[Tensor | str], *, method: str = "laser", workers: int = 1, sort_by: str | None = "rate_lower", **kwargs: Any
) -> list[dict[str, Any]]:
    """Evaluate ``method`` ("laser" -> laser_bound, "rates" -> rate_bounds) on each tensor.

    Rows keep input order unless ``sort_by`` names a numeric key (descending; failures last).
    ``workers > 1`` uses processes. Extra keyword arguments go to the method, e.g.
    ``omega="9/4", level=4``.

    Each row names the tensor as the package does (``"CW(5)"`` for a built-in, ``"<name> (custom)"``
    otherwise) and carries its ``fingerprint``; ``input`` is what you passed. A failure on one
    tensor becomes a row with ``ok: False`` and an ``error`` object. Invalid sweep-wide arguments
    (unknown method, an ``omega``/``rho`` that is not an exact rational in [2, 3]) raise at once:
    like everywhere in the package, floats are refused, so pass ``omega="9/4"``.
    """
    from ._numbers import check_omega

    if method not in ("laser", "rates"):
        raise ValueError("method is 'laser' or 'rates'")
    for key in ("omega", "rho"):
        if kwargs.get(key) is not None:
            check_omega(kwargs[key], key)
    jobs = [(method, t, kwargs) for t in tensors]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_call, jobs))
    else:
        rows = [_call(j) for j in jobs]
    if sort_by:
        rows.sort(key=lambda r: (r.get(sort_by) is None, -(r.get(sort_by) or 0.0)))
    return rows


def custom(tensors: Iterable[Any], fn: Callable[[Any], dict[str, Any]], *, workers: int = 1) -> list[dict[str, Any]]:
    """Apply your own picklable function to each item (in parallel if workers > 1)."""
    items = list(tensors)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(fn, items))
    return [fn(t) for t in items]
