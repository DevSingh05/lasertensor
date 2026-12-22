"""Errors that say what to try next.

Every error has a stable ``code`` (for scripts and agents), a ``message`` and
a ``hint``. ``err.to_dict()`` is the JSON error object printed by the CLI.
"""

from __future__ import annotations


class LaserTensorError(Exception):
    """Base class: every lasertensor error has ``message``, ``hint`` and a stable ``code``."""

    code = "error"

    def __init__(self, message: str, hint: str = "", code: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint
        if code is not None:
            self.code = code

    def __str__(self) -> str:
        return f"{self.message} (hint: {self.hint})" if self.hint else self.message

    def to_dict(self) -> dict[str, str]:
        """``{"code", "message", "hint"}``."""
        return {"code": self.code, "message": self.message, "hint": self.hint}


class InvalidTensor(LaserTensorError):
    """Bad tensor input (shape, coefficients, JSON)."""

    code = "invalid_tensor"


class NotLaserReady(LaserTensorError):
    """The tensor or decomposition does not satisfy the recursion's hypotheses."""

    code = "not_laser_ready"


class CertificateError(LaserTensorError):
    """A certificate failed a check. The claimed bound is NOT established."""

    code = "certificate_invalid"


class SearchFailed(LaserTensorError):
    """The numerical witness search did not converge."""

    code = "search_failed"


class SearchTimeout(LaserTensorError):
    """The search exceeded its ``time_budget``."""

    code = "search_timeout"


class InvalidOmega(LaserTensorError):
    """An omega or rho value outside [2, 3] (the exponent always lies there)."""

    code = "invalid_omega"


class InconsistentBounds(LaserTensorError):
    """Bounds computed at omega = x contradict each other: so omega != x (or there is a bug)."""

    code = "inconsistent_bounds"
