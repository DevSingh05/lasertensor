"""Errors that say what to try next.

Every error has a stable ``code`` (for scripts and agents), a ``message`` and
a ``hint``. ``err.to_dict()`` is the JSON error object used by the CLI and the
MCP server.
"""

from __future__ import annotations


class LaserTensorError(Exception):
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
        return {"code": self.code, "message": self.message, "hint": self.hint}


class InvalidTensor(LaserTensorError):
    code = "invalid_tensor"


class NotLaserReady(LaserTensorError):
    """The tensor or decomposition does not satisfy the recursion's hypotheses."""

    code = "not_laser_ready"


class CertificateError(LaserTensorError):
    """A certificate failed a check. The claimed bound is NOT established."""

    code = "certificate_invalid"


class SearchFailed(LaserTensorError):
    code = "search_failed"


class SearchTimeout(LaserTensorError):
    code = "search_timeout"
