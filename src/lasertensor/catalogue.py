"""Known tensors with their best certified rate bounds (data).

``catalogue()`` returns paper 2's 175 rows (tag ``spectrum-v1``,
``compute/catalogue.csv``) as dicts. Fields: ``id, family, tensor, format,
border_rank, tight, status ('exact' or 'bounds'), input ('S': uses omega = 9/4,
'R': uses the rectangular law, 'none'), lower, upper, gap, lower_method,
upper_method, asymptotic_rank, asymptotic_subrank``, plus ``source``.
Bounds are outward-rounded decimals in bits per copy; blank fields make no claim.
"""

from __future__ import annotations

from typing import Any

from .bundled import catalogue_rows

SOURCE = "Singh, small-tensor spectrum, tag spectrum-v1, papers/02-small-tensor-spectrum/compute/catalogue.csv"


def catalogue(row_id: str | None = None, *, family: str | None = None) -> list[dict[str, Any]]:
    """All rows, the row with ``id == row_id``, or rows whose ``family`` matches."""
    rows = [dict(r, source=SOURCE) for r in catalogue_rows()]
    if row_id is not None:
        rows = [r for r in rows if r["id"] == row_id]
    if family is not None:
        rows = [r for r in rows if r["family"] == family]
    return rows


def lookup(row_id: str) -> dict[str, Any]:
    """The catalogue row with this id (e.g. 'W', 'CW5', 'little3', 'tr4', 'A2', 'N08'). KeyError if absent."""
    rows = catalogue(row_id)
    if not rows:
        ids = [r["id"] for r in catalogue_rows()]
        raise KeyError(f"no catalogue row {row_id!r}; ids look like {ids[:8]}")
    return rows[0]
