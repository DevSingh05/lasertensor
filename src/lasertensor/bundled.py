"""Certificates and tables shipped with the package (from the two source papers).

* ``certificates()``: 28 Le Gall recursion certificates. Paper 1 (tag
  ``w-rate-v1``): CW(2) and W at rho = 9/4 and 2.371339, CW(6) at 2.3754770,
  CW(5) at 2.3729269 and 2.3728642, each in modes ``B`` and ``full``. Paper 2
  (tag ``spectrum-v1``): CW(q) for q = 1..8, 16 and C[x]/x^k for k = 4..8 at 9/4.
* ``support_witnesses()``: paper 2's rational support/quantum witnesses.
* ``catalogue_rows()``: paper 2's 175-row catalogue.
"""

from __future__ import annotations

import csv
import json
from fractions import Fraction
from functools import lru_cache
from importlib import resources
from typing import Any

from .laser.certificate import Certificate, _read_json


def _path(name: str):  # noqa: ANN202
    return resources.files("lasertensor") / "data" / name


@lru_cache(maxsize=1)
def certificates() -> tuple[Certificate, ...]:
    with resources.as_file(_path("certificates.json.gz")) as p:
        return tuple(Certificate.from_json(d) for d in _read_json(p))


def find(family: str, rho: Fraction, level: int, mode: str = "full") -> Certificate | None:
    """Bundled certificate for ``family`` at exactly ``rho`` reaching ``level``; prefers paper 1."""
    for c in certificates():
        if c.family.name == family and c.rho == rho and c.mode == mode and c.limit >= level:
            return c
    return None


@lru_cache(maxsize=1)
def support_witnesses() -> dict[str, Any]:
    return json.loads(_path("support_cert.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def catalogue_rows() -> tuple[dict[str, str], ...]:
    with _path("catalogue.csv").open(encoding="utf-8") as f:
        return tuple(csv.DictReader(f))
