"""Exact numbers and rigorous enclosures.

Rationals are :class:`fractions.Fraction`. Real quantities such as logarithms
and entropies are Arb balls from python-flint: a ball is an interval that is
guaranteed to contain the true value. A lower bound is reported as the lower
endpoint of a ball, rounded down to a decimal, so every printed lower bound
is rigorous.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Union

from flint import arb, ctx

ctx.prec = 256

RationalLike = Union[int, str, Fraction]

LN2 = arb(2).log()


def to_fraction(x: object) -> Fraction:
    """Parse ``9/4``, ``"2.371339"``, ``3``, or a Fraction exactly.

    Floats are rejected on purpose: ``0.1`` is not ``1/10``. Pass a string.
    """
    if isinstance(x, bool):
        raise TypeError("booleans are not numbers here")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, str):
        try:
            return Fraction(x.strip())
        except (ValueError, ZeroDivisionError) as e:
            raise ValueError(f"cannot parse {x!r} as an exact rational; try '9/4' or '2.371339'") from e
    if isinstance(x, float):
        raise TypeError(
            f"float {x!r} is not exact; pass a string such as '{x!r}' or a Fraction so the value is not rounded"
        )
    raise TypeError(f"cannot use {type(x).__name__} as an exact rational")


def ball(q: RationalLike) -> arb:
    """Arb ball containing the rational ``q`` (exact when q is dyadic)."""
    f = to_fraction(q)
    return arb(f.numerator) / f.denominator


def log2(x: object) -> arb:
    """log base 2 of a positive rational or ball, as a ball (exact for powers of two)."""
    if not isinstance(x, arb):
        f = to_fraction(x)  # type: ignore[arg-type]
        n, d = f.numerator, f.denominator
        if n > 0 and n & (n - 1) == 0 and d & (d - 1) == 0:
            return arb(n.bit_length() - d.bit_length())
        return ball(f).log() / LN2
    return x.log() / LN2


def entropy(p: list[Fraction]) -> arb:
    """Shannon entropy in bits of an exact probability vector."""
    out = arb(0)
    for x in p:
        if x:
            b = ball(x)
            out -= b * log2(b)
    return out


def binary_entropy(p: RationalLike) -> arb:
    f = to_fraction(p)
    return entropy([f, 1 - f])


def _fixed(n: int, d: int) -> str:
    sign = "-" if n < 0 else ""
    n = abs(n)
    return f"{sign}{n // 10**d}.{n % 10**d:0{d}d}"


def floor_dec(x: arb, digits: int = 15) -> str:
    """Decimal string <= every point of the ball ``x``."""
    n = int((x * 10**digits).lower().floor().unique_fmpz())
    return _fixed(n, digits)


def ceil_dec(x: arb, digits: int = 15) -> str:
    """Decimal string >= every point of the ball ``x``."""
    n = -int((-(x * 10**digits)).lower().floor().unique_fmpz())
    return _fixed(n, digits)


def frac_str(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def enclosure(x: arb, digits: int = 15) -> dict[str, object]:
    """JSON-ready rigorous enclosure of a real number.

    ``lower``/``upper`` are outward-rounded decimals, ``lower_rational`` is the
    same lower bound as an exact fraction, ``float`` is the midpoint (not rigorous).
    """
    lo = floor_dec(x, digits)
    return {
        "lower": lo,
        "upper": ceil_dec(x, digits),
        "lower_rational": frac_str(Fraction(lo)),
        "float": float(x.mid()),
    }
