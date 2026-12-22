"""Exact sparse three-party tensors.

A :class:`Tensor` is a finite sum ``sum c_{ijk} e_i (x) e_j (x) e_k`` with
rational coefficients, stored sparsely. Legs are numbered 0, 1, 2 (the three
parties A, B, C). Every operation is exact.

JSON form (``schema/tensor.schema.json``)::

    {"format": "lasertensor.tensor/1", "name": "W", "shape": [2, 2, 2],
     "entries": [[1, 0, 0, "1"], [0, 1, 0, "1"], [0, 0, 1, "1"]]}

``"support": [[i, j, k], ...]`` may replace ``"entries"`` (all coefficients 1).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from itertools import product
from typing import Any

from ._numbers import frac_str, to_fraction
from .errors import InvalidTensor

Index = tuple[int, int, int]
TENSOR_FORMAT = "lasertensor.tensor/1"


def _coef(x: object) -> Fraction:
    if isinstance(x, float):
        if x.is_integer():
            return Fraction(int(x))
        raise InvalidTensor(
            f"coefficient {x!r} is a non-integer float",
            "give coefficients as ints, Fractions or strings like '1/2' so they are exact",
        )
    try:
        return to_fraction(x)
    except (TypeError, ValueError) as e:
        if hasattr(x, "item"):  # numpy scalar
            return _coef(x.item())  # type: ignore[attr-defined]
        raise InvalidTensor(str(e), "coefficients must be rational") from e


class Tensor:
    """Exact sparse tensor in ``k^a (x) k^b (x) k^c`` with rational coefficients."""

    __slots__ = ("_entries", "_shape", "name")

    def __init__(
        self,
        entries: Mapping[Sequence[int], object],
        shape: Sequence[int] | None = None,
        name: str | None = None,
    ):
        clean: dict[Index, Fraction] = {}
        for key, val in entries.items():
            if len(key) != 3:
                raise InvalidTensor(f"index {key!r} is not a triple", "indices are (i, j, k) with 0-based ints")
            idx = (int(key[0]), int(key[1]), int(key[2]))
            if min(idx) < 0:
                raise InvalidTensor(f"negative index {idx}", "indices are 0-based")
            c = _coef(val)
            if c:
                clean[idx] = clean.get(idx, Fraction(0)) + c
                if not clean[idx]:
                    del clean[idx]
        if shape is None:
            shape = tuple(max((x[i] for x in clean), default=-1) + 1 for i in range(3))
        shp = (int(shape[0]), int(shape[1]), int(shape[2]))
        for idx in clean:
            if any(idx[i] >= shp[i] for i in range(3)):
                raise InvalidTensor(f"index {idx} outside shape {shp}", "enlarge shape or fix the index")
        self._entries = dict(sorted(clean.items()))
        self._shape = shp
        self.name = name

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_support(
        cls, support: Iterable[Sequence[int]], shape: Sequence[int] | None = None, name: str | None = None
    ) -> Tensor:
        """Tensor with coefficient 1 on every listed index triple."""
        sup = [tuple(s) for s in support]
        if len(set(sup)) != len(sup):
            raise InvalidTensor("support has repeated triples", "list each (i, j, k) once")
        return cls({s: 1 for s in sup}, shape, name)

    @classmethod
    def from_array(cls, array: Any, name: str | None = None) -> Tensor:
        """From a nested list or numpy array of shape (a, b, c) with exact entries."""
        try:
            import numpy as np

            arr = np.asarray(array, dtype=object)
        except ImportError:  # pragma: no cover
            arr = None
        if arr is None or arr.ndim != 3:
            raise InvalidTensor("array must be 3-dimensional", "pass shape (a, b, c), e.g. a nested list")
        entries = {idx: arr[idx] for idx in product(*(range(n) for n in arr.shape)) if arr[idx] != 0}
        return cls(entries, arr.shape, name)

    @classmethod
    def from_json(cls, data: str | Mapping[str, Any]) -> Tensor:
        """Parse the JSON tensor format (a dict or a JSON string)."""
        obj = json.loads(data) if isinstance(data, str) else dict(data)
        fmt = obj.get("format", TENSOR_FORMAT)
        if fmt != TENSOR_FORMAT:
            raise InvalidTensor(f"unknown tensor format {fmt!r}", f"use {TENSOR_FORMAT!r}")
        shape = obj.get("shape")
        if "entries" in obj:
            ent: dict[Index, object] = {}
            for row in obj["entries"]:
                if len(row) != 4:
                    raise InvalidTensor(f"entry {row!r} is not [i, j, k, coefficient]", 'write entries as [i, j, k, "p/q"]')
                ent[(row[0], row[1], row[2])] = row[3]
            return cls(ent, shape, obj.get("name"))
        if "support" in obj:
            return cls.from_support(obj["support"], shape, obj.get("name"))
        raise InvalidTensor("tensor JSON needs 'entries' or 'support'", "see schema/tensor.schema.json")

    def to_json(self) -> dict[str, Any]:
        """``lasertensor.tensor/1`` JSON: shape and sparse entries ``[i, j, k, "p/q"]``."""
        out: dict[str, Any] = {"format": TENSOR_FORMAT}
        if self.name:
            out["name"] = self.name
        out["shape"] = list(self._shape)
        out["entries"] = [[*k, frac_str(v)] for k, v in self._entries.items()]
        return out

    def fingerprint(self) -> dict[str, Any]:
        """Identity of the tensor independent of its name: shape, nnz and a short sha256.

        The hash is over the canonical JSON of the shape and the sorted entries
        (coefficients as reduced fractions), so equal tensors have equal fingerprints.
        """
        import hashlib

        canon = json.dumps(
            {"shape": list(self._shape), "entries": sorted([*k, frac_str(v)] for k, v in self._entries.items())},
            separators=(",", ":"),
            sort_keys=True,
        )
        h = hashlib.sha256(canon.encode()).hexdigest()
        return {"shape": list(self._shape), "nnz": self.nnz, "sha256": h[:16]}

    def fingerprint_str(self) -> str:
        """``"7x7x7 nnz=31 sha256:0123abcd..."``, for one-line displays."""
        f = self.fingerprint()
        return f"{'x'.join(map(str, f['shape']))} nnz={f['nnz']} sha256:{f['sha256']}"

    # ------------------------------------------------------------- properties
    @property
    def shape(self) -> Index:
        """Dimensions of the three legs."""
        return self._shape

    @property
    def entries(self) -> dict[Index, Fraction]:
        """Copy of the nonzero coefficients, keyed by index triple."""
        return dict(self._entries)

    @property
    def support(self) -> list[Index]:
        """Index triples with nonzero coefficient."""
        return list(self._entries)

    @property
    def nnz(self) -> int:
        """Number of nonzero coefficients."""
        return len(self._entries)

    def __getitem__(self, idx: Sequence[int]) -> Fraction:
        return self._entries.get(tuple(idx), Fraction(0))  # type: ignore[arg-type]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Tensor) and self._shape == other._shape and self._entries == other._entries

    def __hash__(self) -> int:
        return hash((self._shape, tuple(self._entries.items())))

    def __repr__(self) -> str:
        label = f"{self.name}, " if self.name else ""
        return f"Tensor({label}shape={self._shape}, nnz={self.nnz})"

    def is_zero(self) -> bool:
        """True if every coefficient is zero."""
        return not self._entries

    def is_support_tensor(self) -> bool:
        """All coefficients are 1."""
        return all(v == 1 for v in self._entries.values())

    # ------------------------------------------------------------ operations
    def kron(self, other: Tensor) -> Tensor:
        """Tensor (Kronecker) product, grouping legs: index ``(i*b' + i', ...)``."""
        a2, b2, c2 = other._shape
        ent = {}
        for (i, j, k), u in self._entries.items():
            for (x, y, z), v in other._entries.items():
                ent[(i * a2 + x, j * b2 + y, k * c2 + z)] = u * v
        shape = tuple(s * t for s, t in zip(self._shape, other._shape))
        return Tensor(ent, shape, _join(self.name, other.name, "⊗"))

    __matmul__ = kron

    def power(self, n: int) -> Tensor:
        """n-th tensor power (n >= 1). Size grows as nnz**n."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise InvalidTensor("power must be an integer >= 1", "use n = 1, 2, 3, ...")
        if n == 1:
            return Tensor(dict(self._entries), self._shape, self.name)  # a copy; never rename the input
        out = self.kron(self)
        for _ in range(n - 2):
            out = out.kron(self)
        out.name = f"({self.name})^{n}" if self.name else None
        return out

    def __pow__(self, n: int) -> Tensor:
        return self.power(n)

    def direct_sum(self, other: Tensor) -> Tensor:
        """Block-diagonal direct sum (each leg gets the sum of dimensions)."""
        a, b, c = self._shape
        ent = dict(self._entries)
        for (i, j, k), v in other._entries.items():
            ent[(i + a, j + b, k + c)] = v
        shape = tuple(s + t for s, t in zip(self._shape, other._shape))
        return Tensor(ent, shape, _join(self.name, other.name, "⊕"))

    def scale(self, c: object) -> Tensor:
        """Multiply every coefficient by the rational ``c``."""
        f = _coef(c)
        return Tensor({k: v * f for k, v in self._entries.items()}, self._shape, self.name)

    def add(self, other: Tensor) -> Tensor:
        """Entrywise sum (same shape)."""
        if self._shape != other._shape:
            raise InvalidTensor("shapes differ", "use direct_sum for tensors of different shapes")
        ent = dict(self._entries)
        for k, v in other._entries.items():
            ent[k] = ent.get(k, Fraction(0)) + v
        return Tensor(ent, self._shape)

    def permute(self, perm: Sequence[int]) -> Tensor:
        """Reorder legs: new leg ``t`` is old leg ``perm[t]``."""
        if sorted(perm) != [0, 1, 2]:
            raise InvalidTensor(f"{perm!r} is not a permutation of (0, 1, 2)", "e.g. (1, 2, 0)")
        ent = {tuple(k[p] for p in perm): v for k, v in self._entries.items()}
        return Tensor(ent, tuple(self._shape[p] for p in perm), self.name)  # type: ignore[arg-type]

    def cyclic(self) -> Tensor:
        """Cyclic shift ``a (x) b (x) c -> b (x) c (x) a``."""
        return self.permute((1, 2, 0))

    def cyclic_symmetrisation(self) -> Tensor:
        """``T (x) CT (x) C^2T``; cyclically invariant up to reordering of factors."""
        out = self.kron(self.cyclic()).kron(self.cyclic().cyclic())
        out.name = f"cyc({self.name})" if self.name else None
        return out

    def is_cyclically_symmetric(self) -> bool:
        """Invariant under the cyclic leg shift (in this basis)."""
        return self == self.cyclic()

    def is_symmetric(self) -> bool:
        """Invariant under all six permutations of the legs (in this basis)."""
        return self.is_cyclically_symmetric() and self == self.permute((1, 0, 2))

    def restrict(self, A: Sequence[Sequence[object]], B: Sequence[Sequence[object]], C: Sequence[Sequence[object]]) -> Tensor:
        """``(A (x) B (x) C) T`` for rational matrices; A has shape (a', a)."""
        mats = [[[_coef(x) for x in row] for row in M] for M in (A, B, C)]
        for t, M in enumerate(mats):
            if any(len(row) != self._shape[t] for row in M):
                raise InvalidTensor(
                    f"matrix {t} must have {self._shape[t]} columns", "matrices act on the left: shape (new_dim, old_dim)"
                )
        cols = [[{r: M[r][c] for r in range(len(M)) if M[r][c]} for c in range(self._shape[t])] for t, M in enumerate(mats)]
        ent: dict[Index, Fraction] = {}
        for (i, j, k), v in self._entries.items():
            for x, ax in cols[0][i].items():
                for y, by in cols[1][j].items():
                    for z, cz in cols[2][k].items():
                        ent[(x, y, z)] = ent.get((x, y, z), Fraction(0)) + v * ax * by * cz
        return Tensor(ent, tuple(len(M) for M in mats))

    def zero_out(self, keep: Sequence[Iterable[int]]) -> Tensor:
        """Zero every basis vector not in ``keep[t]`` on leg t; shape unchanged."""
        ks = [set(k) for k in keep]
        ent = {k: v for k, v in self._entries.items() if all(k[t] in ks[t] for t in range(3))}
        return Tensor(ent, self._shape, self.name)

    def subtensor(self, keep: Sequence[Sequence[int]]) -> Tensor:
        """Restrict to basis subsets and reindex them 0, 1, ... in the given order."""
        maps = [{x: n for n, x in enumerate(k)} for k in keep]
        ent = {
            tuple(maps[t][k[t]] for t in range(3)): v for k, v in self._entries.items() if all(k[t] in maps[t] for t in range(3))
        }
        return Tensor(ent, tuple(len(k) for k in keep))  # type: ignore[arg-type]

    # ----------------------------------------------------------- invariants
    def flattening(self, leg: int) -> list[list[Fraction]]:
        """Matrix of leg ``leg`` against the other two legs."""
        o = [t for t in range(3) if t != leg]
        n2 = self._shape[o[1]]
        M = [[Fraction(0)] * (self._shape[o[0]] * n2) for _ in range(self._shape[leg])]
        for k, v in self._entries.items():
            M[k[leg]][k[o[0]] * n2 + k[o[1]]] = v
        return M

    def flattening_ranks(self) -> Index:
        """Exact ranks of the three flattenings (lower bounds for border rank)."""
        from flint import fmpq_mat

        out = []
        for leg in range(3):
            M = self.flattening(leg)
            if not M or not M[0]:
                out.append(0)
                continue
            out.append(fmpq_mat([[_fmpq(x) for x in row] for row in M]).rank())
        return tuple(out)  # type: ignore[return-value]

    def is_concise(self) -> bool:
        """Every flattening has full rank (no leg can be shrunk by a basis change)."""
        return self.flattening_ranks() == self._shape


def _fmpq(x: Fraction):  # noqa: ANN202
    from flint import fmpq

    return fmpq(x.numerator, x.denominator)


def _join(a: str | None, b: str | None, op: str) -> str | None:
    return f"{a}{op}{b}" if a and b else None


def verify_decomposition(T: Tensor, terms: Sequence[tuple[Sequence[object], Sequence[object], Sequence[object]]]) -> bool:
    """Exactly check ``T == sum_r u_r (x) v_r (x) w_r``; proves rank(T) <= len(terms)."""
    ent: dict[Index, Fraction] = {}
    for u, v, w in terms:
        uu, vv, ww = ([_coef(x) for x in vec] for vec in (u, v, w))
        if (len(uu), len(vv), len(ww)) != T.shape:
            raise InvalidTensor("factor lengths must match the tensor shape", f"shape is {T.shape}")
        for i, a in enumerate(uu):
            if not a:
                continue
            for j, b in enumerate(vv):
                if not b:
                    continue
                for k, c in enumerate(ww):
                    if c:
                        ent[(i, j, k)] = ent.get((i, j, k), Fraction(0)) + a * b * c
    return Tensor(ent, T.shape) == T
