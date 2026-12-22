# lasertensor

The laser method and matrix-multiplication rates of tensors, in Python, with exact certificates.

`lasertensor` builds three-party tensors, runs Coppersmith–Winograd's and Le Gall's laser-method
analyses on them, and returns bounds that are checked in exact rational and interval (Arb ball)
arithmetic. Every bound comes with a JSON certificate that anyone can re-check from scratch. Searches
use floating point only to propose witnesses; nothing they produce is trusted until the verifier
passes.

It reproduces Coppersmith–Winograd's ω < 2.3871900 and ω < 2.3754770, Le Gall's ω < 2.3729269 and
ω < 2.3728642, the bound r(W) ≥ 0.427104823989094, and the small-tensor catalogue of the two papers
cited below.

## Install

```sh
pip install lasertensor
```

Python ≥ 3.10. The only dependencies are `python-flint` and `numpy`, both with wheels. A clean install
takes about 6 s including downloads; `import lasertensor` takes about 0.06 s warm and 0.35 s cold.

## Quickstart

```python
import lasertensor as lt

res = lt.laser_bound(lt.W(), omega="9/4", level=16)   # Le Gall's recursion on W^(x)16
print(res.verified, res.exact, res.value)
print(res.claim)

T = lt.Tensor.from_support([(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 2), (0, 2, 0), (2, 0, 0)])
print(lt.rate_bounds(T))
```

Output:

```text
True 213552411994547/500000000000000 0.427104823989094
r(W) >= 0.427104823989094 assuming omega <= 9/4
RateBounds(tensor: 0.6687954689 <= r <= 0.7044277781 at omega=9/4)
```

## Conventions

* A tensor has three legs and rational coefficients, `T = Σ c_ijk e_i ⊗ e_j ⊗ e_k`.
* `matmul(l, m, n)` is ⟨l,m,n⟩ = Σ e_ij ⊗ e_jk ⊗ e_ki. `W()` is e_100 + e_010 + e_001.
* `r(T)`, the *rate*, is the supremum of log₂N / n over ⟨N,N,N⟩ ≲ T^⊗n: bits of square matrix
  side per copy of T. So r(⟨n,n,n⟩) = log₂ n.
* `omega` is the exponent ω. `rho` is the value of ω used inside an analysis (it bounds V_{ρ/3}). A
  rate bound computed at ρ holds whenever ω ≤ ρ. Pass exact values as strings: `"9/4"`, `"2.371339"`.
* The *value* V_τ(T) is Coppersmith–Winograd's. For symmetric T, log₂ V_{ω/3}(T) = ω · r(T).
* All logarithms are base 2.

## API overview

| Area | Functions |
|---|---|
| Tensors | `Tensor`, `Tensor.from_support / from_array / from_json`, `.kron` (`@`), `.power` (`**`), `.direct_sum`, `.restrict`, `.zero_out`, `.subtensor`, `.permute`, `.cyclic`, `.cyclic_symmetrisation`, `.flattening_ranks`, `verify_decomposition` |
| Families | `matmul`, `unit`, `W`, `CW` (big CW_q), `cw` (small cw_q), `truncated_polynomial`, `null_algebra`, `make`, `parse_name`, `strassen_decomposition`, `qutrit_strata` |
| Structure | `LevelDecomposition` (blocks, tightness, powers), `find_level_decompositions`, `is_tight`, `tight_labels`, `is_free` |
| Laser method | `laser_bound` → `LaserResult` (`.verified`, `.value`, `.exact`, `.claim`, `.omega_bound`, `.certificate`, `.verify()`, `.table()`, `.to_json()`, `.save()`); `omega_upper_bound`; `search`; `verify`; `LaserFamily`; `Certificate`; `lasertensor.laser.cw90` (closed forms) |
| Rates | `rate_bounds` → `RateBounds`; `sandwich`; `support_lower_bound`; `quantum_upper_bound`; `optimise_support_witness`; `support_bounds`; formulas in `lasertensor.rates` |
| Data | `catalogue()`, `lookup(id)` (paper 2's 175 rows), `lasertensor.bundled.certificates()` (28 certificates from both papers) |
| Batch | `sweep(tensors, method="laser" or "rates", workers=4)` |

`help(lasertensor)` prints the same map. The API reference is generated with pdoc:
`pip install "lasertensor[docs]" && sh scripts/build_docs.sh` (writes `docs/api/`).

### Laser bounds on your own tensor

`laser_bound` accepts a tensor whose support has a symmetric level decomposition with a constant level
total, a one-dimensional level 0, and nonsingular pairings in the blocks (0, l, D−l). It finds such
levels itself (`find_level_decompositions`), or takes `levels=[...]`. If the tensor does not qualify,
the error says why and what to try. [`examples/new_tensor.py`](examples/new_tensor.py) runs the whole
pipeline on a tensor that is not in any catalogue.

### Command line

Every command takes `--json` (stable keys; errors as `{"ok": false, "error": {"code", "message", "hint"}}`).

```sh
lasertensor rate W --omega 9/4 --level 16          # r(W) >= 0.427104823989094
lasertensor rate CW5 --rho 2.3728642 --level 8 --save cert.json
lasertensor verify cert.json
lasertensor legall --q 5 --level 4                 # searches for the best rho, then certifies it
lasertensor cw90 --q 6 --level 2                   # omega < 2.375477
lasertensor bounds cw3                             # best lower and upper bounds on r(cw_3)
lasertensor info CW2                               # ranks, tightness, level decompositions
lasertensor catalogue N08
```

## Reproducing the literature

Every row is a test in `tests/` (`pytest` runs them all in about 10 s).

| Result | Source | lasertensor | Test |
|---|---|---|---|
| ω < 2.3871900 (CW_6, first power) | CW90 | `cw90.omega_bound(6, 1)` gives 2.38719 | `test_cw90_closed_forms` |
| ω < 2.3754770 (CW_6, square) | CW90 | closed form, and the recursion in both modes | `test_cw90_closed_forms`, `test_legall_thresholds` |
| ω < 2.3729269 (CW_5^⊗4) | Le Gall 2014, Table 1 | certified; the mode `B` search finds exactly 2.3729269 | `test_legall_thresholds` |
| ω < 2.3728642 (CW_5^⊗8) | Le Gall 2014, Table 1 | certified | `test_legall_thresholds` |
| r(W) ≥ 0.427104823989094 (ω ≤ 9/4) | paper 1, Thm 5.4 | bundled certificate; a fresh search agrees in all 15 digits | `test_paper1_rate_of_W`, `test_search_reproduces_paper1_exactly` |
| r(W) ≥ 0.414293282739670 (ω < 2.371339) | paper 1, Thm 5.4 | bundled certificate | `test_paper1_rate_of_W` |
| r(W) ≥ 0.426125 from W^⊗4, 0.427062 from W^⊗8 | paper 1, Thm 5.2 and §5 | recursion powers 4 and 8 | `test_paper1_intermediate_levels` |
| CW_q, cw_q, C[x]/x^k, A_q, group algebras, qutrit strata, Dicke rows | paper 2 catalogue | 10-digit match with `catalogue.csv` | `tests/test_rates.py`, `test_paper2_*` |
| ⟨2,2,2⟩ has rank ≤ 7 | Strassen 1969 | exact check of the decomposition | `test_strassen_rank_7` |

One observation from the search has not been checked against later literature. With the same
recursion, bisection on ρ certifies ω < 2.3729254 at CW_5^⊗4 and ω < 2.3728607 at CW_5^⊗8 in mode
`full` (mode `B`: 2.3729269 and 2.3728615). Le Gall's table lists 2.3729269 and 2.3728642. Treat
these as numerical facts about this implementation, not as new results.

## How certificates work

Le Gall's recursion groups the levels of T^⊗m so that every block has a level triple summing to mD.
Blocks with a zero level are pairings whose value is known exactly. Every other block, and the top
level, gets a witness: positive rational factors f(i, x) and a rational law P on the sub-blocks. The
verifier

1. rebuilds each node's support from the family description (the certificate's copy must match);
2. forms Q(u) ∝ Π_i f(i, u_i) and checks in exact rationals that P is a positive probability vector
   with exactly Q's marginals, so that Q is the maximum-entropy law with those marginals and the
   penalty is D(P‖Q);
3. evaluates (1/3) Σ_i H(P_i) + Σ_s P_s v_s − D(P‖Q) in 256-bit ball arithmetic.

A wrong digit anywhere makes `verify` fail with a `certificate_invalid` error. The JSON formats are
documented in [`schema/certificate.schema.json`](schema/certificate.schema.json) and
[`schema/tensor.schema.json`](schema/tensor.schema.json). Mode `B` also requires P = Q (no penalty).

A tutorial computing r(W) step by step is in [`docs/tutorial.md`](docs/tutorial.md).

## Limitations

* The recursion handles symmetric, CW-like level structures. Other laser-method variants (asymmetric
  hashing, the refined laser method of Alman and Vassilevska Williams) are not implemented.
* The witness search can stall on some nodes. It then uses a uniform witness, which is valid but loose,
  and lists those nodes in `certificate.meta["uniform_fallback_nodes"]`. For CW_5 it does not yet reach
  power 16.
* Support and quantum-functional bounds use a numerical optimiser. The bounds are rigorous; their
  optimality is not claimed.
* Rate bounds at ω = 9/4 take OpenAI's 2026 determination ω = 9/4 as an input, as both papers do.

## Citation

If you use this package, cite the papers whose methods and certificates it implements:

* D. Coppersmith, S. Winograd, *Matrix multiplication via arithmetic progressions*, J. Symbolic
  Comput. 9 (1990), 251–280.
* F. Le Gall, *Powers of tensors and fast matrix multiplication*, ISSAC 2014, 296–303;
  [arXiv:1401.7714](https://arxiv.org/abs/1401.7714).
* J. Alman, V. Vassilevska Williams, *Limits on all known (and some unknown) approaches to matrix
  multiplication*, FOCS 2018; [arXiv:1810.08671](https://arxiv.org/abs/1810.08671).
* J. Alman, V. Vassilevska Williams, *A refined laser method and faster matrix multiplication*,
  [arXiv:2010.05846](https://arxiv.org/abs/2010.05846).
* J. Alman, R. Duan, V. Vassilevska Williams, Y. Xu, Z. Xu, R. Zhou, *More asymmetry yields faster
  matrix multiplication*, SODA 2025; [arXiv:2404.16349](https://arxiv.org/abs/2404.16349).
* M. Christandl, P. Vrana, J. Zuiddam, *Universal points in the asymptotic spectrum of tensors*,
  J. Amer. Math. Soc. 36 (2023); [arXiv:1709.07851](https://arxiv.org/abs/1709.07851).
* V. Strassen, *Degeneration and complexity of bilinear maps: some asymptotic spectra*, J. Reine
  Angew. Math. 413 (1991), 127–180.
* D. P. Singh, *The rate of conversion of W-tensors into matrix multiplication*, 2026,
  [github.com/DevSingh05/tensor-geometry, tag w-rate-v1](https://github.com/DevSingh05/tensor-geometry/tree/w-rate-v1).
* D. P. Singh, *The matrix-multiplication spectrum of small tensors after ω = 9/4*, 2026,
  [github.com/DevSingh05/tensor-geometry, tag spectrum-v1](https://github.com/DevSingh05/tensor-geometry/tree/spectrum-v1).

The bundled certificates and `catalogue.csv` are converted from those two tags by
`scripts/build_bundled.py`.

I used AI tools (Claude and GPT-6.3 Astra) to help with computations and drafting.

## License

MIT. Author: Dev Pratap Singh.
