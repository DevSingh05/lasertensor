# lasertensor

The laser method and matrix-multiplication rates of tensors, in Python, with exact certificates.

`lasertensor` builds three-party tensors, runs Coppersmith–Winograd's and Le Gall's laser-method
analyses on them, and returns bounds that are checked in exact rational and interval (Arb ball)
arithmetic. Every bound comes with a JSON certificate that anyone can re-check from scratch. Searches
use floating point only to propose witnesses; nothing they produce is trusted until the verifier
passes.

It reproduces Coppersmith–Winograd's ω < 2.3871900 and ω < 2.3754770; ω < 2.3729269 from CW_5^⊗4
(Vassilevska Williams 2012, as listed in Le Gall's Table 1, which Le Gall recovers with his
Algorithm B; his Algorithm A gives 2.3729372); Le Gall's ω < 2.3728642 from CW_5^⊗8; the bound
r(W) ≥ 0.427104823989094; and the small-tensor catalogue of the two papers cited below.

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
RateBounds(CW(1): 0.6687954689 <= r <= 0.7044277781 if omega = 9/4 exactly)
```

## Conventions

* A tensor has three legs and rational coefficients, `T = Σ c_ijk e_i ⊗ e_j ⊗ e_k`.
* `matmul(l, m, n)` is ⟨l,m,n⟩ = Σ e_ij ⊗ e_jk ⊗ e_ki. `W()` is e_100 + e_010 + e_001.
* `r(T)`, the *rate*, is the supremum of log₂N / n over ⟨N,N,N⟩ ≲ T^⊗n: bits of square matrix
  side per copy of T. So r(⟨n,n,n⟩) = log₂ n.
* `omega` is the exponent ω, and every ω or ρ input must lie in [2, 3]. `rho` is the value of ω used
  inside an analysis (it bounds V_{ρ/3}). Which way a bound computed at x stays valid depends on its
  form: laser bounds and lower bounds log₂Q̃/ω hold whenever ω ≤ x; upper bounds log₂R̃/ω hold
  whenever ω ≥ x; quantum-functional bounds and exact formulas hold for every ω; results paper 2
  states only under ω = 9/4 are used only at 9/4. `RateBounds`
  records this for each bound: its `interval` is for ω = x exactly, and `under("omega<=x")` /
  `under("omega>=x")` give what holds if only the inequality is known. Pass exact values as strings:
  `"9/4"`, `"2.371339"`.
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

`laser_bound` accepts a tensor that is symmetric under all six leg permutations, coefficients included
(`T.is_symmetric()`), with a level decomposition (same levels on every leg) of constant level total,
a one-dimensional level 0, and nonsingular pairings in the blocks (0, l, D−l). It finds such
levels itself (`find_level_decompositions`), or takes `levels=[...]`. If the tensor does not qualify,
the error says why and what to try. For ω bounds from a custom tensor, pass
`rank_decomposition=[(u, v, w), ...]` (checked exactly) or `rank_upper=` (recorded as an assumption). [`examples/new_tensor.py`](https://github.com/DevSingh05/lasertensor/blob/main/examples/new_tensor.py) runs the whole
pipeline on a tensor that is not in any catalogue.

### Rate bounds and the value of ω

`rate_bounds(T, omega="9/4")` collects every bound the package can prove for `T`. Each bound says
which way it stays valid: laser bounds and lower bounds log₂Q̃/ω computed at x hold whenever ω ≤ x;
upper bounds log₂R̃/ω hold whenever ω ≥ x; quantum-functional bounds, the flattening cap and exact
formulas hold for every ω; and a few results of paper 2 (pair transfer, group algebras) are stated
only for ω = 9/4 and are used only there. `RateBounds.interval` is the interval if ω = x exactly;
`under("omega<=x")` and `under("omega>=x")` give what holds if you only know an inequality.

If the bounds at ω = x contradict each other, the result has `inconsistent = True`. Every bound is
proved, so this means ω = x is impossible: for example `rate_bounds(W(), "3")` finds
r(W) ≥ 0.3669 (laser, valid for all ω ≤ 3) but r(W) ≤ 1/3 if ω = 3. Pass `strict=True` to raise
`InconsistentBounds` instead. The same check runs on each one-sided interval:
`inconsistent_under("omega>=x")` means ω < x, and `inconsistent_under("omega<=x")` means ω > x
(`lasertensor bounds` marks such lines).

### Command line

Every command takes `--json` (stable keys; errors as `{"ok": false, "error": {"code", "message", "hint"}}`).
Exit codes: 0 success, 1 the check ran and failed (unverified bound, invalid certificate, or `bounds` found
the bounds at the given ω inconsistent), 2 bad input.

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

Every row is a test in `tests/` (`pytest` runs them all in about 25 s).

| Result | Source | lasertensor | Test |
|---|---|---|---|
| ω < 2.3871900 (CW_6, first power) | CW90 | `cw90.omega_bound(6, 1)` gives 2.38719 | `test_cw90_closed_forms` |
| ω < 2.3754770 (CW_6, square) | CW90 | closed form, and the recursion in both modes | `test_cw90_closed_forms`, `test_legall_thresholds` |
| ω < 2.3729269 (CW_5^⊗4) | Vassilevska Williams 2012 (STOC), as listed in Le Gall 2014, Table 1; Le Gall §6.3 recovers it with Algorithm B (his Algorithm A: 2.3729372) | certified; the mode `B` search finds exactly 2.3729269 | `test_legall_thresholds` |
| ω < 2.3728642 (CW_5^⊗8) | Le Gall 2014, Table 1 and §6.3 | certified | `test_legall_thresholds` |
| r(W) ≥ 0.427104823989094 (ω ≤ 9/4) | paper 1, Thm 5.4 | bundled certificate; a fresh search agrees in all 15 digits | `test_paper1_rate_of_W`, `test_search_reproduces_paper1_exactly` |
| r(W) ≥ 0.414293282739670 (ω < 2.371339) | paper 1, Thm 5.4 | bundled certificate | `test_paper1_rate_of_W` |
| r(W) ≥ 0.426125 from W^⊗4, 0.427062 from W^⊗8 | paper 1, Thm 5.2 and §5 | recursion powers 4 and 8 | `test_paper1_intermediate_levels` |
| CW_q, cw_q, C[x]/x^k, A_q, group algebras, qutrit strata, Dicke rows | paper 2 catalogue | 10-digit match with `catalogue.csv` | `tests/test_rates.py`, `test_paper2_*` |
| ⟨2,2,2⟩ has rank ≤ 7 | Strassen 1969 | exact check of the decomposition | `test_strassen_rank_7` |

2.371339 is the bound in the SODA 2025 version (arXiv v1) of arXiv:2404.16349; the current arXiv
version (v3, August 2026) states ω < 2.371177. The package keeps 2.371339 as the conditional input
because that is the value paper 1 used.

**A small gap to Le Gall's CW_5^⊗8 figure.** Bisection on ρ certifies ω < 2.3728607 at CW_5^⊗8 in
mode `full` and ω < 2.3728615 in mode `B` (at CW_5^⊗4: 2.3729254 and 2.3729269). Le Gall reports
2.3728642. This is an artefact of the local optimiser Le Gall used (Maple's NLPSolve for the
components, Matlab's fmincon for the top level; his §6.3), not a looser or different constraint set
here: mode `B` imposes the same constraints as his Algorithm B. Evidence:

* Le Gall's published top-level distribution (his Table 4), evaluated with this package's component
  values, gives V ≥ 5,764,866.97; with his own component values it gives 5,764,802.84, the number he
  reports (> 5,764,801 = 7^8).
* At ρ = 2.3728642 the gain comes from two components, (6, 6, 4) and (10, 4, 2), whose values come
  out higher here (ratios 1.000173 and 1.000073). Two others, (8, 4, 4) and (8, 6, 2), come out
  slightly lower (0.99968 and 0.99995); the rest of his table agrees to within 4·10⁻⁶ relative.
* An independent checker written only with `fractions` and `flint.arb` reproduces the margins
  V − 7^8 ≥ 1.9129989748 (mode `full`, ρ = 2.3728607) and 1.1978465809 (mode `B`, ρ = 2.3728615).

These are not new bounds on ω: the refined laser method already gives ω < 2.37286 (Alman and
Vassilevska Williams 2020), and later work goes much lower. No literature search has been done for
whether the CW_5^⊗8 figure has been improved by others.

## How certificates work

Le Gall's recursion groups the levels of T^⊗m so that every block has a level triple summing to mD.
Blocks with a zero level are pairings whose value is known exactly. Every other block, and the top
level, gets a witness: positive rational factors f(i, x) and a rational law P on the sub-blocks. The
verifier

1. rebuilds the family itself, never trusting the file: built-ins (`W`, `CW(q)`, `cw(q)`, `C[x]/x^k`)
   from their name, custom families from the tensor and levels embedded in the certificate. The
   file's family data must equal the rebuilt one, and the asymptotic-rank bound behind an ω claim is
   the built-in one or the length of an embedded rank decomposition checked exactly. A rank bound you
   supply yourself (`rank_upper=`) is listed in `assumptions` and only gives a *conditional* ω claim;
2. checks ρ ∈ [2, 3] and rebuilds each node's support from the family (the certificate's copy must match);
3. forms Q(u) ∝ Π_i f(i, u_i) and checks in exact rationals that P is a positive probability vector
   with exactly Q's marginals, so that Q is the maximum-entropy law with those marginals and the
   penalty is D(P‖Q);
4. evaluates (1/3) Σ_i H(P_i) + Σ_s P_s v_s − D(P‖Q) in 256-bit ball arithmetic.

A wrong digit anywhere makes `verify` fail with a `certificate_invalid` error. The JSON formats are
documented in [`schema/certificate.schema.json`](https://github.com/DevSingh05/lasertensor/blob/main/schema/certificate.schema.json) and
[`schema/tensor.schema.json`](https://github.com/DevSingh05/lasertensor/blob/main/schema/tensor.schema.json). Mode `B` also requires P = Q (no penalty).

A tutorial computing r(W) step by step is in [`docs/tutorial.md`](https://github.com/DevSingh05/lasertensor/blob/main/docs/tutorial.md).
A short tour of what the package prints, with real outputs, is in
[`docs/preview.md`](https://github.com/DevSingh05/lasertensor/blob/main/docs/preview.md) (on GitHub only; not in the sdist).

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

The bundled data (`src/lasertensor/data/certificates.json.gz`, `catalogue.csv` and
`support_cert.json`) is converted by `scripts/build_bundled.py` from the compute data of those two
papers, by Dev Pratap Singh. As distributed in this package it is licensed CC BY 4.0, not MIT; see
[`LICENSE-data`](https://github.com/DevSingh05/lasertensor/blob/main/LICENSE-data), which lists the files and the changes made. If you reuse the data,
credit the two papers above.

I used AI tools (Claude and GPT-6.3 Astra) to help with computations and drafting.

## License

Code: MIT ([`LICENSE`](https://github.com/DevSingh05/lasertensor/blob/main/LICENSE)). Bundled data files: CC BY 4.0 ([`LICENSE-data`](https://github.com/DevSingh05/lasertensor/blob/main/LICENSE-data)).
SPDX: `MIT AND CC-BY-4.0`. Author: Dev Pratap Singh.
