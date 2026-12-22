# Tutorial: computing r(W)

This walks through the bound r(W) ≥ 0.427104823989094 of paper 1 (Theorem 5.4), from the definition
to a re-checkable certificate. Every output below is real output of the code above it.

## 1. The tensor and the sandwich

```python
from fractions import Fraction
import lasertensor as lt
from lasertensor import rates

W = lt.W()
print(W, W.support, W.flattening_ranks(), lt.is_tight(W))
```

```text
Tensor(W, shape=(2, 2, 2), nnz=3) [(0, 0, 1), (0, 1, 0), (1, 0, 0)] (2, 2, 2) True
```

W has border rank 2, so its asymptotic rank is 2. Its support is tight, so its asymptotic subrank
is 2^h(1/3) (Strassen 1991). The general bound log₂Q̃/ω ≤ r ≤ log₂R̃/ω (paper 1, Prop. 3.1) at
ω = 9/4:

```python
lo, hi = lt.sandwich(rates.binary_entropy(Fraction(1, 3)), 1, "9/4")
print(float(lo.lower()), float(hi.upper()))
```

```text
0.4081314818019953 0.4444444444444445
```

## 2. W ⊗ W has the block structure of CW_2

Group each leg's basis of W ⊗ W by Hamming weight (paper 1, Lemma 5.1):

```python
WW = W @ W
d = lt.LevelDecomposition.symmetric(WW, [0, 1, 1, 2])
print(d.block_support())
print({b: blk.shape for b, blk in d.blocks().items()})
```

```text
[(0, 0, 2), (0, 1, 1), (0, 2, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0)]
{(0, 0, 2): (1, 1, 1), (0, 1, 1): (1, 2, 2), (0, 2, 0): (1, 1, 1), (1, 0, 1): (2, 1, 2), (1, 1, 0): (2, 2, 1), (2, 0, 0): (1, 1, 1)}
```

Three single terms and three 2-dimensional pairings: the blocks of CW_2. The laser method uses only
this block structure, so the CW_2 analysis applies to W ⊗ W over every field.

## 3. Coppersmith–Winograd's closed forms

Level 1 (weight b = 3/13 on each pairing block) and level 2 (paper 1, Theorem 5.2), both in ball
arithmetic, normalised to a rate of W:

```python
from lasertensor.laser import cw90

v1 = cw90.level1_log2_value(2, "9/4", Fraction(3, 13))
print(v1 / (2 * 9 / 4))
v2 = cw90.level2_log2_value(2, "9/4", "0.0506", "0.0852", "0.1386")
print(float((v2 / 9).lower()))
```

```text
[0.420713209164731 +/- 7.21e-17]
0.4261253527612956
```

The package computes at 256 bits internally, but it does not change python-flint's global
precision. Arithmetic you do yourself on the returned balls (the division above) runs at your
current `flint.ctx.prec`, 53 bits by default, which is why that ball is wider. Set
`flint.ctx.prec = 256` first if you want tighter balls; every enclosure stays rigorous either way.

## 4. Le Gall's recursion to W^⊗16

`laser_bound` searches witnesses for powers 1, 2, 4, 8, 16, then verifies them exactly.
`source="search"` ignores the certificate shipped with paper 1, so this recomputes it.

```python
res = lt.laser_bound(W, omega="9/4", level=16, source="search")
for row in res.table():
    print(row["m"], row["rate_lower"]["lower"], row["penalty_bits"]["upper"])
```

```text
1 0.408131481801995 0.000000000000000000
2 0.420713230357372 0.000000000000000000
4 0.426125361282249 0.000000000000000000
8 0.427062438506342 0.000001925829620016
16 0.427104823989094 0.000000304639239351
```

Power 1 is the baseline (4/9)h(1/3). Power 4 is Theorem 5.2. Power 16 is Theorem 5.4, equal in all 15
digits to the published certificate. The last column is the penalty D(P‖Q) in bits: it is zero until
power 8, where the recursion first gains from distributions that are not of product form.

## 5. What a certificate contains

```python
node = res.certificate.nodes["4:(1, 1, 2)"]
print(node.support, node.probabilities)
```

```text
[(0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)] [Fraction(6484197773255047, 43812612054668914), Fraction(7711054127039705, 21906306027334457), Fraction(7711054127039705, 21906306027334457), Fraction(6484197773255047, 43812612054668914)]
```

This is the (1,1,2) block of CW_2^⊗2 split into its four sub-blocks. Its weights are x/2, x/2,
(1−x)/2, (1−x)/2, as in the proof of Theorem 5.2.

## 6. Save, reload, tamper

```python
res.save("w16.json")
c = lt.Certificate.load("w16.json")
c.nodes["16:top"].factors[0] += Fraction(1, 10**30)
print(lt.verify(c).ok, lt.verify(c).error)
```

```text
False {'code': 'certificate_invalid', 'message': '16:top: marginals of P and Q differ', 'hint': 'P must have exactly the marginals of the product-form Q'}
```

A change of 10⁻³⁰ in one factor breaks the exact marginal check. On the command line:
`lasertensor verify w16.json`.
