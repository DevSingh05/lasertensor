# Preview

## Quickstart (from the README)

```sh
pip install lasertensor
```

```python
import lasertensor as lt

res = lt.laser_bound(lt.W(), omega="9/4", level=16)   # Le Gall's recursion on W^(x)16
print(res.verified, res.exact, res.value)
print(res.claim)

T = lt.Tensor.from_support([(0, 1, 1), (1, 0, 1), (1, 1, 0), (0, 0, 2), (0, 2, 0), (2, 0, 0)])
print(lt.rate_bounds(T))
```

```text
True 213552411994547/500000000000000 0.427104823989094
r(W) >= 0.427104823989094 assuming omega <= 9/4
RateBounds(CW(1): 0.6687954689 <= r <= 0.7044277781 if omega = 9/4 exactly)
```

## Example: a tensor that is not in any catalogue

`examples/new_tensor.py` builds a four-level variant of the Coppersmith–Winograd tensor from its
support, lets the package find the level decomposition, runs the laser method, adds upper bounds, and
writes a certificate that is then re-checked from the file.

```python
from itertools import permutations
import lasertensor as lt

q = 3
e0, star = 0, 2 * q + 1
a, b = list(range(1, q + 1)), list(range(q + 1, 2 * q + 1))
terms = set()
for i in range(q):
    terms |= set(permutations((e0, a[i], b[i])))
    terms.add((a[i], a[i], a[i]))
terms |= set(permutations((e0, e0, star)))
T = lt.Tensor.from_support(sorted(terms), (2 * q + 2,) * 3, name=f"stretchedCW({q})")

print(T, "flattening ranks", T.flattening_ranks(), "symmetric", T.is_symmetric())
print("constant-sum levels found:", [d.levels[0] for d in lt.find_level_decompositions(T)][:3])
res = lt.laser_bound(T, omega="9/4", level=8)          # searches, then verifies exactly
print(res)
for row in res.table():
    print(f"  power {row['m']}: r >= {row['rate_lower']['lower']}")
bounds = lt.rate_bounds(T)
print(bounds, "| upper via", bounds.upper.method)
path = res.save("stretched_cw.json")
print("certificate:", path, "re-verified:", lt.verify(lt.Certificate.load(path)).ok)
```

Real output (2.0 s on an M-series Mac):

```text
Tensor(stretchedCW(3), shape=(8, 8, 8), nnz=24) flattening ranks (8, 8, 8) symmetric True
constant-sum levels found: [[0, 1, 1, 1, 2, 2, 2, 3], [3, 2, 2, 2, 1, 1, 1, 0]]
LaserResult(r(stretchedCW(3) (custom)) >= 1.273172003778009 assuming omega <= 9/4; source=search)
  power 1: r >= 1.265887848356240
  power 2: r >= 1.272529991292443
  power 4: r >= 1.273172003778009
  power 8: r >= 1.273151638252049
RateBounds(stretchedCW(3) (custom): 1.2731720038 <= r <= 1.3774437512 if omega = 9/4 exactly) | upper via quantum functional (optimised witness)
certificate: stretched_cw.json re-verified: True
```

The same from the command line, as JSON:

```sh
lasertensor rate W --level 16 --json
```

```json
{
  "verified": true,
  "status": "verified",
  "family": "W",
  "rho": "9/4",
  "level": 16,
  "mode": "full",
  "source": "bundled:w-rate-v1 (papers/01-w-rate/compute/legall/cw_certificates.json)",
  "assumptions": ["omega <= 9/4 (for the rate bound)"],
  "tensor": {"shape": [2, 2, 2], "nnz": 3, "sha256": "2b070ff70e6f4e8c"},
  "claim": "r(W) >= 0.427104823989094 assuming omega <= 9/4",
  "rate_lower": {"rational": "213552411994547/500000000000000", "float": 0.427104823989094},
  "log2_value_lower": {"rational": "15375773663607393/1000000000000000", "float": 15.375773663607394},
  "omega_upper_bound": null,
  "levels": ["... one entry per power, with log2 value, rate and penalty enclosures ..."],
  "ok": true
}
```
