"""Try a tensor nobody has catalogued: a 'stretched' Coppersmith-Winograd tensor with four levels.

Basis on each leg: e0 (level 0) | a_1..a_q (level 1) | b_1..b_q (level 2) | e* (level 3).
Terms: e0 a_i b_i and permutations (pairings across levels 1 and 2), e0 e0 e* and
permutations, and a_i a_i a_i (an all-level-1 block). Every block has level total 3.
"""

from itertools import permutations

import lasertensor as lt

q = 3
e0, star = 0, 2 * q + 1
a = list(range(1, q + 1))
b = list(range(q + 1, 2 * q + 1))
terms = set()
for i in range(q):
    terms |= set(permutations((e0, a[i], b[i])))
    terms.add((a[i], a[i], a[i]))
terms |= set(permutations((e0, e0, star)))
T = lt.Tensor.from_support(sorted(terms), (2 * q + 2,) * 3, name=f"stretchedCW({q})")

print(T, "flattening ranks", T.flattening_ranks(), "symmetric", T.is_symmetric())
decs = lt.find_level_decompositions(T)
print("constant-sum levels found:", [d.levels[0] for d in decs][:3])

res = lt.laser_bound(T, omega="9/4", level=8)         # searches, then verifies exactly
print(res)
for row in res.table():
    print(f"  power {row['m']}: r >= {row['rate_lower']['lower']}")

bounds = lt.rate_bounds(T)                             # adds support/quantum upper bounds
print(bounds, "| upper via", bounds.upper.method)

path = res.save("stretched_cw.json")                   # the certificate, re-checkable by anyone
print("certificate:", path, "re-verified:", lt.verify(lt.Certificate.load(path)).ok)
