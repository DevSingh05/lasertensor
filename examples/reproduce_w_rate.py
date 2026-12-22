"""Reproduce r(W) >= 0.427104823989094 (paper 1, Theorem 5.4) two ways.

1. Re-check the certificate shipped with paper 1 (tag w-rate-v1).
2. Search fresh witnesses from scratch and verify them.
"""

import time

import lasertensor as lt

for source in ("bundled", "search"):
    t = time.perf_counter()
    res = lt.laser_bound(lt.W(), omega="9/4", level=16, source=source)
    dt = time.perf_counter() - t
    print(f"[{source}, {dt:.2f}s] verified={res.verified}")
    print("  ", res.claim)
    for row in res.table():
        print(f"   W^{row['m']:<2}  log2 V >= {row['log2_value']['lower']:<20} r(W) >= {row['rate_lower']['lower']}")

# Without assuming omega = 9/4, only the 2024 bound omega < 2.371339:
res = lt.laser_bound(lt.W(), rho="2.371339", level=16)
print(res.claim)

# The sandwich around it:
b = lt.rate_bounds(lt.W())
print(b)
