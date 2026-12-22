"""Rank standard tensor families by their certified matrix-multiplication rate at omega = 9/4."""

import lasertensor as lt


def main() -> None:
    tensors = (
        [lt.CW(q) for q in range(1, 7)]
        + [lt.cw(q) for q in range(2, 7)]
        + [lt.truncated_polynomial(k) for k in range(3, 7)]
        + [lt.null_algebra(q) for q in (2, 3, 4, 8)]
    )

    rows = lt.sweep(tensors, method="rates", omega="9/4", workers=4)
    print(f"{'tensor':<12} {'lower':>12} {'upper':>12} {'gap':>10}  lower method")
    for r in rows:
        print(f"{r['tensor']:<12} {r['rate_lower']:>12.8f} {r['rate_upper']:>12.8f} {r['gap']:>10.6f}  {r['lower_method']}")

    # Per bit of local dimension: which family converts best per log2(dimension)?
    best = rows[0]
    print("\nhighest certified rate:", best["tensor"], best["rate_lower"])


if __name__ == "__main__":  # needed for workers > 1 (process pool)
    main()
