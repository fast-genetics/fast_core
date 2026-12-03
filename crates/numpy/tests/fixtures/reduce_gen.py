#!/usr/bin/env python3
"""Answer key of fast_numpy::reduce and ::stats, from the pinned NumPy (2.4.3, reference BLAS).
  python reduce_gen.py OUT.tsv
One case per line: name, the shape, the input and the outputs, every double in C99 hexadecimal.
The inputs are stored in full: the cases are small."""
import sys
import numpy as np
rng = np.random.default_rng(20261203)
hx = lambda a: " ".join(float(v).hex() for v in np.asarray(a, dtype=float).ravel())
out = open(sys.argv[1], "w")
def emit(name, *fields): out.write(name + "\t" + "\t".join(str(f) for f in fields) + "\n")
def values(n, kind):
    if kind == "normal": return rng.normal(size=n)
    if kind == "wide": return rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n)
    if kind == "positive": return rng.uniform(0, 5, n)
    if kind == "geno": return rng.choice([0.0, 1.0, 2.0, 0.731], n)
    if kind == "cancel": v = rng.normal(size=n) * 1e10; v[n // 2:] = -v[: n - n // 2][::-1] + rng.normal(size=n - n // 2); return v
for kind in ("normal", "wide", "positive", "geno", "cancel"):
    for n in list(range(1, 40)) + [63, 64, 65, 127, 128, 129, 130, 136, 255, 256, 257, 300, 511, 513, 1000, 1024, 1025, 2047, 4099, 10007]:
        if n > 600 and kind not in ("wide", "geno"): continue
        a = values(n, kind)
        emit("vec", kind, n, hx(a), np.sum(a).hex(), np.mean(a).hex(), np.var(a).hex() if n > 0 else "nan", np.std(a).hex(), (np.var(a, ddof=1).hex() if n > 1 else "nan"), float(np.median(a)).hex(), float(np.dot(a, a[::-1].copy())).hex())
for a in ([-0.0], [-0.0, -0.0], [0.0, -0.0], [float("nan"), 1.0], [float("inf"), 1.0, 2.0], [float("inf"), float("-inf")], [1.0, 2.0, 3.0, 4.0], [3.0, 1.0], [5e-324, 5e-324], [1.7e308, 1.7e308]):
    with np.errstate(all="ignore"):
        a = np.array(a); n = len(a)
        emit("vec", "special", n, hx(a), np.sum(a).hex(), np.mean(a).hex(), np.var(a).hex(), np.std(a).hex(), (np.var(a, ddof=1).hex() if n > 1 else "nan"), float(np.median(a)).hex(), float(np.dot(a, a[::-1].copy())).hex())
for kind in ("normal", "wide", "positive"):
    for rows, cols in [(1, 1), (1, 5), (5, 1), (2, 2), (7, 3), (200, 2), (37, 9), (300, 1), (129, 130), (20, 4), (1000, 3), (50, 1), (200, 1), (201, 1), (1000, 1), (9, 1), (200, 5), (38, 2)]:
        if rows * cols > 2000 and kind != "wide": continue
        A = values(rows * cols, kind).reshape(rows, cols)
        emit("mat", kind, rows, cols, hx(A), hx(np.sum(A, axis=0)), hx(np.sum(A, axis=1)), np.sum(A).hex(), hx(np.mean(A, axis=0)),
             hx(np.atleast_2d(np.cov(A.T, ddof=1))) if rows > 1 else "", hx(np.atleast_2d(np.cov(A.T, ddof=1) / rows)) if rows > 1 else "")
for start, stop, num in [(0, 944, 201), (0, 1049, 38), (0, 7, 8), (0, 1, 2), (0, 1217311, 201), (0, 10, 4), (0, 123457, 5001), (0, 5, 6), (3, 3, 4), (0, 0, 3), (0, 99, 100), (0, 1000003, 201)]:
    y = np.linspace(start, stop, num); emit("linspace", start, stop, num, hx(y), " ".join(str(int(v)) for v in np.floor(y).astype(int)))
out.close()
