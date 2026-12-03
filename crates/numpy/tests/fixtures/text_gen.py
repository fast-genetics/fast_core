#!/usr/bin/env python3
"""Answer key of fast_numpy::text, from Python 3.13 and the pinned NumPy 2.4.3.
  python text_gen.py OUTDIR
text_scalars.tsv: x in hexadecimal, repr(x), '%.3f', '%.4f', '%.6f', '%.18e', '%.2e', numpy round to 2 and 3
                  digits and Python's round to 3 (in hexadecimal), and str(np.matrix(x)) at precision 4.
text_arrays.txt:  per case a line "shape R C", a line with the values in hexadecimal, a line with the number
                  of lines of the text, and the text of str(np.matrix(a)) at precision 4, linewidth 1000."""
import os, sys
import numpy as np
out = sys.argv[1]
rng = np.random.default_rng(20261204)
np.set_printoptions(linewidth=1000); np.set_printoptions(precision=4)
xs = [0.0, -0.0, 1.0, -1.0, 0.5, 0.1, 0.25, 0.125, 0.0625, 2.5, 3.5, 1e-4, 9.99995e-5, 0.00010000001, 1e-5, 1e8, 99999999.0, 1e16, 1e15, 9999999999999998.0, 1e22, 1e23, 5e-324, 1.7976931348623157e308,
      0.99995, 0.999949999, 0.99996, 1.00005, 0.00015, 0.00025, 0.00035, 1.23456789, 123456.789, 1234567.891, 0.4285, 0.111, 6.9285e-05, 694.0, 0.4549, 1000.0, 1000.5, 999.99995, 2.675, 1.005, 0.045, 1.0005, 2.0005,
      float("inf"), float("-inf"), float("nan"), 1e-7, 1.5e-7, 123456789.0, 1234.5, 0.3, 2 / 3, 1 / 3, 1e-310, 4.35, 0.285, 1.115, 8.345, 0.5005, 1.2345e-5, 1.23455e-5, 9.99995e7, 99999.99995]
xs += list(rng.normal(size=3000)); xs += list(rng.normal(size=3000) * 10.0 ** rng.uniform(-12, 12, 3000)); xs += list(np.round(rng.normal(size=1500) * 10.0 ** rng.integers(-6, 6, 1500), 4))
xs += list(rng.integers(-100000, 100000, 500).astype(float)); xs += list(rng.integers(0, 20000, 1500) / 10000.0 + 0.00005); xs += list(rng.uniform(0, 1, 1500)); xs += list(10.0 ** rng.uniform(-320, 308, 500))
with open(os.path.join(out, "text_scalars.tsv"), "w") as f:
    for x in xs:
        x = float(x)
        with np.errstate(all="ignore"):
            r2, r3 = float(round(np.float64(x), 2)), float(round(np.float64(x), 3))
        p3 = round(x, 3) if np.isfinite(x) else x
        f.write("\t".join([x.hex(), repr(x), "%.3f" % x, "%.4f" % x, "%.6f" % x, "%.18e" % x, "%.2e" % x, r2.hex(), r3.hex(), float(p3).hex(), str(np.matrix(x)), str(np.float64(x))]) + "\n")
def arrays():
    for _ in range(400):
        r, c = int(rng.integers(1, 4)), int(rng.integers(1, 9))
        kind = rng.integers(0, 8)
        if kind == 0: a = rng.normal(size=(r, c))
        elif kind == 1: a = rng.normal(size=(r, c)) * 10.0 ** rng.uniform(-6, 6, (r, c))
        elif kind == 2: a = np.round(rng.uniform(0, 1, (r, c)), int(rng.integers(0, 6)))
        elif kind == 3: a = rng.integers(-50, 50, (r, c)).astype(float)
        elif kind == 4: a = rng.normal(size=(r, c)) * 1e-5
        elif kind == 5: a = rng.normal(size=(r, c)) * 10.0 ** rng.integers(6, 12)
        elif kind == 6: a = rng.uniform(0.001, 0.9, (r, c)); a.flat[0] = [np.nan, np.inf, -np.inf, 0.0][int(rng.integers(0, 4))]
        else: a = rng.uniform(1, 1000, (r, c)) * rng.choice([-1.0, 1.0], (r, c))
        yield a
    for c in (97, 98, 120, 200, 331):                        # rows longer than the line: wrapped
        yield rng.uniform(0, 1, (1, c)); yield rng.normal(size=(1, c)) * 1e-6; yield rng.normal(size=(2, c)) * 30
    yield np.array([[1.0, 1e-300]]); yield np.array([[1e100, 1.0]]); yield np.array([[1e-100]]); yield np.array([[1e100, 1e-100]]); yield np.array([[np.nan, np.nan]]); yield np.array([[np.inf]]); yield np.array([[-np.inf, 1.5]])
    yield np.array([[0.0, 0.0]]); yield np.array([[-0.0]]); yield np.array([[1.0, -1.0]]); yield np.array([[0.99996, 0.5]]); yield np.array([[123456.7891, 123.4]]); yield np.array([[0.00012345, 0.1]])
with open(os.path.join(out, "text_arrays.txt"), "w") as f:
    for a in arrays():
        t = str(np.matrix(a)).split("\n")
        f.write(f"shape {a.shape[0]} {a.shape[1]}\n" + " ".join(float(v).hex() for v in a.ravel()) + f"\n{len(t)}\n" + "\n".join(t) + "\n")
