#!/usr/bin/env python3
"""Answer key of fast_pandas::stats, from the pinned pandas (2.3.3, NumPy 2.4.3, no bottleneck).
  python stats_gen.py OUT_DIR
writes OUT_DIR/stats_key.tsv: one case per line, tab-separated, every double as float.hex().

  ser   KIND N | values | sum mean var std min max median count | q:quantile(q) ... | describe (8)
  iser  KIND N | values (int) | sum(int) mean var std min max median | quantile(0.9) | describe (8)
  frame KIND LAYOUT N K | values row-major | sum(axis=0) | sum(axis=1) | var() | corr() row-major
  iframe N K | values (int) row-major | sum(axis=0) | sum(axis=1) | sum(axis=1).describe()
  sort  KIND N | values | order of DataFrame.sort_values(by=col)
LAYOUT is how the frame was made: 'rows' = pd.DataFrame(C-ordered 2-D ndarray, columns=...),
'columns' = pd.DataFrame(dict of 1-D arrays) (as read_csv makes them), 'concat' = pd.concat of
two such frames along the rows (var() only is compared for it, as in LDSC)."""
import sys, os
import numpy as np
import pandas as pd
import warnings
warnings.simplefilter("ignore", RuntimeWarning)

rng = np.random.default_rng(20261203)
out = open(os.path.join(sys.argv[1], "stats_key.tsv"), "w")
hx = lambda a: " ".join(float(v).hex() for v in np.asarray(a, dtype=float).ravel())
ix = lambda a: " ".join(str(int(v)) for v in np.asarray(a).ravel())
QS = [0.9, 0.25, 0.5, 0.75, 0.1, 0.33, 0.999, 0.0, 1.0, 0.05]


def emit(*fields):
    out.write("\t".join(str(f) for f in fields) + "\n")


def values(n, kind):
    if kind == "normal": return rng.normal(size=n)
    if kind == "wide": return rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n)
    if kind == "positive": return rng.uniform(0, 5, n)
    if kind == "negative": return -rng.uniform(0, 5, n)
    if kind == "geno": return rng.choice([0.0, 1.0, 2.0, 0.731, -0.5], n)
    if kind == "const": return np.full(n, 0.1)
    if kind == "big": return rng.normal(size=n) * 1e6 + 3e7
    if kind == "nan":
        v = rng.normal(size=n); v[rng.random(n) < 0.15] = np.nan; return v
    if kind == "nanends":
        v = rng.uniform(-1, 3, n); v[0] = np.nan; v[-1] = np.nan; return v
    if kind == "nanwide":
        v = rng.normal(size=n) * 10.0 ** rng.uniform(-8, 8, n); v[rng.random(n) < 0.3] = np.nan; return v
    if kind == "allnan": return np.full(n, np.nan)
    if kind == "ties": return rng.integers(0, 5, n) * 0.25
    raise ValueError(kind)


def ser_case(kind, a):
    s = pd.Series(a)
    stats = [s.sum(), s.mean(), s.var(), s.std(), s.min(), s.max(), s.median()]
    qs = " ".join(f"{q!r}:{float(s.quantile(q)).hex()}" for q in QS)
    d = s.describe()
    emit("ser", kind, len(a), hx(a), hx(stats) + " " + str(int(s.count())), qs, hx(d.to_numpy()))


LENGTHS = list(range(1, 40)) + [63, 64, 65, 127, 128, 129, 130, 136, 255, 256, 257, 300, 511, 513, 1000, 1025, 4099]
for kind in ("normal", "wide", "positive", "negative", "geno", "const", "big", "nan", "nanends", "nanwide", "allnan", "ties"):
    for n in LENGTHS:
        if n > 600 and kind not in ("wide", "nan", "nanwide", "geno"): continue
        if n > 2000 and kind not in ("wide", "nan"): continue
        ser_case(kind, values(n, kind))
with np.errstate(all="ignore"):
    for a in ([-0.0], [-0.0, -0.0], [0.0, -0.0], [-0.0, 0.0], [np.nan, -0.0], [np.inf, 1.0, 2.0], [np.inf, -np.inf], [1.0, np.inf],
              [-np.inf, 1.0, 2.0, 3.0], [5e-324, 5e-324], [1.7e308, 1.7e308], [1e300, -1e300, 1.0], [np.nan], [np.nan, np.nan, 1.0]):
        ser_case("special", np.array(a))

# integer series (sums of 0/1 annotations, counts)
for kind in ("small", "wide"):
    for n in [1, 2, 3, 7, 8, 9, 16, 100, 129, 1000, 5000]:
        a = rng.integers(0, 6, n) if kind == "small" else rng.integers(-10**9, 10**9, n)
        s = pd.Series(a.astype(np.int64))
        stats = [s.mean(), s.var(), s.std(), s.min(), s.max(), s.median()]
        emit("iser", kind, n, ix(a), str(int(s.sum())) + " " + hx(stats), float(s.quantile(0.9)).hex(), hx(s.describe().to_numpy()))


def frame_case(kind, layout, n, k, nan_frac=0.0):
    A = values(n * k, kind).reshape(n, k)
    if nan_frac:
        A[rng.random((n, k)) < nan_frac] = np.nan
    cols = [f"c{j}" for j in range(k)]
    if layout == "rows":
        df = pd.DataFrame(A, columns=cols)
    elif layout == "columns":
        df = pd.DataFrame({c: A[:, j].copy() for j, c in enumerate(cols)})
    else:
        h = n // 2
        df = pd.concat([pd.DataFrame({c: A[:h, j].copy() for j, c in enumerate(cols)}),
                        pd.DataFrame({c: A[h:, j].copy() for j, c in enumerate(cols)})])
    # DataFrame.describe() is Series.describe() of each column (checked here, bit for bit)
    d = df.describe().to_numpy()
    for j, c in enumerate(cols):
        assert np.array_equal(d[:, j].view(np.int64), df[c].describe().to_numpy().view(np.int64)) or \
            np.array_equal(d[:, j], df[c].describe().to_numpy(), equal_nan=True), (kind, layout, n, k)
    # corr() does not depend on the layout; it is kept for frames that are not too wide
    corr = "-"
    if layout == "columns" and k <= 40:
        with np.errstate(all="ignore"):
            corr = hx(df.corr().to_numpy())
    emit("frame", kind + (f"+nan{nan_frac}" if nan_frac else ""), layout, n, k, hx(A), hx(df.sum(axis=0)), hx(df.sum(axis=1)), hx(df.var()), corr)


for layout in ("rows", "columns", "concat"):
    for kind in ("normal", "wide", "positive", "geno", "big"):
        for n, k in [(1, 1), (2, 3), (5, 1), (9, 2), (20, 4), (37, 9), (129, 3), (300, 12), (10, 130), (3, 300), (2000, 2), (60, 15), (513, 1)]:
            if n * k > 1000 and kind != "wide": continue
            if layout == "concat" and n * k > 1000: continue
            frame_case(kind, layout, n, k)
    for n, k in [(9, 2), (37, 9), (300, 6), (20, 60), (1000, 2)]:
        frame_case("wide", layout, n, k, nan_frac=0.1)
    for n, k in [(37, 9), (200, 5)]:
        frame_case("geno", layout, n, k, nan_frac=0.02)
# constant columns and columns of zeros (corr NaN), as in an annotation matrix with a base column
for layout in ("rows", "columns"):
    for n, k in [(10, 3), (373, 4), (200, 20)]:
        A = rng.choice([0.0, 1.0], (n, k)); A[:, 0] = 1.0; A[:, -1] = 0.0
        A[:, 1] = rng.uniform(0, 3, n)
        cols = [f"a{j}" for j in range(k)]
        df = pd.DataFrame(A, columns=cols) if layout == "rows" else pd.DataFrame({c: A[:, j].copy() for j, c in enumerate(cols)})
        with np.errstate(all="ignore"):
            emit("frame", "annot", layout, n, k, hx(A), hx(df.sum(axis=0)), hx(df.sum(axis=1)), hx(df.var()), hx(df.corr().to_numpy()))

for n, k in [(1, 1), (5, 3), (373, 12), (1000, 40), (50, 300)]:
    A = rng.integers(0, 2, (n, k)).astype(np.int64)
    df = pd.DataFrame(A, columns=[f"b{j}" for j in range(k)])
    rs = df.sum(axis=1)
    emit("iframe", n, k, ix(A), ix(df.sum(axis=0)), ix(rs), hx(rs.describe().to_numpy()))

# sort_values: distinct values, ties, NaN; the order of rows
for kind in ("normal", "nan", "ties"):
    for n in [1, 2, 3, 5, 8, 16, 17, 33, 64, 100, 255, 256, 257, 300, 1000, 3000]:
        a = values(n, kind)
        if kind == "ties" and n > 4:
            a[rng.random(n) < 0.1] = np.nan
        df = pd.DataFrame({"p": a, "i": np.arange(n)})
        emit("sort", kind, n, hx(a), ix(df.sort_values(by="p")["i"].to_numpy()))
# many equal values (p-values of 0 and 1 among others): the partitions of NumPy's quicksort,
# and its fall-back to std::sort when the partitions make no progress
for n in [129, 257, 500, 777, 1024, 2000, 4097, 10000]:
    for kind in (("two",) if n > 5000 else ("two", "zeros", "few")):
        if kind == "two": a = rng.integers(0, 2, n).astype(float)
        elif kind == "zeros": a = np.where(rng.random(n) < 0.3, 0.0, np.where(rng.random(n) < 0.1, 1.0, rng.integers(1, 1024, n) / 1024.0))
        else: a = rng.integers(0, 7, n) / 8.0
        df = pd.DataFrame({"p": a, "i": np.arange(n)})
        emit("sort", kind, n, hx(a), ix(df.sort_values(by="p")["i"].to_numpy()))
for a in ([1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 1.0], list(range(300)), list(range(300, 0, -1)), [0.0] * 20 + [1.0] * 20):
    a = np.array(a, dtype=float); n = len(a)
    df = pd.DataFrame({"p": a, "i": np.arange(n)})
    emit("sort", "special", n, hx(a), ix(df.sort_values(by="p")["i"].to_numpy()))
out.close()
