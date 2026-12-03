#!/usr/bin/env python3
"""Answer key of fast_pandas::display, from the pinned pandas (2.3.3, NumPy 2.4.3).
  python display_gen.py OUT_DIR
writes OUT_DIR/display_key.txt, one case after another:

  case KIND MAX_ROWS            KIND: frame_repr, to_string_noindex, to_string_index, series_repr
  name NAME                     (series_repr only; '-' for none)
  index L1 L2 ...               labels, each as the hexadecimal of its UTF-8 bytes
  col NAME DTYPE V1 V2 ...      DTYPE float (float.hex()), int, str (hex UTF-8), obj (f:HEX, i:INT, s:HEXSTR)
  text N                        then the N lines of the text pandas prints
Fields are separated by tabs. The options are those LDSC sets (display.max_rows MAX_ROWS,
max_columns 500, width 1000, float_format '{:.4f}'.format, max_colwidth 1000)."""
import sys, os
import numpy as np
import pandas as pd

pd.set_option('display.max_rows', 500)
pd.set_option('display.max_columns', 500)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.4f}'.format)
pd.set_option('max_colwidth', 1000)

rng = np.random.default_rng(20261204)
out = open(os.path.join(sys.argv[1], "display_key.txt"), "w")
sx = lambda s: s.encode().hex()


def name(lo=1, hi=24):
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-")
    n = int(rng.integers(lo, hi + 1))
    return "".join(rng.choice(alphabet, n))


def names(k, lo=1, hi=24):
    seen, res = set(), []
    while len(res) < k:
        s = name(lo, hi)
        if s not in seen: seen.add(s); res.append(s)
    return res


def floats(n, kind):
    if kind == "unit": return rng.uniform(0, 1, n)
    if kind == "normal": return rng.normal(size=n)
    if kind == "ld": return rng.uniform(-1, 6, n) * rng.choice([1, 1, 10, 100], n)
    if kind == "wide": return rng.normal(size=n) * 10.0 ** rng.uniform(-6, 9, n)
    if kind == "pos": return rng.uniform(0, 400, n)
    if kind == "nan":
        v = rng.normal(size=n); v[rng.random(n) < 0.2] = np.nan; return v
    if kind == "special":
        return rng.choice([np.nan, np.inf, -np.inf, -0.0, 0.0, 1e-9, -1e-9, 0.03125, -0.00005, 0.00015, 2.5e-5, 123456789.0, 1.23456789e15], n)
    raise ValueError(kind)


def col_fields(cname, values):
    if isinstance(values, pd.Series) or isinstance(values, np.ndarray):
        values = pd.Series(values)
    dt = values.dtype
    if dt.kind == "f":
        return ["col", sx(cname), "float"] + [float(v).hex() for v in values]
    if dt.kind == "i":
        return ["col", sx(cname), "int"] + [str(int(v)) for v in values]
    cells, all_str = [], True
    for v in values:
        if isinstance(v, str): cells.append("s:" + sx(v))
        elif isinstance(v, (int, np.integer)) and not isinstance(v, bool): cells.append(f"i:{int(v)}"); all_str = False
        else: cells.append("f:" + float(v).hex()); all_str = False
    if all_str: return ["col", sx(cname), "str"] + [c[2:] for c in cells]
    return ["col", sx(cname), "obj"] + cells


def emit(kind, max_rows, obj, text, sname=None):
    lines = text.split("\n")
    out.write("\t".join(["case", kind, str(max_rows)]) + "\n")
    if kind == "series_repr":
        out.write("name\t" + ("-" if sname is None else sx(sname)) + "\n")
        out.write("\t".join(["index"] + [sx(str(l)) for l in obj.index]) + "\n")
        out.write("\t".join(col_fields("", obj)) + "\n")
    else:
        out.write("\t".join(["index"] + [sx(str(l)) for l in obj.index]) + "\n")
        for c in obj.columns:
            out.write("\t".join(col_fields(c, obj[c])) + "\n")
    out.write(f"text\t{len(lines)}\n")
    for l in lines: out.write(l + "\n")


def frame_repr(df, max_rows=500):
    pd.set_option('display.max_rows', max_rows)
    emit("frame_repr", max_rows, df, str(df))
    pd.set_option('display.max_rows', 500)


def series_repr(s, max_rows=500):
    pd.set_option('display.max_rows', max_rows)
    emit("series_repr", max_rows, s, str(s), s.name)
    pd.set_option('display.max_rows', 500)


# describe() tables without their first row, and corr() matrices, as LDSC prints them
for k in [1, 2, 3, 5, 8, 13, 20, 40, 60, 80, 100, 120, 150]:
    for kind in ("ld", "unit", "nan", "wide"):
        if k > 40 and kind in ("unit", "wide"): continue
        cols = names(k, 1, 30 if k < 40 else 18)
        A = floats(400 * k, kind).reshape(400, k)
        df = pd.DataFrame(A, columns=cols)
        frame_repr(df.describe().iloc[1:, :], 200)
        if k <= 60:
            with np.errstate(all="ignore"):
                frame_repr(df.corr(), 200)
# names of very different lengths, a long name that alone fills a line, special values
for k in [3, 7, 30]:
    cols = names(k, 1, 4) + names(2, 60, 120)
    df = pd.DataFrame(floats(6 * (k + 2), "special").reshape(6, k + 2), columns=cols, index=names(6, 1, 15))
    frame_repr(df)
df = pd.DataFrame(floats(3 * 2, "pos").reshape(3, 2), columns=[name(990, 990), "a"], index=["x", "y", "z"])
frame_repr(df)
# rows beyond max_rows (cut to 5 + 5), columns beyond max_columns (cut to 250 + 250)
for n, mr in [(199, 200), (200, 200), (201, 200), (500, 500), (501, 500), (777, 200)]:
    for k in (1, 4):
        df = pd.DataFrame(floats(n * k, "ld").reshape(n, k), columns=names(k), index=names(n, 1, 12))
        frame_repr(df, mr)
for k in (500, 501, 520):
    df = pd.DataFrame(rng.integers(0, 64, (3, k)) / 8.0, columns=[f"c{j}" for j in range(k)], index=["a", "bb", "ccc"])
    frame_repr(df)
df = pd.DataFrame(rng.integers(0, 10, (205, 502)), columns=[f"L{j}" for j in range(502)], index=[f"r{i}" for i in range(205)])
frame_repr(df, 200)
# int, str and mixed columns in a frame
idx = names(6)
df = pd.DataFrame({"n": rng.integers(-5, 1000, 6), "x": floats(6, "normal"), "s": names(6), "big": rng.integers(-10**12, 10**12, 6), "o": [1.5, "NA", np.nan, 2, "x", -0.25]}, index=idx)
frame_repr(df)
emit("to_string_index", 0, df, df.to_string())
emit("to_string_noindex", 0, df, df.to_string(header=True, index=False))
for k in (1, 3, 40):
    df = pd.DataFrame(rng.integers(0, 2000, (12, k)), columns=names(k))
    df.index = names(12)
    frame_repr(df)

# Series: column sums of an annotation matrix (float, int), describe() of row sums
for n in [1, 2, 5, 12, 50, 199, 200, 201, 500, 501, 1000]:
    for kind in ("pos", "int", "nan", "wide"):
        if n > 200 and kind == "wide": continue
        idx = names(n, 1, 40 if n < 100 else 12)
        s = pd.Series(rng.integers(0, 5000, n), index=idx) if kind == "int" else pd.Series(floats(n, kind), index=idx)
        series_repr(s, 200 if n % 2 else 500)
for n in [1, 3, 64, 373, 5000]:
    x = pd.DataFrame(rng.integers(0, 2, (n, 4)).astype(float), columns=list("abcd"))
    x.iloc[:, 3] = rng.uniform(0, 2, n)
    series_repr(x.sum(axis=1).describe(), 200)
    xi = pd.DataFrame(rng.integers(0, 3, (n, 4)), columns=list("abcd"))
    series_repr(xi.sum(axis=1).describe(), 200)
    series_repr(xi.sum(axis=0), 200)
s = pd.Series([1.0, -2.5, np.nan, np.inf, -np.inf, -0.0, 1e-7, 1e12], index=["a", "b\tc", "d\ne", "  lead", "é", "x" * 50, "y", "z"], name="named")
series_repr(s)
series_repr(pd.Series([3, -4, 5], index=["p", "q", "r"], name="k"))

# the summary table of genetic correlations (_get_rg_table): to_string(header=True, index=False)
def rg_table(m, na_rows, liab):
    paths = ["data/" + name(3, 20) + ".sumstats.gz" for _ in range(m + 1)]
    x = pd.DataFrame()
    x["p1"] = [paths[0] for _ in range(m)]
    x["p2"] = paths[1:]
    def col(f):
        res = []
        for i in range(m):
            if i in na_rows: res.append("NA")
            else: res.append(f())
        return res
    pyf = lambda: float(rng.normal())
    npf = lambda: np.float64(rng.normal() * 10.0 ** rng.integers(-5, 3))
    x["rg"] = col(pyf)
    x["se"] = col(lambda: float(abs(rng.normal()) / 5))
    x["z"] = col(npf)
    x["p"] = col(lambda: np.float64(rng.choice([rng.uniform(), 1e-30, 0.0])))
    if liab:
        x["h2_liab"] = [npf() for _ in range(m)]
        x["h2_liab_se"] = [npf() for _ in range(m)]
    else:
        x["h2_obs"] = [npf() for _ in range(m)]
        x["h2_obs_se"] = [abs(npf()) for _ in range(m)]
    x["h2_int"] = [np.float64(1 + rng.normal() / 10) if rng.random() < 0.7 else 1.0 for _ in range(m)]
    x["h2_int_se"] = [np.float64(abs(rng.normal()) / 10) if rng.random() < 0.7 else "NA" for _ in range(m)]
    x["gcov_int"] = [np.float64(rng.normal() / 10) for _ in range(m)]
    x["gcov_int_se"] = [np.float64(abs(rng.normal()) / 10) for _ in range(m)]
    emit("to_string_noindex", 0, x, x.to_string(header=True, index=False))


for m, na_rows, liab in [(1, set(), False), (1, {0}, False), (4, {2}, False), (4, set(), True), (12, {0, 5, 11}, False), (30, set(range(0, 30, 4)), True)]:
    rg_table(m, na_rows, liab)
out.close()
