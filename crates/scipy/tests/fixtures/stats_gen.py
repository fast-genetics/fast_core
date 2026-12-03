# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# Makes the answer key of crates/scipy: what scipy 1.15.0 (with numpy 2.4.3, Python 3.13, on
# Linux x86-64) returns for
#   scipy.stats.chi2.sf(x, df), chi2.isf(p, df), norm.sf(x), norm.isf(q), norm.pdf(x),
#   t.sf(x, df)
# on fixed inputs. Run it with the pinned original (numpy's AVX-512 code switched off, so that
# its exp is the C library's):
#
#   NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR" \
#     python stats_gen.py <output directory> [scale]
#
# It writes stats_<function>.tsv: on each line the arguments and the result, every double as
# C99 hexadecimal (Python's float.hex(): "0x1.8000000000000p+1", "-0x0.0p+0", "inf"); a NaN
# is "nan" when its bits are 0x7ff8000000000000, else "nan:" and its 64 bits in hexadecimal.
# The functions are called on whole arrays, as LDSC calls them. scale 1 (the default) gives
# the files kept in the repository; a larger scale gives more inputs from the same generators.
import struct
import sys

import numpy as np
import scipy
import scipy.stats as st

assert scipy.__version__ == "1.15.0", scipy.__version__
assert np.__version__ == "2.4.3", np.__version__

out = sys.argv[1] if len(sys.argv) > 1 else "."
scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
rng = np.random.default_rng(20261203)


def N(n):
    return int(np.ceil(n * scale))


def h(v):
    b = struct.unpack("<Q", struct.pack("<d", v))[0]
    if v != v:
        return "nan" if b == 0x7FF8000000000000 else "nan:%016x" % b
    return float(v).hex()


def emit(name, cols, res):
    cols = [np.asarray(c, dtype=np.float64) for c in cols]
    res = np.asarray(res, dtype=np.float64)
    lines = {}
    for i in range(len(res)):
        lines["\t".join([h(c[i]) for c in cols] + [h(res[i])])] = None
    with open(f"{out}/stats_{name}.tsv", "w", newline="\n") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"{name:10s} {len(lines):7d} lines, {int(np.isnan(res).sum())} NaN results")


def near(v, k=4):
    """Each value with its k neighbours on each side."""
    v = np.atleast_1d(np.asarray(v, dtype=np.float64))
    o = [v]
    up, dn = v.copy(), v.copy()
    for _ in range(k):
        up = np.nextafter(up, np.inf)
        dn = np.nextafter(dn, -np.inf)
        o += [up, dn]
    return np.concatenate(o)


def lu(n, lo, hi):
    return 10.0 ** rng.uniform(lo, hi, n)


TINY = 5e-324
MIN = 2.2250738585072014e-308
MAX = 1.7976931348623157e308
SPECIAL = np.array([np.nan, np.inf, -np.inf, 0.0, -0.0, TINY, -TINY, MIN, -MIN, MAX, -MAX, 1.0, -1.0,
                    0.5, -0.5, 2.0, 1e-300, 1e300, -1e300])
SUB = np.concatenate([TINY * np.arange(1, 33), 2.0 ** -np.arange(1022, 1075, dtype=np.float64),
                      lu(N(40), -323.3, -307.6)])

# chi2.sf with df = 1: x = z^2 of GWAS and every branch of igamc(0.5, x/2)
z = np.concatenate([np.linspace(0, 45, N(4000)), rng.uniform(0, 40, N(1500))])
x = np.concatenate([
    SPECIAL, SUB, -SUB[:10],
    np.logspace(-323, 5.5, N(4000)), np.logspace(-5, 3.5, N(3000)), z * z,
    rng.uniform(0, 60, N(1500)), lu(N(800), -320, 308), -lu(N(50), -300, 300),
    near([0.6, 1.0, 1.4, 2.2, 2 * np.exp(-0.8), 1e5, 1e10, 1e100], 8),
    np.linspace(1380, 1520, N(600)),  # the result underflows near x = 1490
    np.linspace(0, 3, N(600)),
])
emit("chi2_sf_df1", [x], st.chi2.sf(x, 1))

# chi2.sf with other df: every branch of igamc (series, continued fraction, asymptotic)
dfs = [1e-300, 1e-3, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 30.0, 39.0, 40.0, 41.0, 41.5, 100.0,
       399.0, 400.0, 401.0, 402.0, 1000.0, 1e4, 1e6, 1e10, np.inf, 0.0, -1.0, np.nan]
X, D = [], []
for df in dfs:
    c = df if np.isfinite(df) and df > 0 else 1.0
    s = np.sqrt(c)
    xs = np.concatenate([SPECIAL, np.logspace(-10, np.log10(max(20 * c, 1e3)), N(150)), near([c, 2.2, 1.0], 2),
                         np.abs(c + s * rng.uniform(-6, 6, N(100))),
                         np.abs(c * (1 + rng.uniform(-0.35, 0.35, N(50)))),
                         np.abs(c * (1 + 4.5 / np.sqrt(c / 2) * rng.uniform(-1.2, 1.2, N(50))))])
    X.append(xs)
    D.append(np.full(len(xs), df))
X, D = np.concatenate(X), np.concatenate(D)
emit("chi2_sf", [X, D], st.chi2.sf(X, D))

# chi2.isf with df = 1: p-values of GWAS, from 5e-324 to 1, and what is outside (0, 1]
zz = np.concatenate([np.linspace(0, 38, N(1500)), rng.uniform(0, 37, N(500))])
p = np.concatenate([
    SPECIAL, SUB, [1.0 + 2.0 ** -52, 1.5, 2.0, -TINY],
    np.logspace(-323.3, 0, N(5000)), lu(N(2500), -323.5, 0), rng.uniform(0, 1, N(2500)),
    1 - np.logspace(-16, -0.3, N(1500)), 1 - 2.0 ** -53 * np.arange(1, 65),
    near([0.1, 0.9, 0.5, 1e-5, 1 - 1e-5, 0.135335283236612691, 1 - 0.135335283236612691], 4),
    2 * st.norm.sf(zz), np.round(rng.uniform(0, 1, N(500)), 4), 10.0 ** -np.arange(0, 324, dtype=np.float64),
])
p = p[~((p > 1) & ~np.isinf(p) & (np.arange(len(p)) > 40))]  # values above 1 only from the list above
emit("chi2_isf_df1", [p], st.chi2.isf(p, 1))

# chi2.isf with other df
P, D = [], []
for df in [1e-300, 2e-10, 2e-5, 1e-3, 0.5, 1.5, 2.0, 3.0, 5.0, 10.0, 41.0, 100.0, 1000.0, 1e5, 1e7, np.inf, 0.0, -1.0,
           np.nan]:
    ps = np.concatenate([SPECIAL[:8], np.logspace(-300, 0, N(150)), rng.uniform(0, 1, N(80)),
                         1 - np.logspace(-15, -1, N(30)), near([0.1, 0.9], 2),
                         0.5 + rng.uniform(-1e-3, 1e-3, N(20)), 10.0 ** -rng.uniform(5, 12, N(20)),
                         10.0 ** -rng.uniform(0, 6, N(60))])
    P.append(ps)
    D.append(np.full(len(ps), df))
P, D = np.concatenate(P), np.concatenate(D)
emit("chi2_isf", [P, D], st.chi2.isf(P, D))

# norm.sf
x = np.concatenate([
    SPECIAL, SUB, -SUB, np.linspace(-40, 40, N(5000)), lu(N(1200), -320, 308), -lu(N(800), -320, 308),
    rng.uniform(-10, 10, N(2000)), rng.normal(0, 3, N(1000)),
    near(np.array([1, -1, 8, -8, 37.5193793471, -37.5193793471]) * np.sqrt(2), 6),
    np.linspace(36, 40, N(500)), -np.linspace(7, 9.5, N(300)),
])
emit("norm_sf", [x], st.norm.sf(x))

# norm.isf
q = np.concatenate([
    SPECIAL, SUB, [1.0 + 2.0 ** -52, 2.0, -TINY],
    np.logspace(-323.3, 0, N(6000)), lu(N(2000), -323.5, 0), rng.uniform(0, 1, N(2500)),
    1 - np.logspace(-16, -0.3, N(1000)), 1 - 2.0 ** -53 * np.arange(1, 65),
    near([0.5, 0.135335283236612691, 1 - 0.135335283236612691, np.exp(-32.0), 1 - np.exp(-32.0), 0.025, 0.975], 6),
    2 * st.norm.sf(zz),
])
emit("norm_isf", [q], st.norm.isf(q))

# norm.pdf
x = np.concatenate([
    SPECIAL, SUB, -SUB, np.linspace(-40, 40, N(6000)), lu(N(1000), -320, 308), -lu(N(500), -320, 308),
    rng.uniform(-40, 40, N(1500)), rng.normal(0, 3, N(1000)), np.linspace(37.5, 38.8, N(300)),
    -np.linspace(37.5, 38.8, N(100)), lu(N(300), 150, 160),
])
emit("norm_pdf", [x], st.norm.pdf(x))

# t.sf: LDSC's df (the number of jackknife blocks) and some others
X, D = [], []
main = [2.0, 3.0, 10.0, 50.0, 100.0, 199.0, 200.0, 201.0, 500.0, 1000.0, 5000.0]
other = list(rng.integers(2, 5001, N(15)).astype(float)) + [0.5, 1.0, 1.5, 2.5, 30.5, 79.0, 80.0, 81.0, 1e5, 1e7,
                                                            np.inf, 0.0, -1.0, np.nan]
for df in main + other:
    m = 1.0 if df in main else 0.12
    xs = np.concatenate([SPECIAL, np.linspace(0, 100, N(800 * m)), lu(N(150 * m), -12, 2), lu(N(100 * m), 2, 308),
                         rng.uniform(0, 10, N(200 * m)), -np.linspace(0, 50, N(60 * m)), near([1.0, 2.0], 2)])
    X.append(xs)
    D.append(np.full(len(xs), df))
X, D = np.concatenate(X), np.concatenate(D)
emit("t_sf", [X, D], st.t.sf(X, D))
