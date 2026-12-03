#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
"""The answer key of crates/numpy (`fast_numpy::linalg`): numpy.linalg.lstsq (rcond=None),
numpy.linalg.solve, numpy.linalg.svd(compute_uv=False) and numpy.linalg.cond as numpy 2.4.3
computes them when linked to the reference (netlib) BLAS and LAPACK 3.11.0 on Linux x86-64.

    python linalg_gen.py OUTDIR      (writes OUTDIR/linalg_numpy.tsv)

Every input is made from a recipe (a line of text) by a generator that the test
(tests/linalg.rs) repeats bit for bit: a counter-based splitmix64 stream and elementwise
operations that IEEE arithmetic rounds the same way everywhere, so that large matrices need not
be stored. Every output double is written as C99 hexadecimal (float.hex()).

A recipe is `M N BASE MOD...` (tokens separated by spaces); columns and rows count from 0:
  BASE  rand:S       a[i,j] = 2 u(S, i + j*M) - 1, where u(S, k) = (splitmix64 >> 11) 2^-53
        pos:S        a[i,j] = 1 + 99 u(S, i + j*M)
        int:S:K      a[i,j] = floor(u(S, i + j*M) (2K + 1)) - K
        xtx:S:M0     X = rand:S of M0 x N, a = X'X summed over the rows of X in order (M = N)
        hex:H,H,...  the elements by columns
  MOD   ones:j       column j = 1
        zero:j       column j = 0
        dup:j:k      column j = column k
        coll:j:k:D:S column j = column k + D (2 u(S, i) - 1)
        scale:j:V    column j = V * column j (V a decimal number)
        wrow:S       row i = (0.5 + u(S, i)) * row i
        adddiag:V    a[i,i] = a[i,i] + V
A right-hand side is a recipe with N = 1.
"""
import sys, os
import numpy as np

assert np.__version__ == "2.4.3", np.__version__

GOLD = np.uint64(0x9E3779B97F4A7C15)
M1 = np.uint64(0xBF58476D1CE4E5B9)
M2 = np.uint64(0x94D049BB133111EB)


def u01(seed, k):
    """u(S, k) for an array of counters k (uint64)."""
    z = (np.uint64(seed) << np.uint64(40)) + k.astype(np.uint64) + GOLD
    z = (z ^ (z >> np.uint64(30))) * M1
    z = (z ^ (z >> np.uint64(27))) * M2
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -53


def make(recipe):
    tok = recipe.split()
    m, n = int(tok[0]), int(tok[1])
    base = tok[2].split(":")
    k = np.arange(m * n, dtype=np.uint64)
    if base[0] == "rand":
        a = (2.0 * u01(int(base[1]), k) - 1.0).reshape(n, m).T
    elif base[0] == "pos":
        a = (1.0 + 99.0 * u01(int(base[1]), k)).reshape(n, m).T
    elif base[0] == "int":
        kk = int(base[2])
        a = (np.floor(u01(int(base[1]), k) * float(2 * kk + 1)) - float(kk)).reshape(n, m).T
    elif base[0] == "xtx":
        m0 = int(base[2])
        x = (2.0 * u01(int(base[1]), np.arange(m0 * n, dtype=np.uint64)) - 1.0).reshape(n, m0).T
        a = np.zeros((n, n))
        for i in range(m0):
            a = a + np.multiply.outer(x[i], x[i])
        assert m == n
    elif base[0] == "hex":
        a = np.array([float.fromhex(h) for h in base[1].split(",")]).reshape(n, m).T
    else:
        raise ValueError(recipe)
    a = np.array(a, order="C", copy=True)
    for t in tok[3:]:
        p = t.split(":")
        if p[0] == "ones":
            a[:, int(p[1])] = 1.0
        elif p[0] == "zero":
            a[:, int(p[1])] = 0.0
        elif p[0] == "dup":
            a[:, int(p[1])] = a[:, int(p[2])]
        elif p[0] == "coll":
            d = float(p[3])
            a[:, int(p[1])] = a[:, int(p[2])] + d * (2.0 * u01(int(p[4]), np.arange(m, dtype=np.uint64)) - 1.0)
        elif p[0] == "scale":
            a[:, int(p[1])] = float(p[2]) * a[:, int(p[1])]
        elif p[0] == "wrow":
            w = 0.5 + u01(int(p[1]), np.arange(m, dtype=np.uint64))
            a = w[:, None] * a
        elif p[0] == "adddiag":
            for i in range(min(m, n)):
                a[i, i] = a[i, i] + float(p[1])
        else:
            raise ValueError(recipe)
    return a


def hx(v):
    return ",".join(float(x).hex() for x in np.ravel(v))


def lstsq_mnthr(n):
    # ILAENV(6, 'DGELSD'): INT(REAL(MIN(M,N)) * 1.6E0) in single precision
    return int(np.float32(n) * np.float32(1.6))


lines = []
seed = [1000]


def nxt():
    seed[0] += 1
    return seed[0]


def lstsq_case(ra, rb, col=False):
    a = make(ra)
    b = make(rb)[:, 0]
    bb = b[:, None] if col else b
    x, res, rank, s = np.linalg.lstsq(a, bb, rcond=None)
    tag = "lstsq_col" if col else "lstsq"
    lines.append("\t".join([tag, ra, rb, "x=" + hx(x), "resid=" + hx(res), "rank=%d" % rank, "s=" + hx(s)]))


def svd_case(ra):
    a = make(ra)
    s = np.linalg.svd(a, compute_uv=False)
    c = np.linalg.cond(a)
    lines.append("\t".join(["svd", ra, "s=" + hx(s), "cond=" + float(c).hex()]))


def solve_case(ra, rb):
    a = make(ra)
    b = make(rb)[:, 0]
    try:
        x = np.linalg.solve(a, b)
        out = "x=" + hx(x)
    except np.linalg.LinAlgError as e:
        out = "err=" + str(e)
    lines.append("\t".join(["solve", ra, rb, out]))


# ---- lstsq and svd: every n, m from n upwards (around the crossovers of dgelsd and dgesdd)
NS = [1, 2, 3, 5, 10, 24, 25, 26, 40, 100]
for n in NS:
    mn = lstsq_mnthr(n)
    ms = sorted(set([n, n + 1, max(n, mn - 1), max(n, mn), mn + 1, (n * 11) // 6, (n * 11) // 6 + 1, 3 * n + 7, 500]))
    ms = [m for m in ms if m >= n]
    big = [20000] if n <= 40 else [10000]
    for m in ms + big:
        kinds = ["rand", "ill8", "ill14", "dup", "zero", "scales", "ldsc"]
        if m == big[0]:
            kinds = ["rand", "ill14", "dup", "ldsc"] if n >= 40 else kinds
        for kind in kinds:
            s1, s2 = nxt(), nxt()
            mods = []
            base = "rand:%d" % s1
            if kind == "ill8" and n >= 2:
                mods = ["coll:%d:0:1e-8:%d" % (n - 1, s2)]
            elif kind == "ill14" and n >= 2:
                mods = ["coll:%d:0:1e-14:%d" % (n - 1, s2)]
            elif kind == "dup" and n >= 2:
                mods = ["dup:%d:0" % (n - 1)]
            elif kind == "zero":
                mods = ["zero:%d" % (n // 2)]
            elif kind == "scales":
                sc = ["1e-8", "1e-4", "1", "1e4", "1e8"]
                mods = ["scale:%d:%s" % (j, sc[j % 5]) for j in range(n)]
            elif kind == "ldsc":
                # LD-score-like positive regressors and an intercept, every row weighted
                base = "pos:%d" % s1
                mods = (["ones:%d" % (n - 1)] if n >= 2 else []) + ["wrow:%d" % s2]
            elif kind != "rand":
                continue
            ra = " ".join(["%d %d" % (m, n), base] + mods)
            rb = "%d 1 rand:%d" % (m, nxt()) if kind != "ldsc" else "%d 1 pos:%d wrow:%d" % (m, nxt(), s2)
            lstsq_case(ra, rb)
            svd_case(ra)
# one right-hand side given as an (m, 1) matrix; a zero right-hand side; a zero matrix
lstsq_case("50 3 rand:7", "50 1 rand:8", col=True)
lstsq_case("50 3 rand:7", "50 1 rand:8 zero:0")
lstsq_case("50 3 rand:7 zero:0 zero:1 zero:2", "50 1 rand:8")
svd_case("50 3 rand:7 zero:0 zero:1 zero:2")
lstsq_case("7 7 int:9:2 dup:3:1", "7 1 int:10:3")
svd_case("7 7 int:9:2 dup:3:1")
# the LDSC shape: m around a million, two columns (an LD score and the intercept), weighted
for m in [1000003]:
    s1, s2 = nxt(), nxt()
    ra = "%d 2 pos:%d ones:1 wrow:%d" % (m, s1, s2)
    lstsq_case(ra, "%d 1 pos:%d wrow:%d" % (m, nxt(), s2))
    svd_case(ra)
    ra = "%d 2 rand:%d" % (m, nxt())
    lstsq_case(ra, "%d 1 rand:%d" % (m, nxt()))
    svd_case(ra)
# blocked dgeqrf and dgebrd (min(m, n) > 128)
for (m, n) in [(129, 129), (300, 130), (2000, 150)]:
    ra = "%d %d rand:%d" % (m, n, nxt())
    lstsq_case(ra, "%d 1 rand:%d" % (m, nxt()))
    svd_case(ra)

# ---- solve
for n in [1, 2, 3, 5, 10, 31, 32, 33, 63, 64, 65, 100, 200]:
    for kind in ["xtx", "gen", "near", "dupc"]:
        s1 = nxt()
        if kind == "xtx":
            ra = "%d %d xtx:%d:%d" % (n, n, s1, n + 40)
        elif kind == "gen":
            ra = "%d %d rand:%d" % (n, n, s1)
        elif kind == "near":
            if n < 2:
                continue
            ra = "%d %d rand:%d coll:%d:0:1e-13:%d" % (n, n, s1, n - 1, nxt())
        else:
            if n < 2:
                continue
            ra = "%d %d int:%d:3 dup:%d:0" % (n, n, s1, n - 1)
        solve_case(ra, "%d 1 rand:%d" % (n, nxt()))
    solve_case("%d %d rand:%d zero:%d" % (n, n, nxt(), n // 2), "%d 1 rand:%d" % (n, nxt()))
solve_case("2 2 hex:%s" % hx([1.0, 2.0, 2.0, 4.0]), "2 1 rand:5")
solve_case("3 3 xtx:77:3 scale:2:1e-8", "3 1 rand:78")

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "linalg_numpy.tsv"), "w") as f:
    f.write("# numpy %s, reference BLAS and LAPACK 3.11.0 (made by linalg_gen.py)\n" % np.__version__)
    for l in lines:
        f.write(l + "\n")
print(len(lines), "cases")
