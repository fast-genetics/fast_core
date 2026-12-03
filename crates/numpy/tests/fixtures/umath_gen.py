#!/usr/bin/env python3
"""Answer key of fast_numpy::umath::power, from the pinned NumPy (AVX-512 code paths off).
  python umath_gen.py OUT.tsv      lines: exponent, x, numpy.power(x_array, exponent), in hexadecimal"""
import sys
import numpy as np
rng = np.random.default_rng(20261205)
with open(sys.argv[1], "w") as f:
    for e in (0.5, 1.0, 2.0, -1.0, 0.0, 0.3, -0.5, 1.5, 3.0, -2.0, 0.25, 0.75, -0.25, 1e-3, 7.0):
        x = np.concatenate([rng.uniform(0.0001, 0.25, 1500), 10.0 ** rng.uniform(-12, 3, 500), [0.25, 0.0625, 1.0, 0.5, 1e-300, 0.0]])
        with np.errstate(all="ignore"):
            r = np.power(x.reshape(-1, 1), e).ravel()
        for a, b in zip(x, r): f.write(f"{float(e).hex()}\t{float(a).hex()}\t{float(b).hex()}\n")
