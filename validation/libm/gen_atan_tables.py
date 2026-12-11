# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# Writes crates/libm/src/atan_tables.rs: the constants of fast_libm::v231::atan, computed here
# with whole-number arithmetic (no floating point until the last, correctly rounded, step).
#
#   python3 validation/libm/gen_atan_tables.py > crates/libm/src/atan_tables.rs
from fractions import Fraction
import struct

F = 700  # fractional bits of the working precision


def atan_small(r):
    """atan of a fixed-point r (scaled by 2^F) with |r| <= 2^F / 8, by its Taylor series."""
    r2 = (r * r) >> F
    term, total, k = r, 0, 0
    while term != 0:
        total += term // (2 * k + 1) if k % 2 == 0 else -(term // (2 * k + 1))
        term = (term * r2) >> F
        k += 1
    return total


def atan_fixed(num, den):
    """atan(num / den) scaled by 2^F, for 0 <= num / den <= 1: three halvings of the angle by
    atan(x) = atan(c) + atan((x - c) / (1 + x c)) are avoided by taking c from eighths."""
    x = (num << F) // den
    if x <= (1 << F) // 8:
        return atan_small(x)
    # atan(x) = 2 atan(x / (1 + sqrt(1 + x^2))), applied until the argument is small
    from math import isqrt
    n = 0
    while x > (1 << F) // 8:
        s = isqrt((1 << (2 * F)) + x * x)
        x = (x << F) // ((1 << F) + s)
        n += 1
    return atan_small(x) << n


def bits(x):
    return struct.unpack('<Q', struct.pack('<d', x))[0]


def dd(v):
    """The fixed-point v as a double and the double nearest to what is left."""
    fr = Fraction(v, 1 << F)
    hi = float(fr)
    lo = float(fr - Fraction(hi))
    return hi, lo


def limbs(v, n):
    """v scaled from 2^F to 2^(64 n - 64) (one whole limb, n - 1 fractional), most significant first."""
    w = v >> (F - 64 * (n - 1))
    return [(w >> (64 * (n - 1 - i))) & 0xFFFFFFFFFFFFFFFF for i in range(n)]


print("// SPDX-License-Identifier: GPL-3.0-or-later")
print("// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.")
print("//! The constants of `v231::atan`, written by validation/libm/gen_atan_tables.py.")
print()
print("/// atan(k / 256) for k = 16..=256 as a double and the double nearest to the rest.")
print("pub(crate) const ATAN_DD: [(u64, u64); 241] = [")
for k in range(16, 257):
    hi, lo = dd(atan_fixed(k, 256))
    print(f"    (0x{bits(hi):016x}, 0x{bits(lo):016x}),")
print("];")
hp = atan_fixed(1, 1) * 2
h1 = float(Fraction(hp, 1 << F))
r1 = Fraction(hp, 1 << F) - Fraction(h1)
h2 = float(r1)
h3 = float(r1 - Fraction(h2))
print()
print("/// pi / 2 as three doubles, each the nearest to what the ones before leave.")
print(f"pub(crate) const HALF_PI: [u64; 3] = [0x{bits(h1):016x}, 0x{bits(h2):016x}, 0x{bits(h3):016x}];")
print()
N = 8
print("/// atan(k / 8) for k = 1..=8 in fixed point: one whole limb and seven fractional limbs of")
print("/// 64 bits, most significant first.")
print(f"pub(crate) const ATAN_EIGHTHS: [[u64; {N}]; 8] = [")
for k in range(1, 9):
    print("    [" + ", ".join(f"0x{w:016x}" for w in limbs(atan_fixed(k, 8), N)) + "],")
print("];")
print()
print("/// pi / 2 in the same fixed point.")
print(f"pub(crate) const HALF_PI_FIXED: [u64; {N}] = [" + ", ".join(f"0x{w:016x}" for w in limbs(hp, N)) + "];")
