# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# Writes crates/libm/src/tan_tables.rs: the bits of 2/pi that fast_libm::v231::tan reduces its
# argument with, computed here with whole-number arithmetic.
#
#   python3 validation/libm/gen_tan_tables.py > crates/libm/src/tan_tables.rs
F = 2000  # fractional bits of the working precision
WORDS = 26


def atan_inv(n):
    """atan(1 / n) scaled by 2^F, by its Taylor series."""
    x = (1 << F) // n
    n2, term, total, k = n * n, x, 0, 0
    while term != 0:
        total += term // (2 * k + 1) if k % 2 == 0 else -(term // (2 * k + 1))
        term //= n2
        k += 1
    return total


pi = 4 * (4 * atan_inv(5) - atan_inv(239))  # Machin
two_over_pi = (2 << (2 * F)) // pi          # scaled by 2^F, below 1
w = two_over_pi >> (F - 64 * WORDS)
print("// SPDX-License-Identifier: GPL-3.0-or-later")
print("// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.")
print("//! The constants of `v231::tan`, written by validation/libm/gen_tan_tables.py.")
print()
print(f"/// The first {64 * WORDS} bits of 2/pi after the binary point, most significant word first.")
print(f"pub(crate) const TWO_OVER_PI: [u64; {WORDS}] = [")
for i in range(WORDS):
    print(f"    0x{(w >> (64 * (WORDS - 1 - i))) & 0xFFFFFFFFFFFFFFFF:016x},")
print("];")
