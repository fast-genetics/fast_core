// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Element-wise functions of NumPy that are not a single machine operation.
use fast_libm::Glibc;

/// `numpy.power(x, e)` for a float64 array `x` and one exponent for all elements: NumPy
/// takes a shortcut for the exponents 0.5 (square root), 2 (square), -1 (reciprocal), 1 and 0,
/// and calls the C library's `pow` otherwise. The shortcuts do not always give the bits of
/// `pow`.
pub fn power(x: f64, e: f64) -> f64 {
    if e == 0.5 { x.sqrt() }
    else if e == 2.0 { x * x }
    else if e == -1.0 { 1.0 / x }
    else if e == 1.0 { x }
    else if e == 0.0 { 1.0 }
    else { x.glibc_powf(e) }
}
