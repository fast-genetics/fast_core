// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! log10: glibc 2.39 sysdeps/ieee754/dbl-64/e_log10.c (Sun Microsystems' fdlibm code), which
//! has no FMA variant of its own: it scales its argument into [sqrt(1/2), sqrt(2)) and calls
//! glibc's `log` (the FMA variant on a processor with FMA), and its own two products and sums
//! are not fused.
use crate::log::log;
use crate::quiet;

/// The logarithm to base 10.
#[inline(always)]
pub fn log10(x: f64) -> f64 {
    const TWO54: f64 = 1.80143985094819840000e+16;       // 0x4350000000000000
    const IVLN10: f64 = 4.34294481903251816668e-01;      // 0x3FDBCB7B1526E50E
    const LOG10_2HI: f64 = 3.01029995663611771306e-01;   // 0x3FD34413509F6000
    const LOG10_2LO: f64 = 3.69423907715893078616e-13;   // 0x3D59FEF311F12B36
    let mut x = x;
    let mut hx = x.to_bits() as i64;
    let mut k: i64 = 0;
    if hx < 0x0010_0000_0000_0000 {
        // x < 2^-1022: zero, negative (and every NaN with its sign bit set), or subnormal
        if hx & 0x7fff_ffff_ffff_ffff == 0 { return f64::NEG_INFINITY; }      // -two54 / fabs(x)
        // a negative number: the wrapper around the routine (w_log10) returns the NaN of
        // 0.0 / 0.0 as glibc computes it there, which has its sign bit clear; a NaN keeps
        // its sign and payload
        if hx < 0 { return if x.is_nan() { quiet(x) } else { f64::from_bits(0x7ff8_0000_0000_0000) }; }
        k -= 54;
        x *= TWO54;
        hx = x.to_bits() as i64;
    }
    if hx >= 0x7ff0_0000_0000_0000 { return if x.is_nan() { quiet(x) } else { x }; }   // x + x
    k += (hx >> 52) - 1023;
    let i = ((k as u64) & 0x8000_0000_0000_0000) >> 63;
    let hx = (hx & 0x000f_ffff_ffff_ffff) | ((0x3ff - i as i64) << 52);
    let y = (k + i as i64) as f64;
    let z = y * LOG10_2LO + IVLN10 * log(f64::from_bits(hx as u64));
    z + y * LOG10_2HI
}
