// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! exp: glibc 2.39 sysdeps/ieee754/dbl-64/e_exp.c (Szabolcs Nagy, Arm), as GCC built it for
//! the FMA variant (`__exp_fma`): the products that GCC fused are `fma` here, and no other.
use crate::tables::*;
use crate::{asdouble, asuint64, fma};

const N: u64 = 128;
#[inline(always)]
fn top12(x: f64) -> u32 { (asuint64(x) >> 52) as u32 }

/// The scale * (1 + tmp) of results that may overflow or underflow (`specialcase`).
#[inline(never)]
fn specialcase(tmp: f64, mut sbits: u64, ki: u64) -> f64 {
    if ki & 0x8000_0000 == 0 {
        // k > 0: the exponent of scale might have overflowed by <= 460
        sbits = sbits.wrapping_sub(1009u64 << 52);
        let scale = asdouble(sbits);
        return f64::from_bits(0x7f00_0000_0000_0000) * fma(scale, tmp, scale); // 0x1p1009
    }
    // k < 0: care in the subnormal range; scale * tmp is used twice, so it is not fused
    sbits = sbits.wrapping_add(1022u64 << 52);
    let scale = asdouble(sbits);
    let st = scale * tmp;
    let mut y = scale + st;
    if y < 1.0 {
        let mut lo = scale - y + st;
        let hi = 1.0 + y;
        lo = 1.0 - hi + y + lo;
        y = (hi + lo) - 1.0;
        if y == 0.0 { y = 0.0; }
    }
    f64::from_bits(0x0010_0000_0000_0000) * y // 0x1p-1022
}

/// e^x.
#[inline(always)]
pub fn exp(x: f64) -> f64 {
    let mut abstop = top12(x) & 0x7ff;
    if abstop.wrapping_sub(top12(f64::from_bits(0x3c90_0000_0000_0000))) >= top12(512.0) - top12(f64::from_bits(0x3c90_0000_0000_0000)) {
        if abstop.wrapping_sub(top12(f64::from_bits(0x3c90_0000_0000_0000))) >= 0x8000_0000 {
            return 1.0 + x; // tiny x, and 0
        }
        if abstop >= top12(1024.0) {
            if asuint64(x) == asuint64(f64::NEG_INFINITY) { return 0.0; }
            if abstop >= top12(f64::INFINITY) { return if x.is_nan() { crate::quiet(x) } else { 1.0 + x }; }
            return if asuint64(x) >> 63 != 0 { 0.0 } else { f64::INFINITY }; // __math_uflow(0), __math_oflow(0)
        }
        abstop = 0; // large x: special case below
    }
    let shift = asdouble(EXP_SHIFT[0]);
    let mut kd = fma(x, asdouble(EXP_INVLN2N[0]), shift);
    let ki = asuint64(kd);
    kd -= shift;
    let r = fma(kd, asdouble(EXP_NEGLN2LON[0]), fma(kd, asdouble(EXP_NEGLN2HIN[0]), x));
    let idx = (2 * (ki % N)) as usize;
    let top = ki << (52 - 7);
    let tail = asdouble(EXP_TAB[idx]);
    let sbits = EXP_TAB[idx + 1].wrapping_add(top);
    let (c2, c3, c4, c5) = (asdouble(EXP_POLY[0]), asdouble(EXP_POLY[1]), asdouble(EXP_POLY[2]), asdouble(EXP_POLY[3]));
    let r2 = r * r;
    // tail + r + r2 * (C2 + r * C3) + r2 * r2 * (C4 + r * C5)
    let tmp = fma(r2 * r2, fma(r, c5, c4), fma(fma(r, c3, c2), r2, tail + r));
    if abstop == 0 { return specialcase(tmp, sbits, ki); }
    let scale = asdouble(sbits);
    fma(scale, tmp, scale)
}
