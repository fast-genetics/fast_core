// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! log2: glibc 2.39 sysdeps/ieee754/dbl-64/e_log2.c (Szabolcs Nagy, Arm), as GCC built it for
//! the FMA variant (`__log2_fma`, with `__FP_FAST_FMA`).
use crate::tables::*;
use crate::{asdouble, asuint64, fma, invalid};

const OFF: u64 = 0x3fe6_0000_0000_0000;

/// The logarithm to base 2.
#[inline(always)]
pub fn log2(x: f64) -> f64 {
    let mut ix = asuint64(x);
    let top = (ix >> 48) as u32;
    let lo_ = 0x3fee_a4af_0000_0000u64; // asuint64(1.0 - 0x1.5b51p-5)
    let hi_ = 0x3ff0_b559_0000_0000u64; // asuint64(1.0 + 0x1.6ab2p-5)
    debug_assert_eq!(lo_, asuint64(1.0 - f64::from_bits(0x3fa5_b510_0000_0000)));
    debug_assert_eq!(hi_, asuint64(1.0 + f64::from_bits(0x3fa6_ab20_0000_0000)));
    let invln2hi = asdouble(LOG2_INVLN2HI[0]);
    let invln2lo = asdouble(LOG2_INVLN2LO[0]);
    if ix.wrapping_sub(lo_) < hi_ - lo_ {
        if ix == asuint64(1.0) { return 0.0; }
        let b = |i: usize| asdouble(LOG2_POLY1[i]);
        let r = x - 1.0;
        let hi = invln2hi * r;
        let r2 = r * r;
        let lo = fma(r, invln2lo, fma(invln2hi, r, -hi));
        let r4 = r2 * r2;
        // p = r2 (B0 + r B1), fused into both of its uses
        let b01 = fma(r, b(1), b(0));
        let y = fma(b01, r2, hi);
        let mut lo2 = fma(b01, r2, hi - y);
        lo2 = lo2 + lo;
        let q1 = fma(fma(r, b(5), b(4)), r2, fma(r, b(3), b(2)));
        let q2 = fma(fma(r, b(9), b(8)), r2, fma(r, b(7), b(6)));
        let q = fma(q2, r4, q1);
        let lo3 = fma(q, r4, lo2);
        return y + lo3;
    }
    if top.wrapping_sub(0x0010) >= 0x7ff0 - 0x0010 {
        if ix.wrapping_mul(2) == 0 { return f64::NEG_INFINITY; }
        if ix == asuint64(f64::INFINITY) { return x; }
        if (top & 0x8000) != 0 || (top & 0x7ff0) == 0x7ff0 { return invalid(x); }
        ix = asuint64(x * f64::from_bits(0x4330_0000_0000_0000)).wrapping_sub(52u64 << 52);
    }
    let tmp = ix.wrapping_sub(OFF);
    let i = ((tmp >> (52 - 6)) % 64) as usize;
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xfffu64 << 52));
    let invc = asdouble(LOG2_TAB[2 * i]);
    let logc = asdouble(LOG2_TAB[2 * i + 1]);
    let z = asdouble(iz);
    let kd = k as i32 as f64;
    let a = |i: usize| asdouble(LOG2_POLY[i]);
    let r = fma(z, invc, -1.0);
    let t1 = invln2hi * r;
    let t2 = fma(r, invln2lo, fma(invln2hi, r, -t1));
    let t3 = kd + logc;
    let hi = t1 + t3;
    let lo = t3 - hi + t1 + t2;
    let r2 = r * r;
    let r4 = r2 * r2;
    let p = fma(fma(r, a(5), a(4)), r4, fma(fma(r, a(3), a(2)), r2, fma(r, a(1), a(0))));
    fma(r2, p, lo) + hi
}
