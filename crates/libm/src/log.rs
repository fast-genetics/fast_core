// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! log: glibc 2.39 sysdeps/ieee754/dbl-64/e_log.c (Szabolcs Nagy, Arm), as GCC built it for
//! the FMA variant (`__log_fma`, with `__FP_FAST_FMA`).
use crate::tables::*;
use crate::{asdouble, asuint64, fma, invalid};

const OFF: u64 = 0x3fe6_0000_0000_0000;

/// The natural logarithm.
#[inline(always)]
pub fn log(x: f64) -> f64 {
    let mut ix = asuint64(x);
    let top = (ix >> 48) as u32;
    let lo_ = asuint64(1.0 - f64::from_bits(0x3fb0_0000_0000_0000)); // 1 - 0x1p-4
    let hi_ = asuint64(1.0 + f64::from_bits(0x3fb0_9000_0000_0000)); // 1 + 0x1.09p-4
    let b = |i: usize| asdouble(LOG_POLY1[i]);
    if ix.wrapping_sub(lo_) < hi_ - lo_ {
        if ix == asuint64(1.0) { return 0.0; }
        let r = x - 1.0;
        let r2 = r * r;
        let r3 = r * r2;
        // r3 * (B1 + r B2 + r2 B3 + r3 (B4 + r B5 + r2 B6 + r3 (B7 + r B8 + r2 B9 + r3 B10)))
        let p1 = fma(r2, b(3), fma(r, b(2), b(1)));
        let p2 = fma(r2, b(6), fma(r, b(5), b(4)));
        let p3 = fma(r3, b(10), fma(r2, b(9), fma(r, b(8), b(7))));
        let p = fma(fma(p3, r3, p2), r3, p1);
        // w = r * 0x1p27; rhi = r + w - w; both uses of w are fused
        let c27 = f64::from_bits(0x41a0_0000_0000_0000);
        let rhi = fma(-r, c27, fma(r, c27, r));
        let rlo = r - rhi;
        let rr = rhi * rhi;
        let hi = fma(rr, b(0), r);
        let mut lo = fma(rr, b(0), r - hi);
        lo = fma(b(0) * rlo, rhi + r, lo);
        let y = fma(p, r3, lo);
        return y + hi;
    }
    if top.wrapping_sub(0x0010) >= 0x7ff0 - 0x0010 {
        if ix.wrapping_mul(2) == 0 { return f64::NEG_INFINITY; }
        if ix == asuint64(f64::INFINITY) { return x; }
        if (top & 0x8000) != 0 || (top & 0x7ff0) == 0x7ff0 { return invalid(x); }
        ix = asuint64(x * f64::from_bits(0x4330_0000_0000_0000)).wrapping_sub(52u64 << 52); // x * 0x1p52
    }
    let tmp = ix.wrapping_sub(OFF);
    let i = ((tmp >> (52 - 7)) % 128) as usize;
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xfffu64 << 52));
    let invc = asdouble(LOG_TAB[2 * i]);
    let logc = asdouble(LOG_TAB[2 * i + 1]);
    let z = asdouble(iz);
    let r = fma(z, invc, -1.0);
    let kd = k as i32 as f64;
    let a = |i: usize| asdouble(LOG_POLY[i]);
    let w = fma(kd, asdouble(LOG_LN2HI[0]), logc);
    let hi = w + r;
    let lo = fma(kd, asdouble(LOG_LN2LO[0]), w - hi + r);
    let r2 = r * r;
    // lo + r2 A0 + r r2 (A1 + r A2 + r2 (A3 + r A4)) + hi
    let q = fma(fma(r, a(4), a(3)), r2, fma(r, a(2), a(1)));
    let y = fma(r * r2, q, fma(r2, a(0), lo));
    y + hi
}
