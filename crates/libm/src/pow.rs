// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! pow: glibc 2.39 sysdeps/ieee754/dbl-64/e_pow.c (Szabolcs Nagy, Arm), as GCC built it for
//! the FMA variant (`__pow_fma`, with `__FP_FAST_FMA`).
use crate::tables::*;
use crate::{asdouble, asuint64, fma, invalid, nan2, quiet};

const OFF: u64 = 0x3fe6_9555_0000_0000;
const SIGN_BIAS: u64 = 0x800 << 7;

#[inline(always)]
fn top12(x: f64) -> u32 { (asuint64(x) >> 52) as u32 }

/// log(x) as hi + tail (`log_inline`).
#[inline(always)]
fn log_inline(ix: u64) -> (f64, f64) {
    let tmp = ix.wrapping_sub(OFF);
    let i = ((tmp >> (52 - 7)) % 128) as usize;
    let k = (tmp as i64) >> 52;
    let iz = ix.wrapping_sub(tmp & (0xfffu64 << 52));
    let z = asdouble(iz);
    let kd = k as i32 as f64;
    let invc = asdouble(POW_TAB[4 * i]);
    let logc = asdouble(POW_TAB[4 * i + 2]);
    let logctail = asdouble(POW_TAB[4 * i + 3]);
    let a = |i: usize| asdouble(POW_POLY[i]);
    let r = fma(z, invc, -1.0);
    let t1 = fma(kd, asdouble(POW_LN2HI[0]), logc);
    let t2 = t1 + r;
    let lo1 = fma(kd, asdouble(POW_LN2LO[0]), logctail);
    let lo2 = t1 - t2 + r;
    let ar = a(0) * r;
    let ar2 = r * ar;
    let ar3 = r * ar2;
    let hi = t2 + ar2;
    let lo3 = fma(ar, r, -ar2);
    let lo4 = t2 - hi + ar2;
    // p = ar3 * (A1 + r A2 + ar2 (A3 + r A4 + ar2 (A5 + r A6))), fused into lo
    let q = fma(ar2, fma(fma(r, a(6), a(5)), ar2, fma(r, a(4), a(3))), fma(r, a(2), a(1)));
    let lo = fma(ar3, q, lo1 + lo2 + lo3 + lo4);
    let y = hi + lo;
    (y, hi - y + lo)
}

#[inline(never)]
fn specialcase(tmp: f64, mut sbits: u64, ki: u64) -> f64 {
    if ki & 0x8000_0000 == 0 {
        sbits = sbits.wrapping_sub(1009u64 << 52);
        let scale = asdouble(sbits);
        return f64::from_bits(0x7f00_0000_0000_0000) * fma(scale, tmp, scale);
    }
    sbits = sbits.wrapping_add(1022u64 << 52);
    let scale = asdouble(sbits);
    let st = scale * tmp;
    let mut y = scale + st;
    if y.abs() < 1.0 {
        let one = if y < 0.0 { -1.0 } else { 1.0 };
        let mut lo = scale - y + st;
        let hi = one + y;
        lo = one - hi + y + lo;
        y = (hi + lo) - one;
        if y == 0.0 { y = asdouble(sbits & 0x8000_0000_0000_0000); }
    }
    f64::from_bits(0x0010_0000_0000_0000) * y
}

/// sign * exp(x + xtail) (`exp_inline`).
#[inline(always)]
fn exp_inline(x: f64, xtail: f64, sign_bias: u64) -> f64 {
    let mut abstop = top12(x) & 0x7ff;
    let t54 = top12(f64::from_bits(0x3c90_0000_0000_0000));
    if abstop.wrapping_sub(t54) >= top12(512.0) - t54 {
        if abstop.wrapping_sub(t54) >= 0x8000_0000 {
            let one = 1.0 + x;
            return if sign_bias != 0 { -one } else { one };
        }
        if abstop >= top12(1024.0) {
            let s = if sign_bias != 0 { -1.0 } else { 1.0 };
            return if asuint64(x) >> 63 != 0 { s * 0.0 } else { s * f64::INFINITY };
        }
        abstop = 0;
    }
    let shift = asdouble(EXP_SHIFT[0]);
    let mut kd = fma(x, asdouble(EXP_INVLN2N[0]), shift);
    let ki = asuint64(kd);
    kd -= shift;
    let mut r = fma(kd, asdouble(EXP_NEGLN2LON[0]), fma(kd, asdouble(EXP_NEGLN2HIN[0]), x));
    r = xtail + r;
    let idx = (2 * (ki % 128)) as usize;
    let top = ki.wrapping_add(sign_bias) << (52 - 7);
    let tail = asdouble(EXP_TAB[idx]);
    let sbits = EXP_TAB[idx + 1].wrapping_add(top);
    let (c2, c3, c4, c5) = (asdouble(EXP_POLY[0]), asdouble(EXP_POLY[1]), asdouble(EXP_POLY[2]), asdouble(EXP_POLY[3]));
    let r2 = r * r;
    let tmp = fma(fma(r, c5, c4), r2 * r2, fma(fma(r, c3, c2), r2, r + tail));
    if abstop == 0 { return specialcase(tmp, sbits, ki); }
    let scale = asdouble(sbits);
    fma(tmp, scale, scale)
}

/// 0 if not an integer, 1 if odd, 2 if even (of a non-zero finite value's bits).
#[inline(always)]
fn checkint(iy: u64) -> u32 {
    let e = ((iy >> 52) & 0x7ff) as i32;
    if e < 0x3ff { return 0; }
    if e > 0x3ff + 52 { return 2; }
    if iy & ((1u64 << (0x3ff + 52 - e)) - 1) != 0 { return 0; }
    if iy & (1u64 << (0x3ff + 52 - e)) != 0 { return 1; }
    2
}
#[inline(always)]
fn zeroinfnan(i: u64) -> bool { i.wrapping_mul(2).wrapping_sub(1) >= 2 * asuint64(f64::INFINITY) - 1 }
#[inline(always)]
fn issignaling(x: f64) -> bool { x.is_nan() && x.to_bits() & 0x0008_0000_0000_0000 == 0 }

/// x to the power y.
#[inline(always)]
pub fn pow(x: f64, y: f64) -> f64 {
    let mut sign_bias = 0u64;
    let mut ix = asuint64(x);
    let iy = asuint64(y);
    let mut topx = top12(x);
    let topy = top12(y);
    if topx.wrapping_sub(0x001) >= 0x7ff - 0x001 || (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be {
        if zeroinfnan(iy) {
            if iy.wrapping_mul(2) == 0 { return if issignaling(x) { quiet(x) } else { 1.0 }; }
            if ix == asuint64(1.0) { return if issignaling(y) { quiet(y) } else { 1.0 }; }
            if ix.wrapping_mul(2) > 2 * asuint64(f64::INFINITY) || iy.wrapping_mul(2) > 2 * asuint64(f64::INFINITY) { return nan2(x, y); }
            if ix.wrapping_mul(2) == 2 * asuint64(1.0) { return 1.0; }
            if (ix.wrapping_mul(2) < 2 * asuint64(1.0)) == (iy >> 63 == 0) { return 0.0; }
            return y * y;
        }
        if zeroinfnan(ix) {
            let mut x2 = if x.is_nan() { quiet(x) } else { x * x };
            if ix >> 63 != 0 && checkint(iy) == 1 { x2 = -x2; }
            return if iy >> 63 != 0 { if x2.is_nan() { x2 } else { 1.0 / x2 } } else { x2 };
        }
        if ix >> 63 != 0 {
            let yint = checkint(iy);
            if yint == 0 { return invalid(x); }
            if yint == 1 { sign_bias = SIGN_BIAS; }
            ix &= 0x7fff_ffff_ffff_ffff;
            topx &= 0x7ff;
        }
        if (topy & 0x7ff).wrapping_sub(0x3be) >= 0x43e - 0x3be {
            if ix == asuint64(1.0) { return 1.0; }
            if (topy & 0x7ff) < 0x3be { return if ix > asuint64(1.0) { 1.0 + y } else { 1.0 - y }; }
            return if (ix > asuint64(1.0)) == (topy < 0x800) { f64::INFINITY } else { 0.0 };
        }
        if topx == 0 {
            ix = asuint64(x * f64::from_bits(0x4330_0000_0000_0000));
            ix &= 0x7fff_ffff_ffff_ffff;
            ix = ix.wrapping_sub(52u64 << 52);
        }
    }
    let (hi, lo) = log_inline(ix);
    let ehi = y * hi;
    let elo = fma(y, lo, fma(hi, y, -ehi));
    exp_inline(ehi, elo, sign_bias)
}
