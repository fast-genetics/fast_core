// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! glibc 2.31 on x86-64, for the functions whose results are not those of glibc 2.39 with
//! FMA (the rest of this crate): a program linked statically to glibc 2.31, such as the
//! released executable of GEMMA 0.98.5, runs the generic builds of `log1p` and `hypot`,
//! without fused multiply-adds, and its `hypot` is the older algorithm. `exp`, `log`, `pow`
//! and `sin` of that library (on a processor with FMA) give the bits of the functions at the
//! top of this crate.
//!
//! The answer key is tests/v231_fixture.tsv, made inside that executable by
//! validation/libm/gen_v231.c.
use crate::{invalid, quiet};

#[inline(always)]
fn high(x: f64) -> i32 { (x.to_bits() >> 32) as u32 as i32 }
#[inline(always)]
fn low(x: f64) -> u32 { x.to_bits() as u32 }
#[inline(always)]
fn with_high(x: f64, h: i32) -> f64 { f64::from_bits(((h as u32 as u64) << 32) | (x.to_bits() & 0xffff_ffff)) }

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const LP: [u64; 8] = [0, 0x3fe5_5555_5555_5593, 0x3fd9_9999_9997_fa04, 0x3fd2_4924_9422_9359, 0x3fcc_71c5_1d8e_78af, 0x3fc7_4664_96cb_03de, 0x3fc3_9a09_d078_c69f, 0x3fc2_f112_df3e_5244];
const TWO_THIRDS: f64 = f64::from_bits(0x3fe5_5555_5555_5555);

/// `log1p(x)` (sysdeps/ieee754/dbl-64/s_log1p.c, from Sun's fdlibm), every product and sum
/// rounded on its own.
pub fn log1p(x: f64) -> f64 {
    let hx = high(x);
    let ax = hx & 0x7fff_ffff;
    let mut k: i32 = 1;
    let mut f = 0.0;
    let mut hu: i32 = 0;
    let mut c = 0.0;
    if hx < 0x3fda_827a {
        if ax >= 0x3ff0_0000 {
            if x == -1.0 { return f64::NEG_INFINITY; }
            return invalid(x);
        }
        if ax < 0x3e20_0000 {
            if ax < 0x3c90_0000 { return x; }
            return x - x * x * 0.5;
        }
        if hx > 0 || hx <= 0xbfd2_bec3u32 as i32 { k = 0; f = x; hu = 1; }
    } else if hx >= 0x7ff0_0000 {
        return if x.is_nan() { quiet(x) } else { x + x };
    }
    if k != 0 {
        let mut u;
        if hx < 0x4340_0000 {
            u = 1.0 + x;
            hu = high(u);
            k = (hu >> 20) - 1023;
            c = if k > 0 { 1.0 - (u - x) } else { x - (u - 1.0) };
            c /= u;
        } else {
            u = x;
            hu = high(u);
            k = (hu >> 20) - 1023;
            c = 0.0;
        }
        hu &= 0x000f_ffff;
        if hu < 0x6a09e {
            u = with_high(u, hu | 0x3ff0_0000);
        } else {
            k += 1;
            u = with_high(u, hu | 0x3fe0_0000);
            hu = (0x0010_0000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    let hfsq = 0.5 * f * f;
    let kd = k as f64;
    if hu == 0 {
        if f == 0.0 {
            if k == 0 { return 0.0; }
            c += kd * LN2_LO;
            return kd * LN2_HI + c;
        }
        let r = hfsq * (1.0 - TWO_THIRDS * f);
        if k == 0 { return f - r; }
        return kd * LN2_HI - ((r - (kd * LN2_LO + c)) - f);
    }
    let lp = |i: usize| f64::from_bits(LP[i]);
    let s = f / (2.0 + f);
    let z = s * s;
    let r2 = lp(2) + z * lp(3);
    let r3 = lp(4) + z * lp(5);
    let r4 = lp(6) + z * lp(7);
    let z2 = z * z;
    let z4 = z2 * z2;
    let z6 = z2 * z4;
    let r = z * lp(1) + z2 * r2 + z4 * r3 + z6 * r4;
    if k == 0 { return f - (hfsq - s * (hfsq + r)); }
    kd * LN2_HI - ((hfsq - (s * (hfsq + r) + (kd * LN2_LO + c))) - f)
}

/// `hypot(x, y)` (`__ieee754_hypot` of sysdeps/ieee754/dbl-64/e_hypot.c; the wrapper around
/// it changes no value): the larger of the two split at its high word, the sum of squares
/// put together so that the square root is within an ulp, with both scaled by 2^600 or
/// 2^1022 when one is huge or tiny.
pub fn hypot(x: f64, y: f64) -> f64 {
    let mut ha = high(x) & 0x7fff_ffff;
    let mut hb = high(y) & 0x7fff_ffff;
    let (mut a, mut b);
    if hb > ha { a = y; b = x; std::mem::swap(&mut ha, &mut hb); } else { a = x; b = y; }
    a = with_high(a, ha);
    b = with_high(b, hb);
    if ha - hb > 0x3c0_0000 { return a + b; }
    let mut k: i32 = 0;
    if ha > 0x5f30_0000 {
        if ha >= 0x7ff0_0000 {
            // two NaNs can meet here: x86-64 keeps the first operand's, made quiet, and the
            // sum is written so that no level of optimisation exchanges the two
            let mut w = if a.is_nan() && b.is_nan() { f64::from_bits(a.to_bits() | 0x0008_0000_0000_0000) } else { a + b };
            let signaling = |v: f64| v.is_nan() && v.to_bits() & 0x0008_0000_0000_0000 == 0;
            if signaling(a) || signaling(b) { return w; }
            if ((ha & 0xf_ffff) as u32 | low(a)) == 0 { w = a; }
            if ((hb ^ 0x7ff0_0000) as u32 | low(b)) == 0 { w = b; }
            return w;
        }
        ha -= 0x2580_0000;
        hb -= 0x2580_0000;
        k += 600;
        a = with_high(a, ha);
        b = with_high(b, hb);
    }
    if hb < 0x23d0_0000 {
        if hb <= 0x000f_ffff {
            if (hb as u32 | low(b)) == 0 { return a; }
            let t1 = with_high(0.0, 0x7fd0_0000);
            b *= t1;
            a *= t1;
            k -= 1022;
            ha = high(a);
            hb = high(b);
            if hb > ha { std::mem::swap(&mut a, &mut b); std::mem::swap(&mut ha, &mut hb); }
        } else {
            ha += 0x2580_0000;
            hb += 0x2580_0000;
            k -= 600;
            a = with_high(a, ha);
            b = with_high(b, hb);
        }
    }
    let mut w = a - b;
    if w > b {
        let t1 = with_high(0.0, ha);
        let t2 = a - t1;
        w = (t1 * t1 - (b * (-b) - t2 * (a + t1))).sqrt();
    } else {
        a = a + a;
        let y1 = with_high(0.0, hb);
        let y2 = b - y1;
        let t1 = with_high(0.0, ha + 0x0010_0000);
        let t2 = a - t1;
        w = (t1 * y1 - (w * (-w) - (t1 * y2 + t2 * b))).sqrt();
    }
    if k != 0 {
        let t1 = with_high(1.0, high(1.0) + (k << 20));
        w *= t1;
    }
    w
}
