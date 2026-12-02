// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! expm1: glibc 2.39 sysdeps/ieee754/dbl-64/s_expm1.c (from Sun's fdlibm), as GCC built it for
//! the FMA variant (`__expm1_fma`).
use crate::{fma, quiet};

const O_THRESHOLD: f64 = f64::from_bits(0x4086_2e42_fefa_39ef);
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INVLN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
const Q: [u64; 6] = [0x3ff0_0000_0000_0000, 0xbfa1_1111_1111_10f4, 0x3f5a_01a0_19fe_5585, 0xbf14_ce19_9eaa_dbb7, 0x3ed0_cfca_86e6_5239, 0xbe8a_fdb7_6e09_c32d];
const HUGE: f64 = 1.0e300;
const TINY: f64 = 1.0e-300;

#[inline(always)]
fn high(x: f64) -> u32 { (x.to_bits() >> 32) as u32 }
#[inline(always)]
fn with_high(x: f64, h: u32) -> f64 { f64::from_bits(((h as u64) << 32) | (x.to_bits() & 0xffff_ffff)) }
#[inline(always)]
fn from_high(h: u32) -> f64 { f64::from_bits((h as u64) << 32) }

/// e^x - 1.
#[inline(always)]
pub fn expm1(x0: f64) -> f64 {
    let mut x = x0;
    let mut hx = high(x);
    let xsb = hx & 0x8000_0000;
    hx &= 0x7fff_ffff;
    if hx >= 0x4043_687a {
        if hx >= 0x4086_2e42 {
            if hx >= 0x7ff0_0000 {
                if x.is_nan() { return quiet(x); }
                return if xsb == 0 { x } else { -1.0 };
            }
            if x > O_THRESHOLD { return HUGE * HUGE; }
        }
        if xsb != 0 { return TINY - 1.0; }
    }
    let k: i32;
    let mut c = 0.0;
    if hx > 0x3fd6_2e42 {
        let (hi, lo);
        if hx < 0x3ff0_a2b2 {
            if xsb == 0 { hi = x - LN2_HI; lo = LN2_LO; k = 1; } else { hi = x + LN2_HI; lo = -LN2_LO; k = -1; }
        } else {
            // invln2 * x is computed before the branch on the sign, so it is not fused
            let p = INVLN2 * x;
            k = ((if xsb == 0 { 0.5 } else { -0.5 }) + p) as i32;
            let t = k as f64;
            hi = fma(-t, LN2_HI, x);
            lo = t * LN2_LO;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if hx < 0x3c90_0000 {
        let t = HUGE + x;
        return x - (t - (HUGE + x));
    } else {
        k = 0;
    }
    let q = |i: usize| f64::from_bits(Q[i]);
    let hfx = x * 0.5;
    let hxs = x * hfx;
    let r2 = fma(hxs, q(3), q(2));
    let r3 = fma(hxs, q(5), q(4));
    let h2 = hxs * hxs;
    let r1_ = fma(hxs, q(1), 1.0);
    let h4 = h2 * h2;
    let r1 = fma(h4, r3, fma(h2, r2, r1_));
    let t = fma(-r1, hfx, 3.0);
    let mut e = ((r1 - t) / fma(-x, t, 6.0)) * hxs;
    if k == 0 { return x - fma(e, x, -hxs); }
    e = fma(e - c, x, -c);
    e -= hxs;
    if k == -1 { return fma(0.5, x - e, -0.5); }
    if k == 1 {
        if x < -0.25 { return (e - (x + 0.5)) * -2.0; }
        return fma(x - e, 2.0, 1.0);
    }
    if k <= -2 || k > 56 {
        let y = 1.0 - (e - x);
        let y = with_high(y, high(y).wrapping_add((k as u32) << 20));
        return y - 1.0;
    }
    if k < 20 {
        let t = from_high(0x3ff0_0000 - (0x0020_0000 >> k));
        let y = t - (e - x);
        with_high(y, high(y).wrapping_add((k as u32) << 20))
    } else {
        let t = from_high(((0x3ff - k) as u32) << 20);
        let y = (x - (e + t)) + 1.0;
        with_high(y, high(y).wrapping_add((k as u32) << 20))
    }
}
