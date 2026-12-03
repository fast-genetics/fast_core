// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! acos: glibc 2.39 sysdeps/ieee754/dbl-64/e_asin.c (IBM Accurate Mathematical Library,
//! `__ieee754_acos`), as GCC built it for the FMA variant (`__ieee754_acos_fma`).
use crate::asin_tables::{ASNCS, INROOT};
use crate::fma;
use crate::invalid;

// uasncs.h
const HP0: f64 = f64::from_bits(0x3ff921fb54442d18);
const HP1: f64 = f64::from_bits(0x3c91a62633145c07);
const F1: f64 = 1.66666666666664110590506577996662E-01;
const F2: f64 = 7.50000000026122686814431784722623E-02;
const F3: f64 = 4.46428561421059750978517350006940E-02;
const F4: f64 = 3.03821268582119319911193410625235E-02;
const F5: f64 = 2.23551211026525610742786300334557E-02;
const F6: f64 = 1.81382903404565056280372531963613E-02;
const T27: f64 = 134217728.0;
const RT0: f64 = 9.99999999859990725855365213134618E-01;
const RT1: f64 = 4.99999999495955425917856814202739E-01;
const RT2: f64 = 3.75017500867345182581453026130850E-01;
const RT3: f64 = 3.12523626554518656309172508769531E-01;

/// (((((f6 z + f5) z + f4) z + f3) z + f2) z + f1).
#[inline(always)]
fn fpoly(z: f64) -> f64 { fma(fma(fma(fma(fma(F6, z, F5), z, F4), z, F3), z, F2), z, F1) }

/// One of the five ranges of 0.125 <= |x| < 0.96875: a polynomial in xx = |x| - asncs[n] with
/// the coefficients asncs[n+1 ..= n+last], the constant asncs[n+last+1] and the arcsine of the
/// centre, asncs[n+last+2]; a row has N = last + 3 values.
#[inline(always)]
fn table<const N: usize>(x: f64, positive: bool, n: usize) -> f64 {
    // one bounds check for the row, none per coefficient
    let row: &[u64; N] = ASNCS[n..n + N].try_into().unwrap();
    let a = |i: usize| f64::from_bits(row[i]);
    let last = N - 3;
    let xx = if positive { x - a(0) } else { -x - a(0) };
    let mut q = a(last);
    let mut j = last - 1;
    while j >= 2 {
        q = fma(q, xx, a(j));
        j -= 1;
    }
    let p = fma(xx * xx, q, a(last + 1));
    let t = fma(xx, a(1), p);
    let c = a(last + 2);
    let y = if positive { HP0 - c } else { HP0 + c };
    let t = if positive { HP1 - t } else { HP1 + t };
    y + t
}

#[inline(always)]
pub fn acos(x: f64) -> f64 {
    let bits = x.to_bits();
    let m = (bits >> 32) as i32;
    let k = m & 0x7fff_ffff;
    // |x| < 2.77556e-17
    if k < 0x3c88_0000 { return HP0; }
    // |x| < 2^-3
    if k < 0x3fc0_0000 {
        let x2 = x * x;
        let poly = fpoly(x2);
        let r = HP0 - x;
        let cor = fma(-poly, x2 * x, ((HP0 - r) - x) + HP1);
        return r + cor;
    }
    let pos = m > 0;
    let kk = k as usize;
    // 0.125 <= |x| < 0.5
    if k < 0x3fe0_0000 {
        let n = if k < 0x3fd0_0000 { 11 * ((kk & 0x000f_ffff) >> 15) } else { 11 * ((kk & 0x000f_ffff) >> 14) + 352 };
        return table::<9>(x, pos, n);
    }
    // 0.5 <= |x| < 0.75
    if k < 0x3fe8_0000 { return table::<10>(x, pos, 1056 + ((kk & 0x000f_e000) >> 11) * 3); }
    // 0.75 <= |x| < 0.921875
    if k < 0x3fed_8000 { return table::<11>(x, pos, 992 + ((kk & 0x000f_e000) >> 13) * 13); }
    // 0.921875 <= |x| < 0.953125
    if k < 0x3fee_8000 { return table::<12>(x, pos, 884 + ((kk & 0x000f_e000) >> 13) * 14); }
    // 0.953125 <= |x| < 0.96875
    if k < 0x3fef_0000 { return table::<13>(x, pos, 768 + ((kk & 0x000f_e000) >> 13) * 15); }
    // 0.96875 <= |x| < 1: through the square root of z = (1 - |x|) / 2
    if k < 0x3ff0_0000 {
        let z = 0.5 * if pos { 1.0 - x } else { 1.0 + x };
        let kz = (z.to_bits() >> 32) as usize;
        // powtwo[511 - (kz >> 21)] is 2^(511 - (kz >> 21))
        let t = f64::from_bits(INROOT[(kz & 0x001f_ffff) >> 14]) * f64::from_bits(((1023 + 511 - (kz >> 21)) as u64) << 52);
        let r = fma(-(t * t), z, 1.0);
        let t = t * fma(r, fma(r, fma(r, RT3, RT2), RT1), RT0);
        let c = t * z;
        let u = fma(-(0.5 * t), c, 1.5);
        let y = fma(-T27, c, fma(T27, c, c));
        let cc = fma(-y, y, z) / fma(c, u, y);
        let p = fpoly(z) * z;
        let w = p * (y + cc);
        return if m < 0 {
            let cor = (HP1 - cc) - w;
            let res = (HP0 - y) + cor;
            res + res
        } else {
            let res = y + (cc + w);
            res + res
        };
    }
    // |x| = 1
    if k == 0x3ff0_0000 && bits as u32 == 0 { return if pos { 0.0 } else { 2.0 * HP0 }; }
    // |x| > 1: the wrapper `acos` (math/w_acos_compat.c) returns `__kernel_standard`'s 0.0 / 0.0
    // as GCC folded it, the positive quiet NaN, where `__ieee754_acos` alone would give
    // (x - x) / (x - x), the negative one. A NaN argument passes the wrapper and comes back
    // quiet with its sign and payload.
    if x.is_nan() { invalid(x) } else { f64::from_bits(0x7ff8_0000_0000_0000) }
}
