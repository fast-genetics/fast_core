// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! atan as glibc 2.31 gives it (sysdeps/ieee754/dbl-64/s_atan.c, IBM's Accurate Mathematical
//! Library): the correctly rounded value. That routine returns a result only when a test
//! shows that it is the double nearest to the true value, and goes on to more precise stages
//! (the last ones in multi-precision arithmetic) until one passes, so whatever the path, with
//! or without fused multiply-adds, the value is the correctly rounded one. (From glibc 2.34
//! the multi-precision stages are gone and `atan` is no longer always correctly rounded: this
//! function is not the `atan` of those versions.)
//!
//! This is not a transcription of that file (its tables and its multi-precision library are
//! large) but another way to the same number: a double-double evaluation with an error bound
//! and the same kind of rounding test, and, where the test fails, an evaluation in 448-bit
//! fixed point. The answer key (tests/v231_atan_fixture.tsv) is glibc 2.31's own `atan`.
use crate::atan_tables::{ATAN_DD, ATAN_EIGHTHS, HALF_PI, HALF_PI_FIXED};
use crate::{fma, quiet};

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, fma(a, b, -p))
}

const THIRD_HI: f64 = f64::from_bits(0xbfd5_5555_5555_5555); // -1/3 rounded
const THIRD_LO: f64 = f64::from_bits(0xbc75_5555_5555_5555); // -1/3 minus that
const P2M27: f64 = 7.450580596923828e-9; // 2^-27
const P2P60: f64 = 1152921504606846976.0; // 2^60
const P2M78: f64 = 3.308722450212111e-24; // 2^-78
const P2M66: f64 = 1.3552527156068805e-20; // 2^-66

/// atan(t) for t = th + tl with 2^-27 <= th <= 1 and |tl| <= 2^-52 th, as a sum `s + tail`
/// with |tail| far below `s`, and a bound on the absolute error of the sum.
#[inline(always)]
fn core(th: f64, tl: f64) -> (f64, f64, f64) {
    if th < 0.0625 {
        // t - t^3/3 + t^5/5 - ...: the series from the fifth power on in doubles, the cube in
        // double-double
        let (vh, mut vl) = two_prod(th, th);
        vl += 2.0 * th * tl;
        let q = 1.0 / 5.0 + vh * (-1.0 / 7.0 + vh * (1.0 / 9.0 + vh * (-1.0 / 11.0 + vh * (1.0 / 13.0 + vh * (-1.0 / 15.0 + vh * (1.0 / 17.0 + vh * (-1.0 / 19.0 + vh * (1.0 / 21.0))))))));
        let (m, mut me) = two_prod(vh, q);
        me += vl * q;
        let (sh, se) = two_sum(THIRD_HI, m);
        let sl = se + me + THIRD_LO;
        let (a, mut ae) = two_prod(th, vh);
        ae += th * vl + tl * vh;
        let (w, mut we) = two_prod(a, sh);
        we += a * sl + ae * sh;
        let (s, e) = two_sum(th, w);
        (s, e + (we + tl), s * P2M66)
    } else {
        // atan(c) + atan((t - c) / (1 + t c)) with c = k / 256 the nearest to t
        let k = (th * 256.0 + 0.5).floor();
        let c = k * (1.0 / 256.0);
        let (ath, atl) = ATAN_DD[k as usize - 16];
        let (ath, atl) = (f64::from_bits(ath), f64::from_bits(atl));
        let (zh, zl) = two_sum(th - c, tl);
        let (p, mut pe) = two_prod(c, th);
        pe += c * tl;
        let (qh, qe) = two_sum(1.0, p);
        let ql = qe + pe;
        let rh = zh / qh;
        let rl = (fma(-rh, qh, zh) + zl - rh * ql) / qh;
        let v = rh * rh;
        let pp = rh * v * (-1.0 / 3.0 + v * (1.0 / 5.0 + v * (-1.0 / 7.0 + v * (1.0 / 9.0))));
        let (s, e) = two_sum(ath, rh);
        (s, ((atl + rl) + pp) + e, P2M78)
    }
}

/// The arc tangent, correctly rounded to nearest.
#[inline(always)]
pub fn atan(x: f64) -> f64 {
    if x.is_nan() { return quiet(x); }
    let u = x.abs();
    if u < P2M27 { return x; }
    if u >= P2P60 { return f64::from_bits(HALF_PI[0]).copysign(x); }
    let (s, tail, err) = if u <= 1.0 {
        core(u, 0.0)
    } else {
        let th = 1.0 / u;
        let tl = fma(-th, u, 1.0) / u;
        let (a, at, err) = core(th, tl);
        let (s, e) = two_sum(f64::from_bits(HALF_PI[0]), -a);
        (s, e + (f64::from_bits(HALF_PI[1]) - at), err + 1.0e-30)
    };
    let y = s + (tail - err);
    if y == s + (tail + err) { return y.copysign(x); }
    exact(u).copysign(x)
}

// ---------------------------------------------------------------------------------------------
// the second stage: fixed point with one whole limb and seven fractional limbs of 64 bits,
// least significant limb first

pub(crate) const N: usize = 8;
pub(crate) type Fx = [u64; N];
pub(crate) const FRAC: u32 = 64 * (N as u32 - 1);

pub(crate) fn from_table(t: &[u64; N]) -> Fx { let mut r = [0u64; N]; for i in 0..N { r[i] = t[N - 1 - i]; } r }
pub(crate) fn add(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; N];
    let mut c = 0u128;
    for i in 0..N { let s = a[i] as u128 + b[i] as u128 + c; r[i] = s as u64; c = s >> 64; }
    r
}
pub(crate) fn sub(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; N];
    let mut bw = 0u64;
    for i in 0..N {
        let (d1, o1) = a[i].overflowing_sub(b[i]);
        let (d2, o2) = d1.overflowing_sub(bw);
        r[i] = d2;
        bw = (o1 || o2) as u64;
    }
    r
}
pub(crate) fn less(a: &Fx, b: &Fx) -> bool { for i in (0..N).rev() { if a[i] != b[i] { return a[i] < b[i]; } } false }
pub(crate) fn is_zero(a: &Fx) -> bool { a.iter().all(|&w| w == 0) }
/// a b, the bits below the last fractional one dropped.
pub(crate) fn mul(a: &Fx, b: &Fx) -> Fx {
    let mut w = [0u64; 2 * N];
    for i in 0..N {
        let mut c = 0u128;
        for j in 0..N {
            let t = a[i] as u128 * b[j] as u128 + w[i + j] as u128 + c;
            w[i + j] = t as u64;
            c = t >> 64;
        }
        w[i + N] = c as u64;
    }
    let mut r = [0u64; N];
    r.copy_from_slice(&w[N - 1..2 * N - 1]);
    r
}
pub(crate) fn div_small(a: &Fx, d: u64) -> Fx {
    let mut r = [0u64; N];
    let mut rem = 0u128;
    for i in (0..N).rev() { let cur = (rem << 64) | a[i] as u128; r[i] = (cur / d as u128) as u64; rem = cur % d as u128; }
    r
}
/// a / b for a < b * 2^64, the bits below the last fractional one dropped (shift and subtract).
pub(crate) fn div(a: &Fx, b: &Fx) -> Fx {
    let mut rem = [0u64; N + 1];
    let mut q = [0u64; N];
    let total = 64 * N as u32 + FRAC;
    for bit in (0..total).rev() {
        // rem = rem * 2 + the next bit of a * 2^FRAC
        let mut carry = if bit >= FRAC { let p = bit - FRAC; (a[(p / 64) as usize] >> (p % 64)) & 1 } else { 0 };
        for w in rem.iter_mut() { let top = *w >> 63; *w = (*w << 1) | carry; carry = top; }
        let ge = rem[N] != 0 || { let mut r = [0u64; N]; r.copy_from_slice(&rem[..N]); !less(&r, b) };
        if ge {
            let mut bw = 0u64;
            for i in 0..N {
                let (d1, o1) = rem[i].overflowing_sub(b[i]);
                let (d2, o2) = d1.overflowing_sub(bw);
                rem[i] = d2;
                bw = (o1 || o2) as u64;
            }
            rem[N] = rem[N].wrapping_sub(bw);
            if bit < 64 * N as u32 { q[(bit / 64) as usize] |= 1u64 << (bit % 64); }
        }
    }
    q
}
/// A double in [2^-27, 2^60) as fixed point, exactly.
fn from_f64(u: f64) -> Fx {
    let bits = u.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1075;
    let m = (bits & 0x000f_ffff_ffff_ffff) | (1u64 << 52);
    let sh = (FRAC as i32 + e) as u32; // m * 2^sh
    let mut r = [0u64; N];
    let (limb, off) = ((sh / 64) as usize, sh % 64);
    r[limb] = m << off;
    if off > 11 && limb + 1 < N { r[limb + 1] = m >> (64 - off); }
    r
}
/// The double nearest to a positive fixed-point number whose error is far below 2^-300.
pub(crate) fn to_f64(a: &Fx) -> f64 { to_f64_with(a, true) }
/// The same; without `check`, a value at a rounding boundary is taken as it stands (for a
/// caller that knows on which side the true value lies).
pub(crate) fn to_f64_with(a: &Fx, check: bool) -> f64 {
    let top = (0..N).rev().find(|&i| a[i] != 0).expect("the value is not zero here");
    let msb = 64 * top as u32 + 63 - a[top].leading_zeros();
    let bit = |p: i64| -> u64 { if p < 0 { 0 } else { (a[(p / 64) as usize] >> (p % 64)) & 1 } };
    let mut m = 0u64;
    for i in 0..53 { m = (m << 1) | bit(msb as i64 - i); }
    let half = bit(msb as i64 - 53);
    // the 80 bits after the rounding bit: all equal only if the value is within 2^-80 ulp of a
    // rounding boundary, which no atan of a double is
    let (mut zeros, mut ones) = (true, true);
    for i in 54..134 { if bit(msb as i64 - i) == 1 { zeros = false } else { ones = false } }
    assert!(!(check && (zeros || ones)), "fast_libm::v231: a value too close to a rounding boundary");
    if half == 1 { m += 1; }
    // m * 2^(msb - 52 - FRAC); m == 2^53 after a carry is still exact as a double
    let e = msb as i32 - 52 - FRAC as i32;
    let mut y = m as f64;
    let mut k = e;
    while k < 0 { y *= 0.5; k += 1; }
    while k > 0 { y *= 2.0; k -= 1; }
    y
}

/// atan(u) for 2^-27 <= u < 2^60, from fixed-point arithmetic with more than 400 bits.
#[inline(never)]
fn exact(u: f64) -> f64 {
    let one: Fx = { let mut r = [0u64; N]; r[N - 1] = 1; r };
    let big = u > 1.0;
    let t = if big { div(&one, &from_f64(u)) } else { from_f64(u) };
    let a = atan_fx(&t);
    let a = if big { sub(&from_table(&HALF_PI_FIXED), &a) } else { a };
    to_f64(&a)
}

/// atan(t) for a fixed-point t in [0, 1].
pub(crate) fn atan_fx(t: &Fx) -> Fx {
    let t = *t;
    let one: Fx = { let mut r = [0u64; N]; r[N - 1] = 1; r };
    // the nearest eighth
    let k = { let mut t8 = t; for _ in 0..3 { t8 = add(&t8, &t8); } let h = { let mut r = [0u64; N]; r[N - 2] = 1u64 << 63; r }; add(&t8, &h)[N - 1] } as usize;
    let (r, neg, base) = if k == 0 {
        (t, false, [0u64; N])
    } else {
        let c = { let mut r = [0u64; N]; r[N - 2] = (k as u64) << 61; if k == 8 { r[N - 2] = 0; r[N - 1] = 1; } r };
        let neg = less(&t, &c);
        let num = if neg { sub(&c, &t) } else { sub(&t, &c) };
        let den = add(&one, &mul(&t, &c));
        (div(&num, &den), neg, from_table(&ATAN_EIGHTHS[k - 1]))
    };
    // r - r^3/3 + r^5/5 - ...
    let r2 = mul(&r, &r);
    let (mut pos, mut negs) = ([0u64; N], [0u64; N]);
    let mut term = r;
    let mut j = 0u64;
    while !is_zero(&term) {
        let q = div_small(&term, 2 * j + 1);
        if j % 2 == 0 { pos = add(&pos, &q) } else { negs = add(&negs, &q) }
        term = mul(&term, &r2);
        j += 1;
    }
    let series = sub(&pos, &negs);
    if neg { sub(&base, &series) } else { add(&base, &series) }
}

/// The second stage alone, for the tests: it must agree with the first wherever that passes.
#[doc(hidden)]
pub fn atan_exact(x: f64) -> f64 {
    let u = x.abs();
    if x.is_nan() || !(P2M27..P2P60).contains(&u) { return atan(x); }
    exact(u).copysign(x)
}
