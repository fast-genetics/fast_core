// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! tan and atan2 as glibc 2.31 gives them (sysdeps/ieee754/dbl-64/s_tan.c and e_atan2.c, IBM's
//! Accurate Mathematical Library): the correctly rounded value. Those routines return a result
//! only when a test shows that it is the double nearest to the true value, and go on to more
//! precise stages (at the end, multi-precision arithmetic) when it does not; so their result
//! does not depend on how the stages compute, and it is reproduced here by computing the
//! value in the fixed point of [`crate::atan`], with more than 380 good bits, and rounding it
//! once. (glibc 2.34 and later drop the last stages and are no longer correctly rounded.)
//!
//! This is slower than glibc's first stage by a large factor (tens of microseconds a call).
use crate::atan::{add, atan_fx, div, div_small, from_table, is_zero, mul, sub, to_f64, Fx, FRAC, N};
use crate::atan_tables::HALF_PI_FIXED;
use crate::invalid;
use crate::tan_tables::TWO_OVER_PI;

const P2M27: f64 = 7.450580596923828e-9; // 2^-27

/// |x| = m 2^e with 2^52 <= m < 2^53, for a finite x that is not zero.
fn parts(x: f64) -> (u64, i32) {
    let b = x.to_bits() & 0x7fff_ffff_ffff_ffff;
    let be = (b >> 52) as i32;
    let f = b & 0x000f_ffff_ffff_ffff;
    if be == 0 { let sh = f.leading_zeros() - 11; (f << sh, -1074 - sh as i32) } else { (f | (1u64 << 52), be - 1075) }
}

/// The bits pos + 1 ..= pos + 64 after the binary point of 2/pi, the first the most significant.
fn two_over_pi(pos: i32) -> u64 {
    let word = |j: i32| -> u64 { if j < 0 || j >= TWO_OVER_PI.len() as i32 { 0 } else { TWO_OVER_PI[j as usize] } };
    let (j, off) = (pos.div_euclid(64), pos.rem_euclid(64) as u32);
    if off == 0 { word(j) } else { (word(j) << off) | (word(j + 1) >> (64 - off)) }
}

fn one() -> Fx { let mut r = [0u64; N]; r[N - 1] = 1; r }

/// The tangent, correctly rounded to nearest.
pub fn tan(x: f64) -> f64 {
    if !x.is_finite() { return invalid(x); }
    let u = x.abs();
    // below 2^-27 the terms after x are less than half a unit in its last place
    if u < P2M27 { return x; }
    let (m, e) = parts(u);
    // u 2/pi modulo 4: the bits of 2/pi whose product with m 2^e is a multiple of 4 are left
    // out, and 576 bits are taken after them
    let k0 = e - 2;
    let mut p = [0u64; 9];
    let mut c = 0u128;
    for (i, pi) in p.iter_mut().enumerate() {
        let t = two_over_pi(k0 + 64 * (8 - i as i32));
        let v = t as u128 * m as u128 + c;
        *pi = v as u64;
        c = v >> 64;
    }
    // p / 2^574: two whole bits (the quadrant) and the fraction
    let mut q = (p[8] >> 62) as u32;
    let mut frac = [0u64; N];
    for i in 0..N - 1 { frac[i] = (p[i + 2] << 2) | (p[i + 1] >> 62); }
    // the nearest multiple of pi/2: u = q pi/2 + rho, |rho| <= pi/4
    let below = frac[N - 2] >> 63 == 1;
    let g = if below { q += 1; sub(&one(), &frac) } else { frac };
    let r = mul(&g, &from_table(&HALF_PI_FIXED));
    // cos r and sin r by their series
    let (mut cp, mut cn, mut sp, mut sn) = ([0u64; N], [0u64; N], [0u64; N], [0u64; N]);
    let mut term = one();
    let mut n = 0u64;
    while !is_zero(&term) {
        match n % 4 { 0 => cp = add(&cp, &term), 1 => sp = add(&sp, &term), 2 => cn = add(&cn, &term), _ => sn = add(&sn, &term) }
        n += 1;
        term = div_small(&mul(&term, &r), n);
    }
    let (cos, sin) = (sub(&cp, &cn), sub(&sp, &sn));
    // tan(rho) in an even quadrant, -1 / tan(rho) in an odd one
    let odd = q & 1 == 1;
    let v = to_f64(&if odd { div(&cos, &sin) } else { div(&sin, &cos) });
    let neg = (odd != below) != x.is_sign_negative();
    if neg { -v } else { v }
}

/// a / 2^n.
fn shr(a: &Fx, n: u32) -> Fx {
    let mut r = [0u64; N];
    if n >= 64 * N as u32 { return r; }
    let (limb, off) = ((n / 64) as usize, n % 64);
    for i in 0..N - limb {
        r[i] = a[i + limb] >> off;
        if off > 0 && i + limb + 1 < N { r[i] |= a[i + limb + 1] << (64 - off); }
    }
    r
}

const PI: f64 = f64::from_bits(0x4009_21fb_5444_2d18);
const HALF_PI: f64 = f64::from_bits(0x3ff9_21fb_5444_2d18);
const QUARTER_PI: f64 = f64::from_bits(0x3fe9_21fb_5444_2d18);
const THREE_QUARTER_PI: f64 = f64::from_bits(0x4002_d97c_7f33_21d2);

/// The angle of the point (x, y), correctly rounded to nearest.
pub fn atan2(y: f64, x: f64) -> f64 {
    if x.is_nan() || y.is_nan() { return crate::nan2(x, y); }
    let pos = !x.is_sign_negative();
    let res = if y == 0.0 {
        if pos { 0.0 } else { PI }
    } else if x == 0.0 {
        HALF_PI
    } else if x.is_infinite() {
        if y.is_infinite() { if pos { QUARTER_PI } else { THREE_QUARTER_PI } } else if pos { 0.0 } else { PI }
    } else if y.is_infinite() {
        HALF_PI
    } else {
        finite(y.abs(), x.abs(), pos)
    };
    res.copysign(y)
}

/// atan2(ay, ±ax) for positive finite ay and ax.
fn finite(ay: f64, ax: f64, pos: bool) -> f64 {
    let swap = ay > ax;
    let ((ml, el), (mh, eh)) = if swap { (parts(ax), parts(ay)) } else { (parts(ay), parts(ax)) };
    // the smaller over the larger: rm 2^d with rm in (1/2, 2) and d <= 0
    let fx = |m: u64| -> Fx { let mut r = [0u64; N]; r[N - 2] = m << 11; r };
    let rm = div(&fx(ml), &fx(mh));
    let d = el - eh;
    let down = (-d) as u32;
    if !swap && pos && d < -30 {
        // atan(t) = t (1 - t^2/3 + t^4/5 - ...) with t = rm 2^d: the factor is taken relative
        // to rm. Where the series is below the fixed point the value is still just under rm,
        // which matters when rm is a double itself
        let t2 = shr(&mul(&rm, &rm), down.saturating_mul(2));
        let (mut plus, mut minus) = ([0u64; N], [0u64; N]);
        let mut term = t2;
        let mut j = 1u64;
        while !is_zero(&term) {
            let q = div_small(&term, 2 * j + 1);
            if j % 2 == 1 { plus = add(&plus, &q) } else { minus = add(&minus, &q) }
            term = mul(&term, &t2);
            j += 1;
        }
        let s = mul(&rm, &sub(&plus, &minus));
        let least: Fx = { let mut r = [0u64; N]; r[0] = 1; r };
        let v = sub(&rm, &if is_zero(&s) { least } else { s });
        return round_scaled(&v, d);
    }
    let a = atan_fx(&shr(&rm, down));
    let half_pi = from_table(&HALF_PI_FIXED);
    let v = match (swap, pos) {
        (false, true) => a,
        (false, false) => sub(&add(&half_pi, &half_pi), &a),
        (true, true) => sub(&half_pi, &a),
        (true, false) => add(&half_pi, &a),
    };
    to_f64(&v)
}

/// The double nearest to a 2^d for a positive fixed-point a that is known not to be at a
/// rounding boundary: one rounding, also where the result is subnormal.
fn round_scaled(a: &Fx, d: i32) -> f64 {
    let top = (0..N).rev().find(|&i| a[i] != 0).expect("the value is not zero here");
    let msb = 64 * top as i64 + 63 - a[top].leading_zeros() as i64;
    let e = msb as i32 - FRAC as i32 + d; // the exponent of the leading bit
    let nbits = if e >= -1022 { 53 } else { 53 - (-1022 - e) };
    if nbits < 0 { return 0.0; }
    let bit = |p: i64| -> u64 { if p < 0 { 0 } else { (a[(p / 64) as usize] >> (p % 64)) & 1 } };
    let mut m = 0u64;
    for i in 0..nbits as i64 { m = (m << 1) | bit(msb - i); }
    let half = bit(msb - nbits as i64);
    let sticky = (0..msb - nbits as i64).any(|p| bit(p) == 1);
    if half == 1 && (sticky || m & 1 == 1) { m += 1; }
    // m 2^q, exact at every step
    let mut q = e - nbits + 1;
    let mut y = m as f64;
    if q < -1000 { y *= f64::from_bits((1023 - 1000) << 52); q += 1000; }
    y * f64::from_bits(((1023 + q) as u64) << 52)
}
