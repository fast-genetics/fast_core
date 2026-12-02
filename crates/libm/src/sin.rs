// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! sin and cos: glibc 2.39 sysdeps/ieee754/dbl-64/s_sin.c (IBM Accurate Mathematical Library),
//! as GCC built it for the FMA variant (`__sin_fma`, `__cos_fma`), with the reduction of large
//! arguments of branred.c, which glibc builds without fusion.
use crate::fma;
use crate::invalid;
use crate::sin_tables::*;

macro_rules! c { ($($n:ident = $v:expr),* $(,)?) => { $(const $n: f64 = f64::from_bits($v);)* } }
// usncs.h and the constants of s_sin.c
c!(S1 = 0xbfc5555555555555, S2 = 0x3f81111111110ece, S3 = 0xbf2a01a019db08b8, S4 = 0x3ec71de27b9a7ed9, S5 = 0xbe5addffc2fcdf59,
   BIG = 0x42c8000000000000, HP0 = 0x3ff921fb54442d18, HP1 = 0x3c91a62633145c07, MP1 = 0x3ff921fb58000000, MP2 = 0xbe4dde973c000000,
   PP3 = 0xbc8cb3b398000000, PP4 = 0xbacd747f23e32ed7, HPINV = 0x3fe45f306dc9c883, TOINT = 0x4338000000000000);
const SN3: f64 = -1.66666666666664880952546298448555E-01;
const SN5: f64 = 8.33333214285722277379541354343671E-03;
const CS2: f64 = 4.99999999999999999999950396842453E-01;
const CS4: f64 = -4.16666666666664434524222570944589E-02;
const CS6: f64 = 1.38888874007937613028114285595617E-03;

#[inline(always)]
fn t(i: usize) -> f64 { f64::from_bits(SINCOSTAB[i]) }
#[inline(always)]
fn lookup(u: f64) -> (f64, f64, f64, f64) {
    let k = ((u.to_bits() as u32 as i32) << 2) as usize;
    (t(k), t(k + 1), t(k + 2), t(k + 3))
}

/// TAYLOR_SIN(x * x, x, dx).
#[inline(always)]
fn taylor_sin(x: f64, dx: f64) -> f64 {
    let xx = x * x;
    let poly = fma(xx, fma(xx, fma(xx, fma(xx, S5, S4), S3), S2), S1);
    let t = fma(fma(poly, x, -(0.5 * dx)), xx, dx);
    x + t
}

#[inline(always)]
fn do_cos(x: f64, mut dx: f64) -> f64 {
    if x < 0.0 { dx = -dx; }
    let u = BIG + x.abs();
    let x = x.abs() - (u - BIG) + dx;
    let xx = x * x;
    let s = fma(x * xx, fma(xx, SN5, SN3), x);
    let c = xx * fma(xx, fma(xx, CS6, CS4), CS2);
    let (sn, ssn, cs, ccs) = lookup(u);
    let cor = fma(-s, sn, fma(-c, cs, fma(-s, ssn, ccs)));
    cs + cor
}

#[inline(always)]
fn do_sin(x: f64, mut dx: f64) -> f64 {
    let xold = x;
    if x.abs() < 0.126 { return taylor_sin(x, dx); }
    if x <= 0.0 { dx = -dx; }
    let u = BIG + x.abs();
    let x = x.abs() - (u - BIG);
    let xx = x * x;
    let s = x + fma(x * xx, fma(xx, SN5, SN3), dx);
    let c = fma(x, dx, xx * fma(xx, fma(xx, CS6, CS4), CS2));
    let (sn, ssn, cs, ccs) = lookup(u);
    let cor = fma(s, cs, fma(-c, sn, fma(s, ccs, ssn)));
    (sn + cor).copysign(xold)
}

/// x = n pi/2 + (a + da) for |x| < 105414350 (`reduce_sincos`).
#[inline(always)]
fn reduce_sincos(x: f64) -> (i32, f64, f64) {
    let t = fma(x, HPINV, TOINT);
    let xn = t - TOINT;
    let y = fma(-xn, MP2, fma(-xn, MP1, x));
    let n = (t.to_bits() as u32 & 3) as i32;
    let t2 = fma(-xn, PP3, y);
    let mut db = fma(-xn, PP3, y - t2);
    let b = fma(-xn, PP4, t2);
    db = db + fma(-xn, PP4, t2 - b);
    (n, b, db)
}

#[inline(always)]
fn do_sincos(a: f64, da: f64, n: i32) -> f64 {
    let r = if n & 1 != 0 { do_cos(a, da) } else { do_sin(a, da) };
    if n & 2 != 0 { -r } else { r }
}

/// The reduction of branred.c: x = n pi/2 + (a + aa) for any finite x, built without fusion.
fn branred(x: f64) -> (i32, f64, f64) {
    let bc = |i: usize| f64::from_bits(BRANRED_CONST[i]);
    let (tm600, tm24, big, big1, hp0, hp1, mp1, mp2, t576, split) = (bc(0), bc(1), bc(2), bc(3), bc(4), bc(5), bc(6), bc(7), bc(8), bc(9));
    let toverp = |i: usize| f64::from_bits(TOVERP[i]);
    let x = x * tm600;
    let t = x * split;
    let x1 = t - (t - x);
    let x2 = x - x1;
    let part = |xp: f64| -> (f64, f64, f64) {
        let mut sum = 0.0;
        let mut k = (((xp.to_bits() >> 32) as u32 as i32) >> 20) & 2047;
        k = (k - 450) / 24;
        if k < 0 { k = 0; }
        let mut gor = f64::from_bits(t576.to_bits().wrapping_sub(((k * 24) as u64) << 52));
        let mut r = [0.0f64; 6];
        for (i, ri) in r.iter_mut().enumerate() { *ri = xp * toverp(k as usize + i) * gor; gor *= tm24; }
        for ri in r.iter_mut().take(3) { let s = (*ri + big) - big; sum += s; *ri -= s; }
        let mut t = 0.0;
        for i in 0..6 { t += r[5 - i]; }
        let mut bb = (((((r[0] - t) + r[1]) + r[2]) + r[3]) + r[4]) + r[5];
        let s = (t + big) - big;
        sum += s;
        t -= s;
        let b = t + bb;
        bb = (t - b) + bb;
        let s = (sum + big1) - big1;
        sum -= s;
        (b, bb, sum)
    };
    let (b1, bb1, sum1) = part(x1);
    let (b2, bb2, sum2) = part(x2);
    let mut sum = sum1 + sum2;
    let mut b = b1 + b2;
    let bb = if b1.abs() > b2.abs() { (b1 - b) + b2 } else { (b2 - b) + b1 };
    if b > 0.5 { b -= 1.0; sum += 1.0; } else if b < -0.5 { b += 1.0; sum -= 1.0; }
    let s = b + (bb + bb1 + bb2);
    let t = ((b - s) + bb) + (bb1 + bb2);
    let b = s * split;
    let t1 = b - (b - s);
    let t2 = s - t1;
    let b = s * hp0;
    let bb = (((t1 * mp1 - b) + t1 * mp2) + t2 * mp1) + (t2 * mp2 + s * hp1 + t * hp0);
    let s = b + bb;
    let t = (b - s) + bb;
    ((sum as i32) & 3, s, t)
}

#[inline(always)]
fn high(x: f64) -> i32 { ((x.to_bits() >> 32) as u32 & 0x7fff_ffff) as i32 }

/// The sine.
#[inline(always)]
pub fn sin(x: f64) -> f64 {
    let k = high(x);
    if k < 0x3e50_0000 { x }
    else if k < 0x3feb_6000 { do_sin(x, 0.0) }
    else if k < 0x4003_68fd { do_cos(HP0 - x.abs(), HP1).copysign(x) }
    else if k < 0x4199_21fb { let (n, a, da) = reduce_sincos(x); do_sincos(a, da, n) }
    else if k < 0x7ff0_0000 { let (n, a, da) = branred(x); do_sincos(a, da, n) }
    else { invalid(x) }
}

/// The cosine.
#[inline(always)]
pub fn cos(x: f64) -> f64 {
    let k = high(x);
    if k < 0x3e40_0000 { 1.0 }
    else if k < 0x3feb_6000 { do_cos(x, 0.0) }
    else if k < 0x4003_68fd {
        let y = HP0 - x.abs();
        let a = y + HP1;
        let da = (y - a) + HP1;
        do_sin(a, da)
    }
    else if k < 0x4199_21fb { let (n, a, da) = reduce_sincos(x); do_sincos(a, da, n + 1) }
    else if k < 0x7ff0_0000 { let (n, a, da) = branred(x); do_sincos(a, da, n + 1) }
    else { invalid(x) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn constants_are_those_of_usncs_h() {
        // the hexadecimal literals of usncs.h, as Rust reads them
        assert_eq!(S1, -f64::from_bits(0x3fc5555555555555));
        assert_eq!(BIG, 52776558133248.0);
        assert_eq!(TOINT, 6755399441055744.0);
        assert_eq!(HPINV, 0.63661977236758138);
        assert_eq!(MP2, -1.3909067564377153e-08);
        assert_eq!(PP3, -4.9789962314799099e-17);
        assert_eq!(PP4, -1.9034889620193266e-25);
    }
}
