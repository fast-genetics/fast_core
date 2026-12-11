// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The noncentral chi-squared distribution of R 4.5.2: follows src/nmath/pnchisq.c and
//! qnchisq.c, with their `long double` variables in 80-bit arithmetic
//! ([`fast_base::f80::F80`]) and glibc 2.31's `expl` for x86-64.
//!
//! `log.p = TRUE` is not ported for `pnchisq` (one branch of it needs `logl`); `qnchisq_log`
//! is `qnchisq` with `log.p = TRUE`.
//!
//! `expl` (sysdeps/x86_64/fpu/e_expl.S) is x87 arithmetic around the instruction `f2xm1`,
//! whose result is the processor's. Here that instruction is taken to return the correctly
//! rounded value of 2^f - 1; a processor that returns its neighbour gives another last bit of
//! the 64-bit significand, which the later rounding to double hides in all but about one case
//! in a thousand of those.
use super::super::{fmin2, nan_in, DBL_EPSILON, DBL_MAX, DBL_MIN, M_LN2, M_LN_SQRT_2PI};
use super::gamma::lgammafn;
use super::pgamma::{logspace_add, pchisq};
use super::qgamma::qchisq;
use super::Glibc;
use fast_base::f80::F80;

// ---------------------------------------------------------------------------------------------
// 2^f - 1, correctly rounded to 64 bits: fixed point with 192 fractional bits

type Fx = [u64; 4]; // least significant limb first; the value is the integer / 2^192
fn fx_add(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; 4];
    let mut c = 0u128;
    for i in 0..4 { let s = a[i] as u128 + b[i] as u128 + c; r[i] = s as u64; c = s >> 64; }
    r
}
fn fx_sub(a: &Fx, b: &Fx) -> Fx {
    let mut r = [0u64; 4];
    let mut bw = 0u64;
    for i in 0..4 {
        let (d1, o1) = a[i].overflowing_sub(b[i]);
        let (d2, o2) = d1.overflowing_sub(bw);
        r[i] = d2;
        bw = (o1 || o2) as u64;
    }
    r
}
fn fx_mul(a: &Fx, b: &Fx) -> Fx {
    let mut w = [0u64; 8];
    for i in 0..4 {
        let mut c = 0u128;
        for j in 0..4 {
            let t = a[i] as u128 * b[j] as u128 + w[i + j] as u128 + c;
            w[i + j] = t as u64;
            c = t >> 64;
        }
        w[i + 4] = c as u64;
    }
    [w[3], w[4], w[5], w[6]]
}
fn fx_div_small(a: &Fx, d: u64) -> Fx {
    let mut r = [0u64; 4];
    let mut rem = 0u128;
    for i in (0..4).rev() { let cur = (rem << 64) | a[i] as u128; r[i] = (cur / d as u128) as u64; rem = cur % d as u128; }
    r
}
/// ln 2 = 0.b17217f7d1cf79abc9e3b39803f2f6af40f343267298b62d8a0d175b8baafa2b...
const LN2_FX: Fx = [0x40f343267298b62d, 0xc9e3b39803f2f6af, 0xb17217f7d1cf79ab, 0];

/// What the instruction `f2xm1` is taken to return: 2^f - 1 rounded to nearest, for |f| < 1.
fn f2xm1(f: F80) -> F80 {
    let (man, se) = f.to_x87();
    if man == 0 { return f; }
    let neg = se >> 15 == 1;
    let exp = (se & 0x7fff) as i32 - 16383; // of the leading bit; below 0
    assert!(exp < 0 && man >> 63 == 1, "f2xm1: the argument is not below 1");
    // z = |f| ln 2 in fixed point (zero where f is below 2^-192: the series is then 1)
    let z: Fx = if exp < -200 { [0; 4] } else {
        // man * 2^(exp - 63) * LN2: the product of 64 and 192 bits, shifted right by 63 - exp
        let mut w = [0u64; 5];
        let mut c = 0u128;
        for i in 0..4 { let t = man as u128 * LN2_FX[i] as u128 + c; w[i] = t as u64; c = t >> 64; }
        w[4] = c as u64;
        let sh = (63 - exp) as u32;
        let (limbs, bits) = ((sh / 64) as usize, sh % 64);
        let mut r = [0u64; 4];
        for (i, v) in r.iter_mut().enumerate() {
            let lo = if i + limbs < 5 { w[i + limbs] } else { 0 };
            let hi = if i + limbs + 1 < 5 { w[i + limbs + 1] } else { 0 };
            *v = if bits == 0 { lo } else { (lo >> bits) | (hi << (64 - bits)) };
        }
        r
    };
    // S = 1 + z/2 + z^2/6 + ... (signs alternate for a negative f): (2^f - 1) = f ln2 S
    let one: Fx = [0, 0, 0, 1];
    let (mut pos, mut negs) = (one, [0u64; 4]);
    let mut term = one;
    let mut k = 1u64;
    loop {
        term = fx_div_small(&fx_mul(&term, &z), k + 1);
        if term == [0; 4] { break; }
        if neg && k % 2 == 1 { negs = fx_add(&negs, &term) } else { pos = fx_add(&pos, &term) }
        k += 1;
    }
    let s = fx_sub(&pos, &negs);
    let p = fx_mul(&LN2_FX, &s); // ln2 S, below 1
    // man * p, an integer of up to 256 bits scaled by 2^(exp - 63 - 192)
    let mut w = [0u64; 5];
    let mut c = 0u128;
    for i in 0..4 { let t = man as u128 * p[i] as u128 + c; w[i] = t as u64; c = t >> 64; }
    w[4] = c as u64;
    let top = (0..5).rev().find(|&i| w[i] != 0).expect("f2xm1: a product of non-zero numbers");
    let msb = 64 * top as i32 + 63 - w[top].leading_zeros() as i32;
    let bit = |q: i32| -> u64 { if q < 0 { 0 } else { (w[(q / 64) as usize] >> (q % 64)) & 1 } };
    let mut m = 0u64;
    for i in 0..64 { m = (m << 1) | bit(msb - i); }
    let mut e = msb + exp - 63 - 192;
    if bit(msb - 64) == 1 {
        m = m.wrapping_add(1);
        if m == 0 { m = 1 << 63; e += 1; }
    }
    F80::from_parts(neg, m, e)
}

/// `frndint` in round-to-nearest.
fn rint(x: F80) -> F80 {
    let (man, se) = x.to_x87();
    if man == 0 { return x; }
    let neg = se >> 15 == 1;
    let exp = (se & 0x7fff) as i32 - 16383;
    if exp >= 63 { return x; }
    if exp < -1 { return if neg { F80::ZERO.neg() } else { F80::ZERO }; }
    let drop = (63 - exp) as u32; // 1..=64
    let (kept, rem, half) = if drop == 64 { (0u64, man as u128, 1u128 << 63) } else { (man >> drop, (man & ((1u64 << drop) - 1)) as u128, 1u128 << (drop - 1)) };
    let mut k = kept;
    if rem > half || (rem == half && k & 1 == 1) { k += 1; }
    let r = F80::from_u64(k);
    if neg { r.neg() } else { r }
}

/// `expl(x)` of glibc 2.31 on x86-64 (see the note on `f2xm1` at the head of this file).
pub fn expl(x: F80) -> F80 {
    if x.is_nan() { return x.add(x); }
    let (_, se) = x.to_x87();
    let neg = se >> 15 == 1;
    let e = se & 0x7fff;
    if e == 0x7fff { return if neg { F80::ZERO } else { x }; }
    let one = F80::from_f64(1.0);
    if e < 0x3fbc { return one.add(x); }
    let x = if e > 0x400d { let c = F80::from_x87(0x8000_0000_0000_0000, 0x400e); if neg { c.neg() } else { c } } else { x };
    let l2e = F80::from_x87(0xb8aa_3b29_5c17_f0bc, 0x3fff);
    let c0 = F80::from_x87(0xb8aa_0000_0000_0000, 0x3fff);
    let c1 = F80::from_x87(0xeca5_705f_c2ee_fa20, 0x3fed);
    let i = rint(l2e.mul(x));
    let xi = rint(x);
    let mut f = c0.mul(xi).sub(i);
    let xf = x.sub(xi);
    f = f.add(c0.mul(xf));
    f = f.add(c1.mul(x));
    let r = f2xm1(f).add(one);
    // fscale by the integer i
    let iv = i.to_f64();
    if iv > 20000.0 { return F80::from_f64(f64::INFINITY); }
    if iv < -20000.0 { return F80::ZERO; }
    r.mul_x87(F80::from_parts(false, 1 << 63, iv as i32))
}

// ---------------------------------------------------------------------------------------------

/// M_LN2 * DBL_MIN_EXP
const DBL_MIN_EXP_LN: f64 = M_LN2 * -1021.0;

fn ld(x: f64) -> F80 { F80::from_f64(x) }

/// pnchisq_raw(x, f, theta, errmax, reltol, itrmax, lower_tail, log_p = FALSE): the second
/// value is true where the original warns that it did not converge in `itrmax` terms.
#[allow(clippy::too_many_arguments)]
pub fn pnchisq_raw(x: f64, f: f64, theta: f64, errmax: f64, reltol: f64, itrmax: i32, lower_tail: bool) -> (f64, bool) {
    let dt0 = if lower_tail { 0. } else { 1. };
    let dt1 = if lower_tail { 1. } else { 0. };
    if x <= 0. {
        if x == 0. && f == 0. {
            let l = -0.5 * theta;
            return (if lower_tail { l.glibc_exp() } else { -l.glibc_exp_m1() }, false);
        }
        return (dt0, false);
    }
    if !x.is_finite() { return (dt1, false); }
    if theta < 80. {
        if lower_tail && f > 0. && x.glibc_ln() < M_LN2 + 2. / f * (fast_libm::lgamma(f / 2. + 1.) + DBL_MIN_EXP_LN) {
            let lambda = 0.5 * theta;
            let (mut sum, mut sum2, mut pr, log_lam) = (f64::NEG_INFINITY, f64::NEG_INFINITY, -lambda, lambda.glibc_ln());
            let mut i = 0;
            while i < 110 {
                sum2 = logspace_add(sum2, pr);
                sum = logspace_add(sum, pr + pchisq(x, f + (2 * i) as f64, lower_tail, true));
                if sum2 >= -1e-15 { break; }
                i += 1;
                pr += log_lam - (i as f64).glibc_ln();
            }
            return (expl(ld(sum - sum2)).to_f64(), false);
        }
        let lambda = ld(0.5 * theta);
        let (mut sum, mut sum2, mut pr) = (F80::ZERO, F80::ZERO, expl(lambda.neg()));
        let lim = ld(1. - 1e-15);
        let mut i = 0;
        while i < 110 {
            sum2 = sum2.add(pr);
            sum = sum.add(pr.mul(ld(pchisq(x, f + (2 * i) as f64, lower_tail, false))));
            if sum2.ge(lim) { break; }
            i += 1;
            pr = pr.mul(lambda.div(ld(i as f64)));
        }
        return (sum.div(sum2).to_f64(), false);
    }
    let lam = 0.5 * theta;
    let mut lam_sml = -lam < DBL_MIN_EXP_LN;
    let (mut u, mut lu, mut l_lam) = (F80::ZERO, ld(-1.), -1.);
    if lam_sml {
        lu = ld(-lam);
        l_lam = lam.glibc_ln();
    } else {
        u = ld((-lam).glibc_exp());
    }
    let mut v = u;
    let x2 = 0.5 * x;
    let f2 = 0.5 * f;
    let mut f_x_2n = f - x;
    let mut t;
    let lt0;
    let t0 = ld(x2 - f2);
    let case1 = f2 * DBL_EPSILON > 0.125 && (if t0.lt(F80::ZERO) { t0.neg() } else { t0 }).lt(ld(DBL_EPSILON.sqrt() * f2));
    if case1 {
        let one = ld(1.);
        lt0 = one.sub(t0).mul(ld(2.).sub(t0.div(ld(f2 + 1.)))).sub(ld(M_LN_SQRT_2PI)).sub(ld(0.5 * (f2 + 1.).glibc_ln()));
    } else {
        lt0 = ld(f2 * x2.glibc_ln() - x2 - lgammafn(f2 + 1.));
    }
    let mut lt = lt0;
    let mut t_sml = lt.lt(ld(DBL_MIN_EXP_LN));
    let mut l_x = -1.;
    let mut ans;
    let mut term: f64;
    if t_sml {
        if x > f + theta + 5. * (2. * (f + 2. * theta)).sqrt() { return (dt1, false); }
        l_x = x.glibc_ln();
        term = 0.;
        ans = F80::ZERO;
        t = F80::ZERO;
    } else {
        t = expl(lt);
        term = v.mul(t).to_f64();
        ans = ld(term);
    }
    let mut n = 1i32;
    let mut f_2n = f + 2.;
    f_x_2n += 2.;
    while n <= itrmax {
        if f_x_2n > 0. {
            let bound = t.mul(ld(x)).div(ld(f_x_2n)).to_f64();
            if bound <= errmax && ld(term).le(ld(reltol).mul(ans)) { break; }
        }
        if lam_sml {
            lu = lu.add(ld(l_lam - (n as f64).glibc_ln()));
            if lu.ge(ld(DBL_MIN_EXP_LN)) {
                u = expl(lu);
                v = u;
                lam_sml = false;
            }
        } else {
            u = u.mul(ld(lam / n as f64));
            v = v.add(u);
        }
        if t_sml {
            lt = lt.add(ld(l_x - f_2n.glibc_ln()));
            if lt.ge(ld(DBL_MIN_EXP_LN)) {
                t = expl(lt);
                t_sml = false;
            }
        } else {
            t = t.mul(ld(x / f_2n));
        }
        if !lam_sml && !t_sml {
            term = v.mul(t).to_f64();
            ans = ans.add(ld(term));
        }
        n += 1;
        f_2n += 2.;
        f_x_2n += 2.;
    }
    let dans = ans.to_f64();
    (if lower_tail { dans } else { 0.5 - dans + 0.5 }, n > itrmax)
}

/// pnchisq(x, df, ncp, lower_tail, log_p = FALSE): what R's `pchisq(q, df, ncp = , lower.tail = )`
/// returns when `ncp` is given, zero included.
pub fn pnchisq(x: f64, df: f64, ncp: f64, lower_tail: bool) -> f64 {
    if let Some(v) = nan_in(&[x, df, ncp]) { return v; }
    if !df.is_finite() || !ncp.is_finite() { return f64::NAN; }
    if df < 0. || ncp < 0. { return f64::NAN; }
    let (mut ans, _) = pnchisq_raw(x, df, ncp, 1e-12, 8. * DBL_EPSILON, 1000000, lower_tail);
    if x <= 0. || x == f64::INFINITY { return ans; }
    if ncp >= 80. {
        if lower_tail {
            ans = fmin2(ans, 1.);
        } else if ans < 0. {
            ans = 0.;
        }
    }
    ans
}

/// qnchisq(p, df, ncp, lower_tail, log_p = FALSE): R's `qchisq(p, df, ncp = , lower.tail = )`.
pub fn qnchisq(p: f64, df: f64, ncp: f64, lower_tail: bool) -> f64 {
    const ACCU: f64 = 1e-13;
    const RACC: f64 = 4. * DBL_EPSILON;
    const EPS: f64 = 1e-11;
    const REPS: f64 = 1e-10;
    if let Some(v) = nan_in(&[p, df, ncp]) { return v; }
    if !df.is_finite() { return f64::NAN; }
    if df < 0. || ncp < 0. { return f64::NAN; }
    // R_Q_P01_boundaries(p, 0, ML_POSINF)
    if !(0. ..=1.).contains(&p) { return f64::NAN; }
    if p == 0. { return if lower_tail { 0. } else { f64::INFINITY }; }
    if p == 1. { return if lower_tail { f64::INFINITY } else { 0. }; }
    let mut pp = p;
    if pp > 1. - DBL_EPSILON { return if lower_tail { f64::INFINITY } else { 0. }; }
    let mut ux;
    let ux0;
    {
        let b = (ncp * ncp) / (df + 3. * ncp);
        let c = (df + 3. * ncp) / (df + 2. * ncp);
        let ff = (df + 2. * ncp) / (c * c);
        ux = b + c * qchisq(p, ff, lower_tail, false);
        if ux <= 0. { ux = 1.; }
        ux0 = ux;
    }
    let mut lower_tail = lower_tail;
    let p = if !lower_tail && ncp >= 80. {
        lower_tail = true;
        0.5 - p + 0.5
    } else {
        pp
    };
    let raw = |x: f64, e: f64, r: f64, it: i32, lower: bool| pnchisq_raw(x, df, ncp, e, r, it, lower).0;
    pp = fmin2(1. - DBL_EPSILON, p * (1. + EPS));
    let mut lx;
    if lower_tail {
        while ux < DBL_MAX && raw(ux, EPS, REPS, 10000, true) < pp { ux *= 2.; }
        pp = p * (1. - EPS);
        lx = fmin2(ux0, DBL_MAX);
        while lx > DBL_MIN && raw(lx, EPS, REPS, 10000, true) > pp { lx *= 0.5; }
    } else {
        while ux < DBL_MAX && raw(ux, EPS, REPS, 10000, false) > pp { ux *= 2.; }
        pp = p * (1. - EPS);
        lx = fmin2(ux0, DBL_MAX);
        while lx > DBL_MIN && raw(lx, EPS, REPS, 10000, false) < pp { lx *= 0.5; }
    }
    let mut nx;
    if lower_tail {
        loop {
            nx = 0.5 * (lx + ux);
            if raw(nx, ACCU, RACC, 100000, true) > p { ux = nx } else { lx = nx }
            if !((ux - lx) / nx > ACCU) { break; }
        }
    } else {
        loop {
            nx = 0.5 * (lx + ux);
            if raw(nx, ACCU, RACC, 100000, false) < p { ux = nx } else { lx = nx }
            if !((ux - lx) / nx > ACCU) { break; }
        }
    }
    0.5 * (ux + lx)
}

/// qnchisq(p, df, ncp, lower_tail, log_p = TRUE): R's `qchisq(p, df, ncp = , lower.tail = ,
/// log.p = TRUE)`, where `p` is a logarithm. The same search as [`qnchisq`]; the probability is
/// `exp(p)`, and `-expm1(p)` (glibc 2.31's) where the upper tail is turned into the lower one.
pub fn qnchisq_log(p: f64, df: f64, ncp: f64, lower_tail: bool) -> f64 {
    const ACCU: f64 = 1e-13;
    const RACC: f64 = 4. * DBL_EPSILON;
    const EPS: f64 = 1e-11;
    const REPS: f64 = 1e-10;
    if let Some(v) = nan_in(&[p, df, ncp]) { return v; }
    if !df.is_finite() { return f64::NAN; }
    if df < 0. || ncp < 0. { return f64::NAN; }
    // R_Q_P01_boundaries(p, 0, ML_POSINF) for a logarithm
    if p > 0. { return f64::NAN; }
    if p == 0. { return if lower_tail { f64::INFINITY } else { 0. }; }
    if p == f64::NEG_INFINITY { return if lower_tail { 0. } else { f64::INFINITY }; }
    let mut pp = p.glibc_exp();
    if pp > 1. - DBL_EPSILON { return if lower_tail { f64::INFINITY } else { 0. }; }
    let mut ux;
    let ux0;
    {
        let b = (ncp * ncp) / (df + 3. * ncp);
        let c = (df + 3. * ncp) / (df + 2. * ncp);
        let ff = (df + 2. * ncp) / (c * c);
        ux = b + c * qchisq(p, ff, lower_tail, true);
        if ux <= 0. { ux = 1.; }
        ux0 = ux;
    }
    let mut lower_tail = lower_tail;
    let p = if !lower_tail && ncp >= 80. {
        lower_tail = true;
        -p.glibc_exp_m1()
    } else {
        pp
    };
    let raw = |x: f64, e: f64, r: f64, it: i32, lower: bool| pnchisq_raw(x, df, ncp, e, r, it, lower).0;
    pp = fmin2(1. - DBL_EPSILON, p * (1. + EPS));
    let mut lx;
    if lower_tail {
        while ux < DBL_MAX && raw(ux, EPS, REPS, 10000, true) < pp { ux *= 2.; }
        pp = p * (1. - EPS);
        lx = fmin2(ux0, DBL_MAX);
        while lx > DBL_MIN && raw(lx, EPS, REPS, 10000, true) > pp { lx *= 0.5; }
    } else {
        while ux < DBL_MAX && raw(ux, EPS, REPS, 10000, false) > pp { ux *= 2.; }
        pp = p * (1. - EPS);
        lx = fmin2(ux0, DBL_MAX);
        while lx > DBL_MIN && raw(lx, EPS, REPS, 10000, false) < pp { lx *= 0.5; }
    }
    let mut nx;
    if lower_tail {
        loop {
            nx = 0.5 * (lx + ux);
            if raw(nx, ACCU, RACC, 100000, true) > p { ux = nx } else { lx = nx }
            if !((ux - lx) / nx > ACCU) { break; }
        }
    } else {
        loop {
            nx = 0.5 * (lx + ux);
            if raw(nx, ACCU, RACC, 100000, false) < p { ux = nx } else { lx = nx }
            if !((ux - lx) / nx > ACCU) { break; }
        }
    }
    0.5 * (ux + lx)
}
