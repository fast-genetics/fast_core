// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The beta density and the log beta function of R 4.5.2: follows src/nmath/dbeta.c,
//! lbeta.c, and the parts of dbinom.c and bd0.c that `dbeta` reaches. R 4.4 rewrote `bd0` (the
//! last step is `x (log(x/np) - 1) + np` where x > np) and `dbinom_raw`, and the gamma functions
//! under `lbeta` are those of R 4.4 ([`super::gamma`]); `log1p` is glibc 2.31's.

use super::dpq::{d0, d_exp};
use super::gamma::{gammafn, lgammacor, lgammafn, stirlerr};
use super::super::{ldexp, nan_in, DBL_MIN, M_LN_2PI, M_LN_SQRT_2PI};
use super::Glibc;

/// bd0(x, np) = x log(x/np) + np - x (bd0.c of R 4.5.2).
fn bd0(x: f64, np: f64) -> f64 {
    if !x.is_finite() || !np.is_finite() || np == 0.0 { return f64::NAN; }
    if (x - np).abs() < 0.1 * (x + np) {
        let d = x - np;
        let mut v = d / (x + np);
        if d != 0.0 && v == 0.0 {
            let (x_, n_) = (ldexp(x, -2), ldexp(np, -2));
            v = (x_ - n_) / (x_ + n_);
        }
        let mut s = ldexp(d, -1) * v;
        if ldexp(s, 1).abs() < DBL_MIN { return ldexp(s, 1); }
        let mut ej = x * v;
        v *= v;
        for j in 1..1000 {
            ej *= v;
            let s_ = s;
            s += ej / ((j << 1) + 1) as f64;
            if s == s_ { return ldexp(s, 1); }
        }
    }
    let lg_x_n = if (x / np).is_finite() { (x / np).glibc_ln() } else { x.glibc_ln() - np.glibc_ln() };
    if x > np { x * (lg_x_n - 1.) + np } else { x * lg_x_n + np - x }
}

/// dbinom_raw(x, n, p, q, give_log = TRUE) for 0 < x < n finite and p, q > 0: the only case
/// `dbeta` reaches.
fn dbinom_raw_log(x: f64, n: f64, p: f64, q: f64) -> f64 {
    let lc = stirlerr(n) - stirlerr(x) - stirlerr(n - x) - bd0(x, n * p) - bd0(n - x, n * q);
    let lf = M_LN_2PI + x.glibc_ln() + (-x / n).glibc_ln_1p();
    lc - 0.5 * lf
}

/// lbeta(a, b): the logarithm of the beta function.
pub fn lbeta(a: f64, b: f64) -> f64 {
    if let Some(v) = nan_in(&[a, b]) { return v; }
    let (mut p, mut q) = (a, a);
    if b < p { p = b; }
    if b > q { q = b; }
    if p < 0. {
        return f64::NAN;
    } else if p == 0. {
        return f64::INFINITY;
    } else if !q.is_finite() {
        return f64::NEG_INFINITY;
    }
    if p >= 10. {
        let corr = lgammacor(p) + lgammacor(q) - lgammacor(p + q);
        q.glibc_ln() * -0.5 + M_LN_SQRT_2PI + corr + (p - 0.5) * (p / (p + q)).glibc_ln() + q * (-p / (p + q)).glibc_ln_1p()
    } else if q >= 10. {
        let corr = lgammacor(q) - lgammacor(p + q);
        lgammafn(p) + corr + p - p * (p + q).glibc_ln() + (q - 0.5) * (-p / (p + q)).glibc_ln_1p()
    } else if p < 1e-306 {
        fast_libm::lgamma(p) + (fast_libm::lgamma(q) - fast_libm::lgamma(p + q))
    } else {
        (gammafn(p) * (gammafn(q) / gammafn(p + q))).glibc_ln()
    }
}

/// dbeta(x, a, b, give_log): R's `dbeta(x, shape1, shape2, log = give_log)`.
pub fn dbeta(x: f64, a: f64, b: f64, give_log: bool) -> f64 {
    if let Some(v) = nan_in(&[x, a, b]) { return v; }
    if a < 0. || b < 0. { return f64::NAN; }
    if !(0. ..=1.).contains(&x) { return d0(give_log); }
    if a == 0. || b == 0. || !a.is_finite() || !b.is_finite() {
        if a == 0. && b == 0. { return if x == 0. || x == 1. { f64::INFINITY } else { d0(give_log) }; }
        if a == 0. || a / b == 0. { return if x == 0. { f64::INFINITY } else { d0(give_log) }; }
        if b == 0. || b / a == 0. { return if x == 1. { f64::INFINITY } else { d0(give_log) }; }
        return if x == 0.5 { f64::INFINITY } else { d0(give_log) };
    }
    let val = |v: f64| if give_log { v.glibc_ln() } else { v };
    if x == 0. {
        if a > 1. { return d0(give_log); }
        if a < 1. { return f64::INFINITY; }
        return val(b);
    }
    if x == 1. {
        if b > 1. { return d0(give_log); }
        if b < 1. { return f64::INFINITY; }
        return val(a);
    }
    let lval = if a <= 2. || b <= 2. {
        (a - 1.) * x.glibc_ln() + (b - 1.) * (-x).glibc_ln_1p() - lbeta(a, b)
    } else {
        (a + b - 1.).glibc_ln() + dbinom_raw_log(a - 1., a + b - 2., x, 1. - x)
    };
    d_exp(give_log, lval)
}
