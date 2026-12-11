// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The Poisson density kernel of R 4.5.2: follows src/nmath/dpois.c (dpois_raw).

use super::dpq::{d0, d1, d_exp};
use super::gamma::{ebd0, lgammafn, stirlerr};
use super::super::{DBL_MIN, M_2PI};
use super::Glibc;

/// dpois_raw(x, lambda, give_log): x >= 0, not necessarily an integer.
pub fn dpois_raw(x: f64, lambda: f64, give_log: bool) -> f64 {
    const M_SQRT_2PI: f64 = 2.50662827463100050241576528481104525301;
    const X_LRG: f64 = 2.86111748575702815380240589208115399625e+307;
    if lambda == 0. { return if x == 0. { d1(give_log) } else { d0(give_log) }; }
    if !lambda.is_finite() { return d0(give_log); }
    if x < 0. { return d0(give_log); }
    if x <= lambda * DBL_MIN { return d_exp(give_log, -lambda); }
    if lambda < x * DBL_MIN {
        if !x.is_finite() { return d0(give_log); }
        return d_exp(give_log, -lambda + x * lambda.glibc_ln() - lgammafn(x + 1.));
    }
    let (yh, mut yl) = ebd0(x, lambda);
    yl += stirlerr(x);
    let lrg_x = x >= X_LRG;
    let r = if lrg_x { M_SQRT_2PI * x.sqrt() } else { M_2PI * x };
    if give_log {
        -yl - yh - if lrg_x { r.glibc_ln() } else { 0.5 * r.glibc_ln() }
    } else {
        (-yl).glibc_exp() * (-yh).glibc_exp() / if lrg_x { r } else { r.sqrt() }
    }
}
