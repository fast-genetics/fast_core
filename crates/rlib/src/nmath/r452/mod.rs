// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The chi-squared family of R 4.5.2 running on glibc 2.31 (x86-64), for a tool whose original
//! is that R: `pchisq`, `qchisq`, `dchisq` and the gamma functions under them, the noncentral
//! `pnchisq` and `qnchisq` (what `pchisq(, ncp=)` and `qchisq(, ncp=)` call, also for
//! `ncp = 0`), and `pcauchy`.
//!
//! The functions of the parent module follow R 4.3.3 on glibc 2.39 and stay as they are. Two
//! things differ here: R 4.4 rewrote `stirlerr` (which `dpois_raw`, and through it `pgamma`
//! and `dgamma`, call) and moved the limit below which `pnorm` is zero, and glibc 2.31 has
//! another `log1p` and `expm1` ([`fast_libm::v231`]). The files of this module are copies of
//! the parent's with those changes; `pnchisq`, `qnchisq` and `pcauchy` are new, and so are
//! (0.19.0) `dbeta`, `lbeta` (with the `bd0` of R 4.4) and `qnchisq_log` (`log.p = TRUE`).
mod dbeta;
mod dpois;
mod gamma;
mod pgamma;
mod pnchisq;
mod pnorm;
mod qgamma;

pub use dbeta::{dbeta, lbeta};
pub use dpois::dpois_raw;
pub use gamma::{gammafn, lgammacor, lgammafn, stirlerr};
pub use pgamma::{dgamma, lgamma1p, log1pmx, logspace_add, logspace_sub, pchisq, pgamma};
pub use pnchisq::{expl, pnchisq, pnchisq_raw, qnchisq, qnchisq_log};
pub use pnorm::{dnorm, pnorm, pnorm_both, qnorm};
pub use qgamma::{qchisq, qgamma};

/// The maths functions of glibc 2.31 under the names the copied files call: `exp`, `log` and
/// `pow` give the bits of 2.39 ([`fast_libm`]), `log1p` and `expm1` do not.
pub(crate) trait Glibc {
    fn glibc_exp(self) -> f64;
    fn glibc_ln(self) -> f64;
    fn glibc_ln_1p(self) -> f64;
    fn glibc_exp_m1(self) -> f64;
}
impl Glibc for f64 {
    #[inline]
    fn glibc_exp(self) -> f64 { fast_libm::exp(self) }
    #[inline]
    fn glibc_ln(self) -> f64 { fast_libm::log(self) }
    #[inline]
    fn glibc_ln_1p(self) -> f64 { fast_libm::v231::log1p(self) }
    #[inline]
    fn glibc_exp_m1(self) -> f64 { fast_libm::v231::expm1(self) }
}

/// The macros of dpq.h, as in the parent module, on this module's maths functions.
pub(crate) mod dpq {
    use super::super::M_LN2;
    use super::Glibc;
    pub fn d0(lg: bool) -> f64 { if lg { f64::NEG_INFINITY } else { 0. } }
    pub fn d1(lg: bool) -> f64 { if lg { 0. } else { 1. } }
    pub fn dt0(lower: bool, lg: bool) -> f64 { if lower { d0(lg) } else { d1(lg) } }
    pub fn dt1(lower: bool, lg: bool) -> f64 { if lower { d1(lg) } else { d0(lg) } }
    pub fn d_lval(lower: bool, p: f64) -> f64 { if lower { p } else { 0.5 - p + 0.5 } }
    pub fn d_cval(lower: bool, p: f64) -> f64 { if lower { 0.5 - p + 0.5 } else { p } }
    pub fn d_exp(lg: bool, x: f64) -> f64 { if lg { x } else { x.glibc_exp() } }
    pub fn d_log(lg: bool, p: f64) -> f64 { if lg { p } else { p.glibc_ln() } }
    /// log(1 - exp(x)) for x <= 0.
    pub fn log1_exp(x: f64) -> f64 { if x > -M_LN2 { (-x.glibc_exp_m1()).glibc_ln() } else { (-x.glibc_exp()).glibc_ln_1p() } }
    pub fn d_lexp(lg: bool, x: f64) -> f64 { if lg { log1_exp(x) } else { (-x).glibc_ln_1p() } }
    pub fn dt_qiv(lower: bool, lg: bool, p: f64) -> f64 {
        if lg { if lower { p.glibc_exp() } else { -p.glibc_exp_m1() } } else { d_lval(lower, p) }
    }
    pub fn dt_civ(lower: bool, lg: bool, p: f64) -> f64 {
        if lg { if lower { -p.glibc_exp_m1() } else { p.glibc_exp() } } else { d_cval(lower, p) }
    }
    pub fn dt_log(lower: bool, lg: bool, p: f64) -> f64 { if lower { d_log(lg, p) } else { d_lexp(lg, p) } }
    pub fn dt_clog(lower: bool, lg: bool, p: f64) -> f64 { if lower { d_lexp(lg, p) } else { d_log(lg, p) } }
}

/// dchisq(x, df, give_log) (dchisq.c).
pub fn dchisq(x: f64, df: f64, give_log: bool) -> f64 { dgamma(x, df / 2., 2., give_log) }

/// pcauchy(x, location, scale, lower_tail, log_p) (pcauchy.c, the branch without `atanpi`,
/// which glibc 2.31 does not have).
pub fn pcauchy(x: f64, location: f64, scale: f64, lower_tail: bool, log_p: bool) -> f64 {
    use super::M_PI;
    if let Some(v) = super::nan_in(&[x, location, scale]) { return v; }
    if scale <= 0. { return f64::NAN; }
    let mut x = (x - location) / scale;
    if x.is_nan() { return f64::NAN; }
    if !x.is_finite() {
        return if x < 0. { dpq::dt0(lower_tail, log_p) } else { dpq::dt1(lower_tail, log_p) };
    }
    if !lower_tail { x = -x; }
    let val = |p: f64| if log_p { p.glibc_ln() } else { p };
    if x.abs() > 1. {
        let y = fast_libm::v231::atan(1. / x) / M_PI;
        if x > 0. { if log_p { (-y).glibc_ln_1p() } else { 0.5 - y + 0.5 } } else { val(-y) }
    } else {
        val(0.5 + fast_libm::v231::atan(x) / M_PI)
    }
}
