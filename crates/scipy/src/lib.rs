// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Functions of `scipy.stats` as scipy 1.15.0 computes them on Linux x86-64 (with numpy 2.4.3),
//! bit for bit and on every platform: `chi2.sf`, `chi2.isf`, `norm.sf`, `norm.isf`,
//! `norm.pdf`, `t.sf`, with `loc = 0` and `scale = 1`, for one float64 argument at a time.
//!
//! Each public function follows the generic method of `rv_continuous`
//! (`scipy/stats/_distn_infrastructure.py`: the check of the shape parameter, `(x - loc) /
//! scale`, the support, what is returned outside it and for NaN), then the distribution's own
//! `_sf`, `_isf` or `_pdf` (`_continuous_distns.py`), then the special function that does the
//! work, ported operation for operation from scipy's C/C++:
//!
//! | function | scipy calls | ported from |
//! |---|---|---|
//! | `chi2_sf` | `chdtrc(df, x)` = `igamc(df/2, x/2)` | cephes (`xsf/cephes/chdtr.h`, `igam.h`) |
//! | `chi2_isf` | `chdtri(df, p)` = `2 igamci(df/2, p)` | cephes (`chdtr.h`, `igami.h`) |
//! | `norm_sf` | `ndtr(-x)` | cephes (`ndtr.h`) |
//! | `norm_isf` | `-ndtri(q)` | cephes (`ndtri.h`) |
//! | `norm_pdf` | `np.exp(-x**2/2.0) / np.sqrt(2*np.pi)` | numpy, with the C library's `exp` |
//! | `t_sf` | `stdtr(df, -x)` = `cdft_which1` → `cumt` → `bratio` | cdflib (`special/cdflib.c`) |
//!
//! The conda-forge build of scipy 1.15.0 contains no fused multiply-add instruction, so no
//! product is fused here. The C library's `exp`, `log`, `pow`, `log1p` and `sin` are those of
//! `fast_libm` (glibc 2.39). The answer key is `tests/fixtures/stats_*.tsv`, made by
//! `tests/fixtures/stats_gen.py` with the pinned scipy (whose C library was glibc 2.36: on
//! every input of the key, its results and those of glibc 2.39 lead to the same bits).
//!
//! A NaN result is the NaN scipy returns (`0x7ff8000000000000`, positive), except the one
//! that `chi2.isf` computes for df = +inf, which is x86-64's default NaN (negative), as in
//! scipy. Warnings and error flags (`sf_error`, numpy's floating-point warnings) are not
//! reproduced.

mod cdflib;
mod cephes;
mod igam_coeff;

/// The special functions themselves (`scipy.special.<name>`), for comparison stage by stage.
pub mod special {
    pub use crate::cdflib::stdtr;
    pub use crate::cephes::{chdtrc, chdtri, igam, igamc, igamci, igami, ndtr, ndtri};
}

/// The NaN that x86-64 gives for an invalid operation (0 * inf, inf - inf): its sign is set.
const X86_DEFAULT_NAN: f64 = f64::from_bits(0xfff8_0000_0000_0000);

/// `scipy.stats.chi2.sf(x, df)`: P(X > x) for X chi-squared with df degrees of freedom.
///
/// NaN for df <= 0, df NaN or x NaN; 1 for x <= 0; 0 for x = +inf; else `chdtrc(df, x)`.
pub fn chi2_sf(x: f64, df: f64) -> f64 {
    let x = (x - 0.0) / 1.0;
    if !(df > 0.) || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 1.0;
    }
    if x < f64::INFINITY {
        return cephes::chdtrc(df, x);
    }
    0.0
}

/// `scipy.stats.chi2.isf(p, df)`: the x with P(X > x) = p.
///
/// NaN for df <= 0 or NaN, and for p NaN, negative or above 1; 0 for p = 1; +inf for p = 0
/// (and -0); else `chdtri(df, p)`. A NaN that arises inside `chdtri` (df = +inf) is x86-64's
/// default NaN, whose sign is set, as scipy returns it.
pub fn chi2_isf(p: f64, df: f64) -> f64 {
    if !(df > 0.) {
        return f64::NAN;
    }
    if (0. < p) && (p < 1.) {
        let r = cephes::chdtri(df, p) * 1.0 + 0.0;
        return if r.is_nan() { X86_DEFAULT_NAN } else { r };
    }
    if p == 1. {
        return 0.0 * 1.0 + 0.0;
    }
    if p == 0. {
        return f64::INFINITY;
    }
    f64::NAN
}

/// `scipy.stats.norm.sf(x)`: P(Z > x) for Z standard normal.
///
/// NaN for NaN; 1 for -inf; 0 for +inf; else `ndtr(-x)`.
pub fn norm_sf(x: f64) -> f64 {
    let x = (x - 0.0) / 1.0;
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= f64::NEG_INFINITY {
        return 1.0;
    }
    if x < f64::INFINITY {
        return cephes::ndtr(-x);
    }
    0.0
}

/// `scipy.stats.norm.isf(q)`: the x with P(Z > x) = q.
///
/// NaN for q NaN, negative or above 1; -inf for q = 1; +inf for q = 0; else `-ndtri(q)`
/// (with `* 1 + 0`, which makes the -0 of q = 0.5 a +0).
pub fn norm_isf(q: f64) -> f64 {
    if (0. < q) && (q < 1.) {
        return -cephes::ndtri(q) * 1.0 + 0.0;
    }
    if q == 1. {
        return f64::NEG_INFINITY;
    }
    if q == 0. {
        return f64::INFINITY;
    }
    f64::NAN
}

/// `scipy.stats.norm.pdf(x)`: `exp(-x*x/2) / sqrt(2 pi)`, NaN for NaN, 0 for ±inf.
pub fn norm_pdf(x: f64) -> f64 {
    let x = (x - 0.0) / 1.0;
    if x.is_nan() {
        return f64::NAN;
    }
    let c = (2.0 * std::f64::consts::PI).sqrt();
    fast_libm::exp(-(x * x) / 2.0) / c / 1.0
}

/// `scipy.stats.t.sf(x, df)`: P(T > x) for T Student's t with df degrees of freedom.
///
/// NaN for df <= 0, df NaN or x NaN; 1 for x = -inf; 0 for x = +inf; else `stdtr(df, -x)`
/// (cdflib's `cumt`, TOMS 708's incomplete beta function).
pub fn t_sf(x: f64, df: f64) -> f64 {
    let x = (x - 0.0) / 1.0;
    if !(df > 0.) || x.is_nan() {
        return f64::NAN;
    }
    if x <= f64::NEG_INFINITY {
        return 1.0;
    }
    if x < f64::INFINITY {
        return cdflib::stdtr(df, -x);
    }
    0.0
}
