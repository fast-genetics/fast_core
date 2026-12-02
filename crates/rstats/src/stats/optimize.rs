// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `optimize` and `optim(method = "Brent")` of R 4.3.3: Brent's minimiser without derivatives
//! (src/library/stats/src/optimize.c, `Brent_fmin`, `fcn1`, `do_fmin`;
//! src/library/stats/R/optimize.R and optim.R), operation for operation.
//!
//! R 4.5 changed `fcn1`: an objective value of -Inf there becomes -DBL_MAX. This is R 4.3.3's,
//! where every value that is not finite becomes DBL_MAX; a port that follows R 4.5 needs the
//! other one beside this.
use super::Warned;
use fast_libm::Glibc;

/// `Brent_fmin(ax, bx, f, tol)`: the x in [ax, bx] at which `f` is least, by golden-section
/// search and successive parabolic interpolation.
pub fn brent_fmin<F: FnMut(f64) -> f64>(ax: f64, bx: f64, mut f: F, tol: f64) -> f64 {
    let c = (3. - 5f64.sqrt()) * 0.5;
    let eps = f64::EPSILON.sqrt();
    let (mut a, mut b) = (ax, bx);
    let mut v = a + c * (b - a);
    let mut w = v;
    let mut x = v;
    let mut d = 0.0f64;
    let mut e = 0.0f64;
    let mut fx = f(x);
    let mut fv = fx;
    let mut fw = fx;
    let tol3 = tol / 3.;
    loop {
        let xm = (a + b) * 0.5;
        let tol1 = eps * x.abs() + tol3;
        let t2 = tol1 * 2.;
        if (x - xm).abs() <= t2 - (b - a) * 0.5 { break; }
        let mut p = 0.0f64;
        let mut q = 0.0f64;
        let mut r = 0.0f64;
        if e.abs() > tol1 {
            r = (x - w) * (fx - fv);
            q = (x - v) * (fx - fw);
            p = (x - v) * q - (x - w) * r;
            q = (q - r) * 2.;
            if q > 0. { p = -p; } else { q = -q; }
            r = e;
            e = d;
        }
        let u;
        if p.abs() >= (q * 0.5 * r).abs() || p <= q * (a - x) || p >= q * (b - x) {
            e = if x < xm { b - x } else { a - x };
            d = c * e;
        } else {
            d = p / q;
            let uu = x + d;
            if uu - a < t2 || b - uu < t2 {
                d = tol1;
                if x >= xm { d = -d; }
            }
        }
        if d.abs() >= tol1 { u = x + d; } else if d > 0. { u = x + tol1; } else { u = x - tol1; }
        let fu = f(u);
        if fu <= fx {
            if u < x { b = x; } else { a = x; }
            v = w; w = x; x = u;
            fv = fw; fw = fx; fx = fu;
        } else {
            if u < x { a = u; } else { b = u; }
            if fu <= fw || w == x {
                v = w; fv = fw;
                w = u; fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u; fv = fu;
            }
        }
    }
    x
}

/// What `optimize` returns: `minimum` (or `maximum`) and `objective`.
#[derive(Clone, Debug, PartialEq)]
pub struct Optimize { pub x: f64, pub objective: f64 }

/// The default tolerance of `optimize`, `.Machine$double.eps^0.25`.
pub fn optimize_tol() -> f64 { f64::EPSILON.glibc_powf(0.25) }

/// `optimize(f, lower = lower, upper = upper, maximum = maximum, tol = tol)`. A value of `f`
/// that is not finite is taken as DBL_MAX, with R's warning each time (`fcn1`). `objective` is
/// `f` at the result, one more call, as in R.
pub fn optimize<F: FnMut(f64) -> f64>(mut f: F, lower: f64, upper: f64, maximum: bool, tol: f64) -> Warned<Result<Optimize, String>> {
    let mut warnings = Vec::new();
    if !lower.is_finite() { return Warned { value: Err("invalid 'xmin' value".into()), warnings }; }
    if !upper.is_finite() { return Warned { value: Err("invalid 'xmax' value".into()), warnings }; }
    if lower >= upper { return Warned { value: Err("'xmin' not less than 'xmax'".into()), warnings }; }
    if !tol.is_finite() || tol <= 0.0 { return Warned { value: Err("invalid 'tol' value".into()), warnings }; }
    let x = brent_fmin(lower, upper, |arg| {
        let v = if maximum { -f(arg) } else { f(arg) };
        if !v.is_finite() { warnings.push("NA/Inf replaced by maximum positive value".to_string()); f64::MAX } else { v }
    }, tol);
    let objective = f(x);
    Warned { value: Ok(Optimize { x, objective }), warnings }
}

/// `optim(par, fn, method = "Brent", lower, upper, control = list(fnscale, reltol))` without the
/// hessian: `par` and `value` (counts are NA, convergence 0). `npar` is the length of `par`.
pub fn optim_brent<F: FnMut(f64) -> f64>(npar: usize, mut f: F, lower: f64, upper: f64, fnscale: f64, reltol: f64) -> Warned<Result<Optimize, String>> {
    if npar > 1 { return Warned::quiet(Err("method = \"Brent\" is only available for one-dimensional optimization".into())); }
    if !lower.is_finite() || !upper.is_finite() { return Warned::quiet(Err("'lower' and 'upper' must be finite values".into())); }
    let r = optimize(|p| f(p) / fnscale, lower, upper, false, reltol);
    Warned { value: r.value.map(|o| Optimize { x: o.x, objective: o.objective * fnscale }), warnings: r.warnings }
}
