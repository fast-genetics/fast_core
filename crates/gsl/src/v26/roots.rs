// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The one-dimensional root finders of GSL 2.6 that GEMMA calls: Brent's bracketing solver
//! (roots/brent.c under roots/fsolver.c), Newton's method (roots/newton.c under
//! roots/fdfsolver.c) and the two stopping tests (roots/convergence.c).
//!
//! A solver is a struct that holds what `gsl_root_fsolver` (or `gsl_root_fdfsolver`) and its
//! state hold. The functions are closures, called at the points and in the order of the C
//! code, and as often. Where the C code calls the error handler and returns a code, the
//! method returns that code (every `Status` other than `Success` and `Continue` stands for
//! one call of the handler); GEMMA turns the handler off around its solvers and goes on by
//! the code.
//!
//! The answer key (tests/fixtures/v26_brent.txt and the like, made by
//! validation/gsl/gen_roots.c) drives the solvers of the library inside the generator on
//! functions of exact arithmetic and records every step: the code, the root, the bracket,
//! the whole state and the points the function was called at.
use super::Status;

const DBL_EPSILON: f64 = 2.2204460492503131e-16;

/// `gsl_finite` (sys/infnan.c): `y - y == 0`.
#[inline(always)]
fn finite(y: f64) -> bool { y - y == 0.0 }
#[inline(always)]
fn fabs(x: f64) -> f64 { x.abs() }

/// `gsl_root_fsolver` with `gsl_root_fsolver_brent`.
///
/// The library allocates the solver without setting its numbers; here they start as zeros.
#[derive(Clone, Debug, Default)]
pub struct Brent {
    a: f64, b: f64, c: f64, d: f64, e: f64,
    fa: f64, fb: f64, fc: f64,
    root: f64, x_lower: f64, x_upper: f64,
}

impl Brent {
    /// `gsl_root_fsolver_alloc(gsl_root_fsolver_brent)`.
    pub fn new() -> Brent { Brent::default() }

    /// `gsl_root_fsolver_set` (roots/fsolver.c) and `brent_init` (roots/brent.c).
    ///
    /// With `x_lower > x_upper` nothing is set and `Einval` is returned. Otherwise the root is
    /// the middle and `f` is called at `x_lower`, then at `x_upper`. A value that is not
    /// finite ends the call at once with `Ebadfunc`: the second point is then not tried and
    /// the state stays what it was. End points whose values are both above or both below
    /// zero give `Einval` after the state is set, so that `iterate` can still be called.
    pub fn set(&mut self, mut f: impl FnMut(f64) -> f64, x_lower: f64, x_upper: f64) -> Status {
        if x_lower > x_upper { return Status::Einval; }
        self.root = 0.5 * (x_lower + x_upper);
        self.x_lower = x_lower;
        self.x_upper = x_upper;
        // brent_init
        self.root = 0.5 * (x_lower + x_upper);
        let f_lower = f(x_lower);
        if !finite(f_lower) { return Status::Ebadfunc; }
        let f_upper = f(x_upper);
        if !finite(f_upper) { return Status::Ebadfunc; }
        self.a = x_lower;
        self.fa = f_lower;
        self.b = x_upper;
        self.fb = f_upper;
        self.c = x_upper;
        self.fc = f_upper;
        self.d = x_upper - x_lower;
        self.e = x_upper - x_lower;
        if (f_lower < 0.0 && f_upper < 0.0) || (f_lower > 0.0 && f_upper > 0.0) { return Status::Einval; }
        Status::Success
    }

    /// `gsl_root_fsolver_iterate`: `brent_iterate` of roots/brent.c, one step.
    ///
    /// `f` is called once, at the new point, unless the step ends before it (the value at
    /// the best point is 0, or the bracket is as narrow as the tolerance of half an ulp of
    /// the best point allows: then the root and the bracket are set and nothing else
    /// changes). A value that is not finite gives `Ebadfunc` and leaves the solver as it was
    /// before the step.
    pub fn iterate(&mut self, mut f: impl FnMut(f64) -> f64) -> Status {
        let mut ac_equal = false;
        let (mut a, mut b, mut c) = (self.a, self.b, self.c);
        let (mut fa, mut fb, mut fc) = (self.fa, self.fb, self.fc);
        let (mut d, mut e) = (self.d, self.e);
        if (fb < 0.0 && fc < 0.0) || (fb > 0.0 && fc > 0.0) {
            ac_equal = true;
            c = a;
            fc = fa;
            d = b - a;
            e = b - a;
        }
        if fabs(fc) < fabs(fb) {
            ac_equal = true;
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 0.5 * DBL_EPSILON * fabs(b);
        let m = 0.5 * (c - b);
        if fb == 0.0 {
            self.root = b;
            self.x_lower = b;
            self.x_upper = b;
            return Status::Success;
        }
        if fabs(m) <= tol {
            self.root = b;
            if b < c { self.x_lower = b; self.x_upper = c; } else { self.x_lower = c; self.x_upper = b; }
            return Status::Success;
        }
        if fabs(e) < tol || fabs(fa) <= fabs(fb) {
            // bisection
            d = m;
            e = m;
        } else {
            // inverse cubic interpolation
            let mut p;
            let mut q;
            let s = fb / fa;
            if ac_equal {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                q = fa / fc;
                let r = fb / fc;
                p = s * (2.0 * m * q * (q - r) - (b - a) * (r - 1.0));
                q = (q - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if p > 0.0 { q = -q; } else { p = -p; }
            let (u, v) = (3.0 * m * q - fabs(tol * q), fabs(e * q));
            // GSL_MIN(u, v)
            let least = if u < v { u } else { v };
            if 2.0 * p < least {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = m;
            }
        }
        a = b;
        fa = fb;
        if fabs(d) > tol { b += d; } else { b += if m > 0.0 { tol } else { -tol }; }
        fb = f(b);
        if !finite(fb) { return Status::Ebadfunc; }
        self.a = a;
        self.b = b;
        self.c = c;
        self.d = d;
        self.e = e;
        self.fa = fa;
        self.fb = fb;
        self.fc = fc;
        self.root = b;
        if (fb < 0.0 && fc < 0.0) || (fb > 0.0 && fc > 0.0) { c = a; }
        if b < c { self.x_lower = b; self.x_upper = c; } else { self.x_lower = c; self.x_upper = b; }
        Status::Success
    }

    /// `gsl_root_fsolver_root`.
    pub fn root(&self) -> f64 { self.root }
    /// `gsl_root_fsolver_x_lower`.
    pub fn x_lower(&self) -> f64 { self.x_lower }
    /// `gsl_root_fsolver_x_upper`.
    pub fn x_upper(&self) -> f64 { self.x_upper }
    /// `brent_state_t`: a, b, c, d, e, fa, fb, fc (what the answer key compares after every step).
    pub fn state(&self) -> [f64; 8] { [self.a, self.b, self.c, self.d, self.e, self.fa, self.fb, self.fc] }
}

/// `gsl_root_fdfsolver` with `gsl_root_fdfsolver_newton`.
///
/// The library allocates the solver without setting its numbers; here they start as zeros.
#[derive(Clone, Debug, Default)]
pub struct Newton { f: f64, df: f64, root: f64 }

impl Newton {
    /// `gsl_root_fdfsolver_alloc(gsl_root_fdfsolver_newton)`.
    pub fn new() -> Newton { Newton::default() }

    /// `gsl_root_fdfsolver_set` (roots/fdfsolver.c) and `newton_init` (roots/newton.c): `f` is
    /// called at `root`, then `df`. Always `Success`; the values are not looked at.
    pub fn set(&mut self, mut f: impl FnMut(f64) -> f64, mut df: impl FnMut(f64) -> f64, root: f64) -> Status {
        self.root = root;
        self.f = f(root);
        self.df = df(root);
        Status::Success
    }

    /// `gsl_root_fdfsolver_iterate`: `newton_iterate` of roots/newton.c, one step. `fdf`
    /// returns the value and the derivative.
    ///
    /// With a derivative of 0 from the step before, `Ezerodiv` and nothing is changed or
    /// called. Otherwise the root moves, `fdf` is called there once and both of its results
    /// are kept; a value that is not finite gives `Ebadfunc` (the value is looked at before
    /// the derivative) with the root already moved.
    pub fn iterate(&mut self, mut fdf: impl FnMut(f64) -> (f64, f64)) -> Status {
        if self.df == 0.0 { return Status::Ezerodiv; }
        // the NaN of an invalid division or difference with x86-64's sign on every processor:
        // the root goes on to the caller's function
        let q = x86_nan(self.f / self.df, self.f, self.df);
        let root_new = x86_nan(self.root - q, self.root, q);
        self.root = root_new;
        let (f_new, df_new) = fdf(root_new);
        self.f = f_new;
        self.df = df_new;
        if !finite(f_new) { return Status::Ebadfunc; }
        if !finite(df_new) { return Status::Ebadfunc; }
        Status::Success
    }

    /// `gsl_root_fdfsolver_root`.
    pub fn root(&self) -> f64 { self.root }
    /// `newton_state_t`: f and df at the root (what the answer key compares after every step).
    pub fn state(&self) -> [f64; 2] { [self.f, self.df] }
}

/// `gsl_root_test_interval` (roots/convergence.c): `Success` when the bracket is narrower
/// than `epsabs + epsrel * min(|x_lower|, |x_upper|)` (the minimum taken as 0 when the
/// bracket holds 0), else `Continue`. A negative tolerance gives `Ebadtol`, a lower bound
/// above the upper one `Einval`.
pub fn test_interval(x_lower: f64, x_upper: f64, epsabs: f64, epsrel: f64) -> Status {
    let abs_lower = fabs(x_lower);
    let abs_upper = fabs(x_upper);
    if epsrel < 0.0 { return Status::Ebadtol; }
    if epsabs < 0.0 { return Status::Ebadtol; }
    if x_lower > x_upper { return Status::Einval; }
    let min_abs = if (x_lower > 0.0 && x_upper > 0.0) || (x_lower < 0.0 && x_upper < 0.0) {
        // GSL_MIN_DBL(abs_lower, abs_upper)
        if abs_lower < abs_upper { abs_lower } else { abs_upper }
    } else { 0.0 };
    let tolerance = epsabs + epsrel * min_abs;
    if fabs(x_upper - x_lower) < tolerance { return Status::Success; }
    Status::Continue
}

/// `gsl_root_test_delta` (roots/convergence.c): `Success` when `|x1 - x0|` is below
/// `epsabs + epsrel * |x1|` or the two are equal, else `Continue`. A negative tolerance gives
/// `Ebadtol`.
pub fn test_delta(x1: f64, x0: f64, epsabs: f64, epsrel: f64) -> Status {
    let tolerance = epsabs + epsrel * fabs(x1);
    if epsrel < 0.0 { return Status::Ebadtol; }
    if epsabs < 0.0 { return Status::Ebadtol; }
    if fabs(x1 - x0) < tolerance || x1 == x0 { return Status::Success; }
    Status::Continue
}

/// `r`, the result of an operation on `a` and `b`, with the NaN x86-64 gives: an operand that
/// is a NaN made quiet (the first one first), else the negative default NaN.
#[inline]
fn x86_nan(r: f64, a: f64, b: f64) -> f64 {
    if !r.is_nan() { r }
    else if a.is_nan() { f64::from_bits(a.to_bits() | 0x0008_0000_0000_0000) }
    else if b.is_nan() { f64::from_bits(b.to_bits() | 0x0008_0000_0000_0000) }
    else { f64::from_bits(0xfff8_0000_0000_0000) }
}
