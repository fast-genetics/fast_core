// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The distribution functions of GSL 2.6 that GEMMA calls (`cdf/`), in the library's order of
//! operations: the upper tail of the chi-square distribution and its inverse, the upper tail
//! of the F distribution, and the lower tail of the normal distribution.
//!
//! Each function returns what the C function returns when the error handler does not stop
//! the program. The form ending in `_e` also gives the [`Errors`] of the call: GSL's default
//! handler aborts at the first error, and GEMMA's own handler ends the program there too.
//! With degrees of freedom above 0 and x of at least 0 the only error met in the key is
//! `GSL_EMAXITER` of a series or continued fraction that did not converge.
use super::sf::{self, GSL_NAN};
use super::Errors;
use fast_libm::{exp, log};

const DBL_EPSILON: f64 = 2.2204460492503131e-16;
const DBL_MIN: f64 = 2.2250738585072014e-308;
const M_SQRT2: f64 = 1.41421356237309504880168872421;
const M_SQRT1_2: f64 = 0.70710678118654752440084436210;
const M_2_SQRTPI: f64 = 1.12837916709551257389615890312;

/// `log1p` of the C library.
#[inline(always)]
fn log1p(x: f64) -> f64 { fast_libm::v231::log1p(x) }
#[inline(always)]
fn fabs(x: f64) -> f64 { x.abs() }

// ---------------------------------------------------------------------------------------
// cdf/gamma.c, cdf/chisq.c

/// `gsl_cdf_gamma_Q` of cdf/gamma.c.
fn gamma_q(x: f64, a: f64, b: f64, e: &mut Errors) -> f64 {
    let y = x / b;
    if x <= 0.0 { return 1.0; }
    if y < a { 1.0 - sf::gamma_inc_p(a, y, e) } else { sf::gamma_inc_q(a, y, e) }
}

/// `gsl_cdf_chisq_Q(x, nu)` of cdf/chisq.c: the probability that a chi-square variable with
/// nu degrees of freedom exceeds x, with the errors of the call.
pub fn chisq_q_e(x: f64, nu: f64) -> (f64, Errors) {
    let mut e = Errors::default();
    let q = gamma_q(x, nu / 2.0, 2.0, &mut e);
    (q, e)
}

/// `gsl_cdf_chisq_Q(x, nu)` of cdf/chisq.c: the probability that a chi-square variable with
/// nu degrees of freedom exceeds x.
pub fn chisq_q(x: f64, nu: f64) -> f64 { chisq_q_e(x, nu).0 }

// ---------------------------------------------------------------------------------------
// cdf/gaussinv.c

/// `rat_eval` of cdf/rat_eval.h.
fn rat_eval(a: &[f64; 8], b: &[f64; 8], x: f64) -> f64 {
    let mut u = a[7];
    for i in (1..8).rev() { u = x * u + a[i - 1]; }
    let mut v = b[7];
    for j in (1..8).rev() { v = x * v + b[j - 1]; }
    u / v
}

/// `small` of cdf/gaussinv.c.
fn small(q: f64) -> f64 {
    const A: [f64; 8] = [
        3.387132872796366608, 133.14166789178437745, 1971.5909503065514427, 13731.693765509461125,
        45921.953931549871457, 67265.770927008700853, 33430.575583588128105, 2509.0809287301226727,
    ];
    const B: [f64; 8] = [
        1.0, 42.313330701600911252, 687.1870074920579083, 5394.1960214247511077,
        21213.794301586595867, 39307.89580009271061, 28729.085735721942674, 5226.495278852854561,
    ];
    let r = 0.180625 - q * q;
    q * rat_eval(&A, &B, r)
}

/// `intermediate` of cdf/gaussinv.c.
fn intermediate(r: f64) -> f64 {
    const A: [f64; 8] = [
        1.42343711074968357734, 4.6303378461565452959, 5.7694972214606914055, 3.64784832476320460504,
        1.27045825245236838258, 0.24178072517745061177, 0.0227238449892691845833, 7.7454501427834140764e-4,
    ];
    const B: [f64; 8] = [
        1.0, 2.05319162663775882187, 1.6763848301838038494, 0.68976733498510000455,
        0.14810397642748007459, 0.0151986665636164571966, 5.475938084995344946e-4, 1.05075007164441684324e-9,
    ];
    rat_eval(&A, &B, r - 1.6)
}

/// `tail` of cdf/gaussinv.c.
fn tail(r: f64) -> f64 {
    const A: [f64; 8] = [
        6.6579046435011037772, 5.4637849111641143699, 1.7848265399172913358, 0.29656057182850489123,
        0.026532189526576123093, 0.0012426609473880784386, 2.71155556874348757815e-5, 2.01033439929228813265e-7,
    ];
    const B: [f64; 8] = [
        1.0, 0.59983220655588793769, 0.13692988092273580531, 0.0148753612908506148525,
        7.868691311456132591e-4, 1.8463183175100546818e-5, 1.4215117583164458887e-7, 2.04426310338993978564e-15,
    ];
    rat_eval(&A, &B, r - 5.0)
}

/// `gsl_cdf_ugaussian_Qinv(Q)` of cdf/gaussinv.c: the x that a standard normal variable
/// exceeds with probability Q.
pub fn ugaussian_qinv(q: f64) -> f64 {
    let dq = q - 0.5;
    if q == 1.0 {
        return f64::NEG_INFINITY;
    } else if q == 0.0 {
        return f64::INFINITY;
    }
    if fabs(dq) <= 0.425 {
        let x = small(dq);
        return -x;
    }
    let pp = if q < 0.5 { q } else { 1.0 - q };
    let r = (-log(pp)).sqrt();
    let x = if r <= 5.0 { intermediate(r) } else { tail(r) };
    if q < 0.5 { x } else { -x }
}

// ---------------------------------------------------------------------------------------
// randist/gamma.c, cdf/gammainv.c, cdf/chisqinv.c

/// `gsl_ran_gamma_pdf(x, a, 1.0)` of randist/gamma.c.
fn ran_gamma_pdf_1(x: f64, a: f64, e: &mut Errors) -> f64 {
    if x < 0.0 {
        0.0
    } else if x == 0.0 {
        if a == 1.0 { 1.0 } else { 0.0 }
    } else if a == 1.0 {
        exp(-x)
    } else {
        let lngamma = sf::lngamma(a, e);
        exp((a - 1.0) * log(x) - x - lngamma)
    }
}

/// `gsl_cdf_gamma_Qinv` of cdf/gammainv.c.
fn gamma_qinv(q: f64, a: f64, b: f64, e: &mut Errors) -> f64 {
    let mut x;
    if q == 1.0 {
        return 0.0;
    } else if q == 0.0 {
        return f64::INFINITY;
    }
    if q < 0.05 {
        x = -log(q) + sf::lngamma(a, e);
    } else if q > 0.95 {
        let lg = sf::lngamma(a, e);
        let l1 = log1p(-q);
        // of two NaNs (Q above 1 and a of 0) the compiled original keeps the second
        x = exp(if l1.is_nan() { l1 } else { lg + l1 } / a);
    } else {
        let xg = ugaussian_qinv(q);
        x = if xg < -0.5 * a.sqrt() { a } else { a.sqrt() * xg + a };
    }
    let mut n: u32 = 0;
    loop {
        let dq = q - gamma_q(x, a, 1.0, e);
        let phi = ran_gamma_pdf_1(x, a, e);
        if dq == 0.0 { break; }
        let was = n;
        n += 1;
        if was > 32 { break; }
        let m = 2.0 * fabs(dq / x);
        let lambda = -dq / if m > phi { m } else { phi };
        let step0 = lambda;
        let step1 = -((a - 1.0) / x - 1.0) * lambda * lambda / 4.0;
        let mut step = step0;
        if fabs(step1) < 0.5 * fabs(step0) { step += step1; }
        if x + step > 0.0 { x += step; } else { x /= 2.0; }
        if !(fabs(step0) > 1e-10 * x) { break; }
    }
    b * x
}

/// `gsl_cdf_chisq_Qinv(Q, nu)` of cdf/chisqinv.c: the x that a chi-square variable with nu
/// degrees of freedom exceeds with probability Q, with the errors of the call.
///
/// The inverse is a fixed-point iteration that the library ends after 34 steps whether it
/// has converged or not, and without telling: for a Q below about 1e-300 with one degree of
/// freedom the value returned is not the quantile.
///
/// # Panics
/// With nu / 2 within 0.015 of a negative integer below -1 (see [`super::sf`]).
pub fn chisq_qinv_e(q: f64, nu: f64) -> (f64, Errors) {
    let mut e = Errors::default();
    let x = gamma_qinv(q, nu / 2.0, 2.0, &mut e);
    (x, e)
}

/// `gsl_cdf_chisq_Qinv(Q, nu)` of cdf/chisqinv.c: the value of [`chisq_qinv_e`].
pub fn chisq_qinv(q: f64, nu: f64) -> f64 { chisq_qinv_e(q, nu).0 }

// ---------------------------------------------------------------------------------------
// cdf/beta_inc.c, cdf/fdist.c

/// `beta_cont_frac` of cdf/beta_inc.c.
fn beta_cont_frac(a: f64, b: f64, x: f64, epsabs: f64) -> f64 {
    let max_iter: u32 = 512;
    let cutoff = 2.0 * DBL_MIN;
    let mut iter_count: u32 = 0;
    let mut num_term = 1.0;
    let mut den_term = 1.0 - (a + b) * x / (a + 1.0);
    if fabs(den_term) < cutoff { den_term = GSL_NAN; }
    den_term = 1.0 / den_term;
    let mut cf = den_term;
    while iter_count < max_iter {
        let k = (iter_count + 1) as i32;
        let kd = k as f64;
        let k2 = (2 * k) as f64;
        let mut coeff = kd * (b - kd) * x / (((a - 1.0) + k2) * (a + k2));
        den_term = 1.0 + coeff * den_term;
        num_term = 1.0 + coeff / num_term;
        if fabs(den_term) < cutoff { den_term = GSL_NAN; }
        if fabs(num_term) < cutoff { num_term = GSL_NAN; }
        den_term = 1.0 / den_term;
        let mut delta_frac = den_term * num_term;
        cf *= delta_frac;
        coeff = -(a + kd) * (a + b + kd) * x / ((a + k2) * (a + k2 + 1.0));
        den_term = 1.0 + coeff * den_term;
        num_term = 1.0 + coeff / num_term;
        if fabs(den_term) < cutoff { den_term = GSL_NAN; }
        if fabs(num_term) < cutoff { num_term = GSL_NAN; }
        den_term = 1.0 / den_term;
        delta_frac = den_term * num_term;
        cf *= delta_frac;
        if fabs(delta_frac - 1.0) < 2.0 * DBL_EPSILON { break; }
        if cf * fabs(delta_frac - 1.0) < epsabs { break; }
        iter_count += 1;
    }
    if iter_count >= max_iter { return GSL_NAN; }
    cf
}

/// `beta_inc_AXPY` of cdf/beta_inc.c: A * I_x(a, b) + Y, with I the regularised incomplete
/// beta function.
fn beta_inc_axpy(big_a: f64, big_y: f64, a: f64, b: f64, x: f64, e: &mut Errors) -> f64 {
    if x == 0.0 {
        big_a * 0.0 + big_y
    } else if x == 1.0 {
        big_a * 1.0 + big_y
    } else if a > 1e5 && b < 10.0 && x > a / (a + b) {
        let n = a + (b - 1.0) / 2.0;
        big_a * sf::gamma_inc_q(b, -n * log(x), e) + big_y
    } else if b > 1e5 && a < 10.0 && x < b / (a + b) {
        let n = b + (a - 1.0) / 2.0;
        big_a * sf::gamma_inc_p(a, -n * log1p(-x), e) + big_y
    } else {
        let ln_beta = sf::lnbeta(a, b, e);
        let ln_pre = -ln_beta + a * log(x) + b * log1p(-x);
        let prefactor = exp(ln_pre);
        if x < (a + 1.0) / (a + b + 2.0) {
            let epsabs = fabs(big_y / (big_a * prefactor / a)) * DBL_EPSILON;
            let cf = beta_cont_frac(a, b, x, epsabs);
            big_a * (prefactor * cf / a) + big_y
        } else {
            let epsabs = fabs((big_a + big_y) / (big_a * prefactor / b)) * DBL_EPSILON;
            let cf = beta_cont_frac(b, a, 1.0 - x, epsabs);
            let term = prefactor * cf / b;
            if big_a == -big_y { -big_a * term } else { big_a * (1.0 - term) + big_y }
        }
    }
}

/// `gsl_cdf_fdist_Q(x, nu1, nu2)` of cdf/fdist.c: the probability that an F variable with
/// nu1 and nu2 degrees of freedom exceeds x, with the errors of the call. A continued
/// fraction that has not converged after 512 steps gives NaN without an error.
///
/// # Panics
/// With half a degree of freedom, or half their sum, within 0.015 of a negative integer
/// below -1 (see [`super::sf`]).
pub fn fdist_q_e(x: f64, nu1: f64, nu2: f64) -> (f64, Errors) {
    let mut e = Errors::default();
    let r = nu2 / nu1;
    let q = if x < r {
        let u = x / (r + x);
        beta_inc_axpy(-1.0, 1.0, nu1 / 2.0, nu2 / 2.0, u, &mut e)
    } else {
        let u = r / (r + x);
        beta_inc_axpy(1.0, 0.0, nu2 / 2.0, nu1 / 2.0, u, &mut e)
    };
    (q, e)
}

/// `gsl_cdf_fdist_Q(x, nu1, nu2)` of cdf/fdist.c: the value of [`fdist_q_e`].
pub fn fdist_q(x: f64, nu1: f64, nu2: f64) -> f64 { fdist_q_e(x, nu1, nu2).0 }

// ---------------------------------------------------------------------------------------
// cdf/gauss.c

const M_1_SQRT2PI: f64 = M_2_SQRTPI * M_SQRT1_2 / 2.0;
const SQRT32: f64 = 4.0 * M_SQRT2;
const GAUSS_EPSILON: f64 = DBL_EPSILON / 2.0;
const GAUSS_XUPPER: f64 = 8.572;
const GAUSS_XLOWER: f64 = -37.519;
const GAUSS_SCALE: f64 = 16.0;

/// `get_del` of cdf/gauss.c.
fn get_del(x: f64, rational: f64) -> f64 {
    let xsq = (x * GAUSS_SCALE).floor() / GAUSS_SCALE;
    let mut del = (x - xsq) * (x + xsq);
    del *= 0.5;
    exp(-0.5 * xsq * xsq) * exp(-1.0 * del) * rational
}

/// `gauss_small` of cdf/gauss.c.
fn gauss_small(x: f64) -> f64 {
    const A: [f64; 5] = [2.2352520354606839287, 161.02823106855587881, 1067.6894854603709582, 18154.981253343561249, 0.065682337918207449113];
    const B: [f64; 4] = [47.20258190468824187, 976.09855173777669322, 10260.932208618978205, 45507.789335026729956];
    let xsq = x * x;
    let mut xnum = A[4] * xsq;
    let mut xden = xsq;
    for i in 0..3 {
        xnum = (xnum + A[i]) * xsq;
        xden = (xden + B[i]) * xsq;
    }
    x * (xnum + A[3]) / (xden + B[3])
}

/// `gauss_medium` of cdf/gauss.c.
fn gauss_medium(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.39894151208813466764, 8.8831497943883759412, 93.506656132177855979, 597.27027639480026226, 2494.5375852903726711,
        6848.1904505362823326, 11602.651437647350124, 9842.7148383839780218, 1.0765576773720192317e-8,
    ];
    const D: [f64; 8] = [
        22.266688044328115691, 235.38790178262499861, 1519.377599407554805, 6485.558298266760755,
        18615.571640885098091, 34900.952721145977266, 38912.003286093271411, 19685.429676859990727,
    ];
    let absx = fabs(x);
    let mut xnum = C[8] * absx;
    let mut xden = absx;
    for i in 0..7 {
        xnum = (xnum + C[i]) * absx;
        xden = (xden + D[i]) * absx;
    }
    let temp = (xnum + C[7]) / (xden + D[7]);
    get_del(x, temp)
}

/// `gauss_large` of cdf/gauss.c.
fn gauss_large(x: f64) -> f64 {
    const P: [f64; 6] = [0.21589853405795699, 0.1274011611602473639, 0.022235277870649807, 0.001421619193227893466, 2.9112874951168792e-5, 0.02307344176494017303];
    const Q: [f64; 5] = [1.28426009614491121, 0.468238212480865118, 0.0659881378689285515, 0.00378239633202758244, 7.29751555083966205e-5];
    let absx = fabs(x);
    let xsq = 1.0 / (x * x);
    let mut xnum = P[5] * xsq;
    let mut xden = xsq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * xsq;
        xden = (xden + Q[i]) * xsq;
    }
    let mut temp = xsq * (xnum + P[4]) / (xden + Q[4]);
    temp = (M_1_SQRT2PI - temp) / absx;
    get_del(x, temp)
}

/// `gsl_cdf_ugaussian_P(x)` of cdf/gauss.c: the probability that a standard normal variable
/// is below x.
pub fn ugaussian_p(x: f64) -> f64 {
    // A NaN runs through `gauss_large`, and comes out of the compiled original quiet and
    // with its sign turned.
    if x.is_nan() { return f64::from_bits((x.to_bits() | 0x0008_0000_0000_0000) ^ 0x8000_0000_0000_0000); }
    let absx = fabs(x);
    if absx < GAUSS_EPSILON {
        0.5
    } else if absx < 0.66291 {
        0.5 + gauss_small(x)
    } else if absx < SQRT32 {
        let result = gauss_medium(x);
        if x > 0.0 { 1.0 - result } else { result }
    } else if x > GAUSS_XUPPER {
        1.0
    } else if x < GAUSS_XLOWER {
        0.0
    } else {
        let result = gauss_large(x);
        if x > 0.0 { 1.0 - result } else { result }
    }
}

/// `gsl_cdf_gaussian_P(x, sigma)` of cdf/gauss.c: the probability that a normal variable with
/// mean 0 and standard deviation sigma is below x.
pub fn gaussian_p(x: f64, sigma: f64) -> f64 { ugaussian_p(x86_div(x, sigma)) }

/// `a / b` with the NaN of x86-64 on every processor: the first NaN operand, made quiet, or
/// the negative default NaN of an invalid division.
#[inline]
fn x86_div(a: f64, b: f64) -> f64 {
    let q = a / b;
    if !q.is_nan() { q }
    else if a.is_nan() { f64::from_bits(a.to_bits() | 0x0008_0000_0000_0000) }
    else if b.is_nan() { f64::from_bits(b.to_bits() | 0x0008_0000_0000_0000) }
    else { f64::from_bits(0xfff8_0000_0000_0000) }
}
