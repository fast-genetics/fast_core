// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `glm.fit` of R 4.5.2 (src/library/stats/R/glm.R, family.R and src/family.c) for
//! `binomial()` (logit link) and `gaussian()` (identity link), with prior weights and an
//! offset: iteratively reweighted least squares through `Cdqrls` (LINPACK's QR, here over
//! OpenBLAS), the linear predictor through `x %*% start` (`dgemv`), the deviance summed as R
//! sums (in long double).
use crate::linpack::dqrls;
use crate::Matrix;
use fast_base::NA_REAL;
use fast_libm::Glibc;
use fast_openblas::v0334 as ob;
use fast_rstats::stats::summary::sum;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// `binomial()`: the logit link.
    Binomial,
    /// `gaussian()`: the identity link.
    Gaussian,
}

const THRESH: f64 = 30.0;
const INVEPS: f64 = 1.0 / f64::EPSILON;

impl Family {
    /// `family$linkfun(mu)`. For the binomial family a value outside [0, 1] is an error in R.
    pub fn linkfun(self, mu: f64) -> Result<f64, String> {
        match self {
            Family::Gaussian => Ok(mu),
            Family::Binomial => {
                if !(0.0..=1.0).contains(&mu) { return Err(format!("Value {} out of range (0, 1)", fast_rstats::linalg::solve::format_g(mu))); }
                Ok((mu / (1.0 - mu)).glibc_ln())
            }
        }
    }
    /// `family$linkinv(eta)`.
    pub fn linkinv(self, eta: f64) -> f64 {
        match self {
            Family::Gaussian => eta,
            Family::Binomial => {
                let tmp = if eta < -THRESH { f64::EPSILON } else if eta > THRESH { INVEPS } else { eta.glibc_exp() };
                tmp / (1.0 + tmp)
            }
        }
    }
    /// `family$mu.eta(eta)`.
    pub fn mu_eta(self, eta: f64) -> f64 {
        match self {
            Family::Gaussian => 1.0,
            Family::Binomial => {
                let e = eta.glibc_exp();
                let opexp = 1.0 + e;
                if !(-THRESH..=THRESH).contains(&eta) && !eta.is_nan() { f64::EPSILON } else { e / (opexp * opexp) }
            }
        }
    }
    /// `family$variance(mu)`.
    pub fn variance(self, mu: f64) -> f64 {
        match self { Family::Gaussian => 1.0, Family::Binomial => mu * (1.0 - mu) }
    }
    /// One element of `family$dev.resids(y, mu, wt)`.
    pub fn dev_resid(self, y: f64, mu: f64, wt: f64) -> f64 {
        match self {
            Family::Gaussian => wt * ((y - mu) * (y - mu)),
            Family::Binomial => {
                let ylogy = |y: f64, mu: f64| if y != 0.0 { y * (y / mu).glibc_ln() } else { 0.0 };
                2.0 * wt * (ylogy(y, mu) + ylogy(1.0 - y, 1.0 - mu))
            }
        }
    }
    fn valid_mu(self, mu: &[f64]) -> bool {
        match self { Family::Gaussian => true, Family::Binomial => mu.iter().all(|&m| m.is_finite() && m > 0.0 && m < 1.0) }
    }
}

/// What `glm.fit` returns, as far as it is numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Glm {
    /// One per column of x; NA for an aliased one.
    pub coefficients: Vec<f64>,
    /// The working residuals `(y - mu) / mu.eta(eta)`.
    pub residuals: Vec<f64>,
    pub fitted_values: Vec<f64>,
    pub linear_predictors: Vec<f64>,
    pub deviance: f64,
    pub iter: usize,
    /// The working weights of the last iteration (0 for an observation left out).
    pub weights: Vec<f64>,
    pub prior_weights: Vec<f64>,
    /// y as the family leaves it (for the binomial family 0 where the weight is 0).
    pub y: Vec<f64>,
    pub converged: bool,
    pub boundary: bool,
    pub rank: usize,
    pub pivot: Vec<usize>,
    /// The warnings R gives, in its order.
    pub warnings: Vec<String>,
}

/// `glm.fit(x, y, weights, offset = offset, family = family)` with the default control
/// (`epsilon = 1e-8`, `maxit = 25`). `weights` and `offset` default to 1 and 0.
pub fn glm_fit(x: &Matrix, y: &[f64], weights: Option<&[f64]>, offset: Option<&[f64]>, family: Family) -> Result<Glm, String> {
    let (epsilon, maxit) = (1e-8, 25usize);
    let nobs = y.len();
    let nvars = x.ncol;
    let weights: Vec<f64> = weights.map(|w| w.to_vec()).unwrap_or_else(|| vec![1.0; nobs]);
    let offset: Vec<f64> = offset.map(|o| o.to_vec()).unwrap_or_else(|| vec![0.0; nobs]);
    let mut y = y.to_vec();
    let mut warnings = Vec::new();
    // family$initialize
    let mustart: Vec<f64> = match family {
        Family::Gaussian => y.clone(),
        Family::Binomial => {
            for i in 0..nobs { if weights[i] == 0.0 { y[i] = 0.0; } }
            if y.iter().any(|&v| v < 0.0 || v > 1.0) { return Err("y values must be 0 <= y <= 1".to_string()); }
            let ms: Vec<f64> = (0..nobs).map(|i| (weights[i] * y[i] + 0.5) / (weights[i] + 1.0)).collect();
            if (0..nobs).any(|i| { let m = weights[i] * y[i]; (m - fast_rstats_round(m)).abs() > 1e-3 }) {
                warnings.push("non-integer #successes in a binomial glm!".to_string());
            }
            ms
        }
    };
    let dev_of = |y: &[f64], mu: &[f64]| -> f64 {
        let d: Vec<f64> = (0..nobs).map(|i| family.dev_resid(y[i], mu[i], weights[i])).collect();
        sum(&d, false)
    };
    if nvars == 0 {
        let eta = offset.clone();
        let mu: Vec<f64> = eta.iter().map(|&e| family.linkinv(e)).collect();
        if !family.valid_mu(&mu) { return Err("invalid fitted means in empty model".to_string()); }
        let dev = dev_of(&y, &mu);
        let w: Vec<f64> = (0..nobs).map(|i| { let me = family.mu_eta(eta[i]); ((weights[i] * (me * me)) / family.variance(mu[i])).sqrt() }).collect();
        let residuals: Vec<f64> = (0..nobs).map(|i| (y[i] - mu[i]) / family.mu_eta(eta[i])).collect();
        return Ok(Glm { coefficients: Vec::new(), residuals, fitted_values: mu, linear_predictors: eta, deviance: dev, iter: 0,
                        weights: w.iter().map(|v| v * v).collect(), prior_weights: weights, y, converged: true, boundary: true, rank: 0, pivot: Vec::new(), warnings });
    }
    let mut eta = Vec::with_capacity(nobs);
    for &m in &mustart { eta.push(family.linkfun(m)?); }
    let mut mu: Vec<f64> = eta.iter().map(|&e| family.linkinv(e)).collect();
    if !family.valid_mu(&mu) { return Err("cannot find valid starting values: please specify some".to_string()); }
    let mut devold = dev_of(&y, &mu);
    let (mut boundary, mut conv) = (false, false);
    let mut start = vec![0.0f64; nvars];
    let mut coef = vec![0.0f64; nvars];
    let mut coefold: Option<Vec<f64>> = None;
    let mut dev = devold;
    let mut iter = 0;
    let mut good: Vec<bool> = vec![true; nobs];
    let mut w: Vec<f64> = Vec::new();
    let (mut rank, mut pivot) = (0usize, (0..nvars).collect::<Vec<usize>>());
    // x %*% start, as glm.fit computes the linear predictor
    let xb = |start: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; nobs];
        if x.data.iter().all(|v| v.is_finite()) && start.iter().all(|v| v.is_finite()) {
            ob::dgemv(b'N', nobs, nvars, 1.0, &x.data, nobs, start, 0.0, &mut out);
        } else {
            out = fast_rstats::linalg::matprod(x, &Matrix::new(nvars, 1, start.to_vec())).map(|m| m.data).unwrap_or(out);
        }
        out
    };
    for it in 1..=maxit {
        iter = it;
        good = weights.iter().map(|&v| v > 0.0).collect();
        for i in 0..nobs {
            if !good[i] { continue; }
            let v = family.variance(mu[i]);
            if v.is_nan() { return Err("NAs in V(mu)".to_string()); }
            if v == 0.0 { return Err("0s in V(mu)".to_string()); }
        }
        let mu_eta_val: Vec<f64> = eta.iter().map(|&e| family.mu_eta(e)).collect();
        if (0..nobs).any(|i| good[i] && mu_eta_val[i].is_nan()) { return Err("NAs in d(mu)/d(eta)".to_string()); }
        good = (0..nobs).map(|i| weights[i] > 0.0 && mu_eta_val[i] != 0.0).collect();
        if good.iter().all(|g| !g) {
            conv = false;
            warnings.push(format!("no observations informative at iteration {it}"));
            break;
        }
        let idx: Vec<usize> = (0..nobs).filter(|&i| good[i]).collect();
        let ng = idx.len();
        let z: Vec<f64> = idx.iter().map(|&i| (eta[i] - offset[i]) + (y[i] - mu[i]) / mu_eta_val[i]).collect();
        w = idx.iter().map(|&i| ((weights[i] * (mu_eta_val[i] * mu_eta_val[i])) / family.variance(mu[i])).sqrt()).collect();
        let mut xw = Matrix::zeros(ng, nvars);
        for j in 0..nvars { for (r, &i) in idx.iter().enumerate() { xw.data[r + j * ng] = x.data[i + j * nobs] * w[r]; } }
        let zw: Vec<f64> = (0..ng).map(|r| z[r] * w[r]).collect();
        let fit = dqrls(&xw, &zw, 1e-7f64.min(epsilon / 1000.0));
        if fit.coefficients.iter().any(|v| !v.is_finite()) {
            conv = false;
            warnings.push(format!("non-finite coefficients at iteration {it}"));
            break;
        }
        if nobs < fit.rank { return Err(format!("X matrix has rank {}, but only {} observation{}", fit.rank, nobs, if nobs == 1 { "" } else { "s" })); }
        for i in 0..nvars { start[fit.pivot[i]] = fit.coefficients[i]; }
        rank = fit.rank;
        pivot = fit.pivot.clone();
        eta = xb(&start);
        for i in 0..nobs { eta[i] += offset[i]; }
        mu = eta.iter().map(|&e| family.linkinv(e)).collect();
        dev = dev_of(&y, &mu);
        boundary = false;
        if !dev.is_finite() {
            let Some(old) = coefold.clone() else { return Err("no valid set of coefficients has been found: please supply starting values".to_string()) };
            warnings.push("step size truncated due to divergence".to_string());
            let mut ii = 1;
            while !dev.is_finite() {
                if ii > maxit { return Err("inner loop 1; cannot correct step size".to_string()); }
                ii += 1;
                for i in 0..nvars { start[i] = (start[i] + old[i]) / 2.0; }
                eta = xb(&start);
                for i in 0..nobs { eta[i] += offset[i]; }
                mu = eta.iter().map(|&e| family.linkinv(e)).collect();
                dev = dev_of(&y, &mu);
            }
            boundary = true;
        }
        if !family.valid_mu(&mu) {
            let Some(old) = coefold.clone() else { return Err("no valid set of coefficients has been found: please supply starting values".to_string()) };
            warnings.push("step size truncated: out of bounds".to_string());
            let mut ii = 1;
            while !family.valid_mu(&mu) {
                if ii > maxit { return Err("inner loop 2; cannot correct step size".to_string()); }
                ii += 1;
                for i in 0..nvars { start[i] = (start[i] + old[i]) / 2.0; }
                eta = xb(&start);
                for i in 0..nobs { eta[i] += offset[i]; }
                mu = eta.iter().map(|&e| family.linkinv(e)).collect();
            }
            boundary = true;
            dev = dev_of(&y, &mu);
        }
        if (dev - devold).abs() / (0.1 + dev.abs()) < epsilon {
            conv = true;
            coef = start.clone();
            break;
        } else {
            devold = dev;
            coef = start.clone();
            coefold = Some(start.clone());
        }
    }
    if !conv { warnings.push("glm.fit: algorithm did not converge".to_string()); }
    if boundary { warnings.push("glm.fit: algorithm stopped at boundary value".to_string()); }
    if family == Family::Binomial {
        let eps = 10.0 * f64::EPSILON;
        if mu.iter().any(|&m| m > 1.0 - eps || m < eps) { warnings.push("glm.fit: fitted probabilities numerically 0 or 1 occurred".to_string()); }
    }
    if rank < nvars { for i in rank..nvars { coef[pivot[i]] = NA_REAL; } }
    let residuals: Vec<f64> = (0..nobs).map(|i| (y[i] - mu[i]) / family.mu_eta(eta[i])).collect();
    let mut wt = vec![0.0f64; nobs];
    let mut r = 0;
    for i in 0..nobs { if good[i] { if r < w.len() { wt[i] = w[r] * w[r]; } r += 1; } }
    Ok(Glm { coefficients: coef, residuals, fitted_values: mu, linear_predictors: eta, deviance: dev, iter, weights: wt, prior_weights: weights, y,
             converged: conv, boundary, rank, pivot, warnings })
}

/// R's `round(x)` to a whole number (half to even), enough for the test of whole successes.
fn fast_rstats_round(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { r }
}
