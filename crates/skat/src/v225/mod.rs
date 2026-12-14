// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! SKAT 2.2.5 under R 4.5.2 with OpenBLAS 0.3.34 (Haswell kernels, one thread) on glibc 2.31:
//! what `SKAT:::Met_SKAT_Get_Pvalue(Score, Phi, r.corr, method)` computes, and its parts.
//! Follows R/SKAT_Meta_Optimal.R, R/SKAT_Optimal.R, R/Function.R, R/SKAT_CompQuadForm.R and
//! src/qfc.cpp of the package, statement for statement, on the routines of R that the other
//! crates hold (`eigen`, `chol(pivot = TRUE)`, `%*%`, `qr`, `integrate`, `pchisq`, `qchisq`,
//! `dchisq`, the long double `sum` and `mean`).
//!
//! An R error is an `Err` with R's message; where the package catches the error itself (the
//! `try` around the Davies integration) the port takes the same fallback. A condition of an
//! `if` that is NA in R is the error "missing value where TRUE/FALSE needed". Warnings are
//! not reported, but for "No polymorphic SNPs!".
//!
//! Not ported: resampling (`Score.Resampling`), `isFast`, and two fields no result rests on:
//! `p.val.log` of `Get_PValue.Lambda` (it needs `pchisq(log.p = TRUE)` with `ncp`) and the
//! text `pval.zero.msg` ([`liu_zero_threshold`] gives its number).
pub mod qfc;

use fast_r_openblas::{chol_pivot, eigen_symmetric_values, matprod, qr, Matrix};
use fast_rlib::nmath::r452::{dchisq, pchisq, pnchisq, qchisq, qnchisq};
use fast_rlib::nmath::r_pow;
use fast_rstats::stats::integrate::{integrate, Integral, IntegrateError, REL_TOL};
use fast_rstats::stats::summary::{mean, min, sum};
pub use qfc::{qfc, QfcOut};

/// `SKAT_Check_Method(method = "optimal.adj", r.corr = 0)$r.corr`: the grid of rho of SKAT-O,
/// `c(0, 0.1^2, 0.2^2, 0.3^2, 0.5^2, 0.5, 1)`.
pub fn optimal_grid() -> [f64; 7] { [0.0, 0.1 * 0.1, 0.2 * 0.2, 0.3 * 0.3, 0.5 * 0.5, 0.5, 1.0] }

/// R's message for an `if` whose condition is NA.
pub const NA_CONDITION: &str = "missing value where TRUE/FALSE needed";

type R<T> = Result<T, String>;

fn na_cond<T>() -> R<T> { Err(NA_CONDITION.to_string()) }
/// `a > b` as the condition of an `if`.
fn gt(a: f64, b: f64) -> R<bool> { if a.is_nan() || b.is_nan() { na_cond() } else { Ok(a > b) } }
fn lt(a: f64, b: f64) -> R<bool> { if a.is_nan() || b.is_nan() { na_cond() } else { Ok(a < b) } }
fn rsum(x: &[f64]) -> f64 { sum(x, false) }
fn rmin(x: &[f64]) -> f64 { min(x, false).value }
fn finite_arg(x: &[f64], arg: usize) -> R<()> {
    if x.iter().all(|v| v.is_finite()) { Ok(()) } else { Err(format!("NA/NaN/Inf in foreign function call (arg {arg})")) }
}

/// What `SKAT_davies` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct Davies {
    pub trace: [f64; 7],
    pub ifault: i32,
    /// `Qq`: P(Q > q).
    pub qq: f64,
}

/// `SKAT_davies(q, lambda, acc = acc)` with the defaults `h = 1`, `delta = 0`, `sigma = 0`,
/// `lim = 10000`: P(sum lambda_j chi^2_1 > q) by Davies' method. A value that is not finite
/// is the error of `.C()`.
pub fn skat_davies(q: f64, lambda: &[f64], acc: f64) -> R<Davies> {
    finite_arg(lambda, 1)?;
    finite_arg(&[q], 6)?;
    finite_arg(&[acc], 8)?;
    let r = lambda.len();
    let out = qfc(lambda, &vec![0.0; r], &vec![1; r], 0.0, q, 10000, acc);
    Ok(Davies { trace: out.trace, ifault: out.ifault, qq: 1.0 - out.res })
}

/// The parameters of Liu's approximation (`Get_Liu_Params*`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LiuParams {
    pub l: f64,
    pub d: f64,
    pub mu_q: f64,
    pub mu_x: f64,
    pub sigma_q: f64,
    pub sigma_x: f64,
}

fn liu_params(c1: &[f64; 4], modified: bool) -> R<LiuParams> {
    let mu_q = c1[0];
    let sigma_q = (2.0 * c1[1]).sqrt();
    let s1 = c1[2] / r_pow(c1[1], 3.0 / 2.0);
    let s2 = c1[3] / (c1[1] * c1[1]);
    let (a, d, l);
    if gt(s1 * s1, s2)? {
        a = 1.0 / (s1 - (s1 * s1 - s2).sqrt());
        d = s1 * r_pow(a, 3.0) - a * a;
        l = a * a - 2.0 * d;
    } else if modified {
        l = 1.0 / s2;
        a = l.sqrt();
        d = 0.0;
    } else {
        a = 1.0 / s1;
        d = 0.0;
        l = 1.0 / (s1 * s1);
    }
    let mu_x = l + d;
    let sigma_x = 2.0f64.sqrt() * a;
    Ok(LiuParams { l, d, mu_q, mu_x, sigma_q, sigma_x })
}

/// `Get_Liu_Params(c1)`.
pub fn get_liu_params(c1: &[f64; 4]) -> R<LiuParams> { liu_params(c1, false) }
/// `Get_Liu_Params_Mod(c1)`.
pub fn get_liu_params_mod(c1: &[f64; 4]) -> R<LiuParams> { liu_params(c1, true) }

/// `sum(lambda^i)` for i = 1..4.
fn power_sums(lambda: &[f64]) -> [f64; 4] {
    let mut c1 = [0.0; 4];
    for (i, c) in c1.iter_mut().enumerate() {
        let p: Vec<f64> = lambda.iter().map(|&x| r_pow(x, (i + 1) as f64)).collect();
        *c = rsum(&p);
    }
    c1
}

/// `Get_Liu_Params_Mod_Lambda(lambda)`.
pub fn get_liu_params_mod_lambda(lambda: &[f64]) -> R<LiuParams> { liu_params(&power_sums(lambda), true) }

/// `Get_Liu_PVal.MOD.Lambda(Q, lambda)`: the upper tail of the matched (noncentral)
/// chi-squared distribution.
pub fn get_liu_pval_mod_lambda(q: f64, lambda: &[f64]) -> R<f64> {
    let p = get_liu_params_mod_lambda(lambda)?;
    let q_norm = (q - p.mu_q) / p.sigma_q;
    let q_norm1 = q_norm * p.sigma_x + p.mu_x;
    Ok(pnchisq(q_norm1, p.l, p.d, false))
}

/// The number in the text that `Get_Liu_PVal.MOD.Lambda.Zero` builds ("Pvalue < %e"): the
/// smallest of 0.05, 1e-10, ..., 1e-100 whose quantile is below the statistic; `None` where
/// R prints NA.
pub fn liu_zero_threshold(q: f64, p: &LiuParams) -> Option<f64> {
    let q_norm = (q - p.mu_q) / p.sigma_q;
    let q_norm1 = q_norm * p.sigma_x + p.mu_x;
    let mut temp = vec![0.05];
    for k in 1..=10 { temp.push(r_pow(10.0, -10.0 * k as f64)); }
    let mut idx = None;
    for (i, &t) in temp.iter().enumerate() {
        let out = qnchisq(t, p.l, p.d, false);
        if out < q_norm1 { idx = Some(i); }
    }
    idx.map(|i| temp[i])
}

/// `Get_Lambda(K)`: the eigenvalues of the symmetric matrix `K` (its lower triangle) that
/// are above the mean of the non-negative ones divided by 100000, largest first.
pub fn get_lambda(k: &Matrix) -> R<Vec<f64>> {
    let lambda1 = eigen_symmetric_values(k)?;
    let nonneg: Vec<f64> = lambda1.iter().copied().filter(|&v| v >= 0.0).collect();
    let cut = mean(&nonneg) / 100000.0;
    let lambda: Vec<f64> = lambda1.iter().copied().filter(|&v| v > cut).collect();
    if lambda.is_empty() { return Err("No Eigenvalue is bigger than 0!!".to_string()); }
    Ok(lambda)
}

/// What `Get_PValue.Lambda` returns for one statistic.
#[derive(Clone, Debug, PartialEq)]
pub struct PValueLambda {
    pub p_value: f64,
    pub p_val_liu: f64,
    /// `is_converge`: 1 or 0.
    pub is_converge: i32,
}

/// `Get_PValue.Lambda(lambda, Q)` for one `Q`: Davies' p-value, replaced by Liu's where there
/// is one eigenvalue or Davies' is not in (0, 1].
pub fn get_pvalue_lambda(lambda: &[f64], q: f64) -> R<PValueLambda> {
    let p_val_liu = get_liu_pval_mod_lambda(q, lambda)?;
    let out = skat_davies(q, lambda, r_pow(10.0, -6.0))?;
    let mut p_val = out.qq;
    let mut is_converge = 1;
    if lambda.len() == 1 {
        p_val = p_val_liu;
    } else if out.ifault != 0 {
        is_converge = 0;
    }
    if p_val.is_nan() { return na_cond(); }
    if p_val > 1.0 || p_val <= 0.0 {
        is_converge = 0;
        p_val = p_val_liu;
    }
    if p_val.is_nan() { return na_cond(); } // if(p.val[1] == 0)
    Ok(PValueLambda { p_value: p_val, p_val_liu, is_converge })
}

/// `diag(rep(1 - r, p)) + matrix(rep(r, p * p), ncol = p)`.
fn r_m(r_corr: f64, p: usize) -> Matrix {
    let mut m = Matrix::zeros(p, p);
    for j in 0..p { for i in 0..p { m.data[i + j * p] = (if i == j { 1.0 - r_corr } else { 0.0 }) + r_corr; } }
    m
}

/// `L %*% (Phi %*% t(L))` with `L <- chol(R.M, pivot = TRUE)` (the pivot is not applied, as
/// in the package).
pub fn phi_rho(phi: &Matrix, r_corr: f64) -> R<Matrix> {
    let l = chol_pivot(&r_m(r_corr, phi.ncol))?.r;
    matprod(&l, &matprod(phi, &l.t())?)
}

/// What `SKAT_META_Optimal_Param` returns (the fields the p-value uses, and `tau`).
#[derive(Clone, Debug, PartialEq)]
pub struct OptimalParam {
    pub mu_q: f64,
    pub var_q: f64,
    pub ker_q: f64,
    pub lambda: Vec<f64>,
    pub var_remain: f64,
    pub df: f64,
    pub tau: Vec<f64>,
}

/// `SKAT_META_Optimal_Param(Phi, r.all)`.
pub fn skat_meta_optimal_param(phi: &Matrix, r_all: &[f64]) -> R<OptimalParam> {
    let p = phi.ncol;
    let pm2 = (p as f64) * (p as f64);
    let z_item = matprod(phi, &Matrix::col_vector(&vec![1.0; p]))?;
    let sum_zz = rsum(&phi.data);
    let mut zmz = matprod(&z_item, &z_item.t())?;
    for v in zmz.data.iter_mut() { *v /= sum_zz; }
    let mut w = phi.clone();
    for (v, z) in w.data.iter_mut().zip(&zmz.data) { *v -= z; }
    let lambda = get_lambda(&w)?;
    let prod: Vec<f64> = zmz.data.iter().zip(&w.data).map(|(a, b)| a * b).collect();
    let w33 = rsum(&prod) * 4.0;
    let z_mean_2 = sum_zz / pm2;
    let tau1 = rsum(&matprod(phi, phi)?.data) / pm2 / z_mean_2;
    let mu_q = rsum(&lambda);
    let l2: Vec<f64> = lambda.iter().map(|x| x * x).collect();
    let l4: Vec<f64> = lambda.iter().map(|&x| r_pow(x, 4.0)).collect();
    let s2 = rsum(&l2);
    let var_q = s2 * 2.0 + w33;
    let ker_q = rsum(&l4) / (s2 * s2) * 12.0;
    let df = 12.0 / ker_q;
    let tau = r_all.iter().map(|&r| pm2 * r * z_mean_2 + tau1 * (1.0 - r)).collect();
    Ok(OptimalParam { mu_q, var_q, ker_q, lambda, var_remain: w33, df, tau })
}

/// The methods of the package that reach these routines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method { Davies, Liu, LiuMod, Optimal, OptimalMod, OptimalAdj }
impl Method {
    /// The method by the package's name for it.
    pub fn from_name(s: &str) -> Option<Method> {
        Some(match s { "davies" => Method::Davies, "liu" => Method::Liu, "liu.mod" => Method::LiuMod, "optimal" => Method::Optimal, "optimal.mod" => Method::OptimalMod, "optimal.adj" => Method::OptimalAdj, _ => return None })
    }
    fn adjusted(self) -> bool { matches!(self, Method::OptimalMod | Method::OptimalAdj) }
    fn by_liu(self) -> bool { matches!(self, Method::Liu | Method::LiuMod) }
}

/// What `SKAT_Optimal_Each_Q` returns for one row of statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct EachQ {
    pub pmin: f64,
    pub pval: Vec<f64>,
    pub pmin_q: Vec<f64>,
}

/// `SKAT_Optimal_Each_Q(param.m, Q.all, r.all, lambda.all, method)` for one row `q_all`.
pub fn skat_optimal_each_q(q_all: &[f64], lambda_all: &[Vec<f64>], method: Method) -> R<EachQ> {
    let n_r = q_all.len();
    let mut pval = vec![0.0; n_r];
    let mut param_mat = Vec::with_capacity(n_r);
    for i in 0..n_r {
        let q = q_all[i];
        let c1 = power_sums(&lambda_all[i]);
        let pt = get_liu_params_mod(&c1)?;
        let mu_q = pt.mu_q;
        let var_q = pt.sigma_q * pt.sigma_q;
        let df = pt.l;
        let q_norm = (q - mu_q) / var_q.sqrt() * (2.0 * df).sqrt() + df;
        pval[i] = pchisq(q_norm, df, false, false);
        if method.adjusted() { pval[i] = get_pvalue_lambda(&lambda_all[i], q)?.p_value; }
        param_mat.push((mu_q, var_q, df));
    }
    let pmin = rmin(&pval);
    let pmin_q = param_mat.iter().map(|&(mu_q, var_q, df)| {
        let q_org = qchisq(1.0 - pmin, df, true, false);
        (q_org - df) / (2.0 * df).sqrt() * var_q.sqrt() + mu_q
    }).collect();
    Ok(EachQ { pmin, pval, pmin_q })
}

/// `apply((pmin.q - tau %x% t(x)) / (1 - r.all), 2, min)` at one `x`.
fn temp_min(x: f64, pmin_q: &[f64], tau: &[f64], r_all: &[f64]) -> f64 {
    let col: Vec<f64> = (0..r_all.len()).map(|i| (pmin_q[i] - tau[i] * x) / (1.0 - r_all[i])).collect();
    rmin(&col)
}

/// `SKAT_Optimal_Integrate_Func_Davies(x, pmin.q, param.m, r.all)`.
pub fn skat_optimal_integrate_func_davies(x: &[f64], pmin_q: &[f64], param: &OptimalParam, r_all: &[f64]) -> R<Vec<f64>> {
    let mins: Vec<f64> = x.iter().map(|&xi| temp_min(xi, pmin_q, &param.tau, r_all)).collect();
    let mut re = vec![0.0; x.len()];
    for i in 0..x.len() {
        let min1 = mins[i];
        let mut temp;
        if gt(min1, rsum(&param.lambda) * r_pow(10.0, 4.0))? {
            temp = 0.0;
        } else {
            let min1_temp = min1 - param.mu_q;
            let sd1 = (param.var_q - param.var_remain).sqrt() / param.var_q.sqrt();
            let min1_st = min1_temp * sd1 + param.mu_q;
            let dav = skat_davies(min1_st, &param.lambda, r_pow(10.0, -6.0))?;
            temp = dav.qq;
            if dav.ifault != 0 { return Err("dav.re$ifault is not 0".to_string()); }
        }
        if gt(temp, 1.0)? { temp = 1.0; }
        re[i] = (1.0 - temp) * dchisq(x[i], 1.0, false);
    }
    Ok(re)
}

/// `SKAT_Optimal_Integrate_Func_Liu(x, pmin.q, param.m, r.all)`.
pub fn skat_optimal_integrate_func_liu(x: &[f64], pmin_q: &[f64], param: &OptimalParam, r_all: &[f64]) -> Vec<f64> {
    x.iter().map(|&xi| {
        let m = temp_min(xi, pmin_q, &param.tau, r_all);
        let temp_q = (m - param.mu_q) / param.var_q.sqrt() * (2.0 * param.df).sqrt() + param.df;
        pchisq(temp_q, param.df, true, false) * dchisq(xi, 1.0, false)
    }).collect()
}

fn fill(out: &mut [f64], v: &[f64]) { out.copy_from_slice(v); }
fn integrate_error(e: IntegrateError) -> String { e.to_string() }

/// The integration of [`skat_optimal_integrate_func_davies`] as `SKAT_Optimal_PValue_Davies`
/// calls it: `integrate(, lower = 0, upper = 40, subdivisions = 1000, abs.tol = 10^-25)`.
pub fn integrate_davies(pmin_q: &[f64], param: &OptimalParam, r_all: &[f64]) -> Result<Integral, IntegrateError> {
    integrate(|x, y| { fill(y, &skat_optimal_integrate_func_davies(x, pmin_q, param, r_all)?); Ok(()) }, 0.0, 40.0, 1000, REL_TOL, r_pow(10.0, -25.0), true)
}

/// The integration of [`skat_optimal_integrate_func_liu`] as `SKAT_Optimal_PValue_Liu` calls
/// it (2000 subdivisions).
pub fn integrate_liu(pmin_q: &[f64], param: &OptimalParam, r_all: &[f64]) -> Result<Integral, IntegrateError> {
    integrate(|x, y| { fill(y, &skat_optimal_integrate_func_liu(x, pmin_q, param, r_all)); Ok(()) }, 0.0, 40.0, 2000, REL_TOL, r_pow(10.0, -25.0), true)
}

fn capped(value: f64, pmin: f64, n_r: usize) -> R<f64> {
    let mut pvalue = 1.0 - value;
    if lt(pmin * n_r as f64, pvalue)? { pvalue = pmin * n_r as f64; }
    Ok(pvalue)
}

/// `SKAT_Optimal_PValue_Liu(pmin.q, param.m, r.all, pmin)`.
pub fn skat_optimal_pvalue_liu(pmin_q: &[f64], param: &OptimalParam, r_all: &[f64], pmin: f64) -> R<f64> {
    let re = integrate_liu(pmin_q, param, r_all).map_err(integrate_error)?;
    capped(re.value, pmin, r_all.len())
}

/// `SKAT_Optimal_PValue_Davies(pmin.q, param.m, r.all, pmin)`: the integration with Davies'
/// method inside, and Liu's where that stops with an error.
pub fn skat_optimal_pvalue_davies(pmin_q: &[f64], param: &OptimalParam, r_all: &[f64], pmin: f64) -> R<f64> {
    match integrate_davies(pmin_q, param, r_all) {
        Err(_) => skat_optimal_pvalue_liu(pmin_q, param, r_all, pmin),
        Ok(re) => capped(re.value, pmin, r_all.len()),
    }
}

/// What `SKAT_META_Optimal_Get_Pvalue` returns for one row of statistics.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimalPvalue {
    pub p_value: f64,
    pub p_val_each: Vec<f64>,
}

/// `SKAT_META_Optimal_Get_Pvalue(Q.all, Phi, r.all, method)` for one row `q_all`. `phi` is the
/// matrix the package passes here: the covariance divided by 2.
pub fn skat_meta_optimal_get_pvalue(q_all: &[f64], phi: &Matrix, r_all: &[f64], method: Method) -> R<OptimalPvalue> {
    let n_r = r_all.len();
    let mut lambda_all = Vec::with_capacity(n_r);
    for &r in r_all { lambda_all.push(get_lambda(&phi_rho(phi, r)?)?); }
    let param = skat_meta_optimal_param(phi, r_all)?;
    let each = skat_optimal_each_q(q_all, &lambda_all, method)?;
    let mut pval = if method.by_liu() { skat_optimal_pvalue_liu(&each.pmin_q, &param, r_all, each.pmin)? } else { skat_optimal_pvalue_davies(&each.pmin_q, &param, r_all, each.pmin)? };
    let multi = if n_r < 3 { 2.0 } else { 3.0 };
    let positive: Vec<f64> = each.pval.iter().copied().filter(|&v| v > 0.0).collect();
    let pval1 = rmin(&each.pval) * multi;
    // if(pval <= 0 || length(IDX) < length(r.all))
    let short = positive.len() < n_r;
    if pval.is_nan() && !short { return na_cond(); }
    if pval <= 0.0 || short { pval = pval1; }
    if pval.is_nan() { return na_cond(); }
    if pval == 0.0 && !positive.is_empty() { pval = rmin(&positive); }
    Ok(OptimalPvalue { p_value: pval, p_val_each: each.pval })
}

/// `SKAT_META_Optimal_Get_Q(Score, r.all)$Q.r`.
pub fn skat_meta_optimal_get_q(score: &[f64], r_all: &[f64]) -> Vec<f64> {
    let sq: Vec<f64> = score.iter().map(|x| x * x).collect();
    let (s2, s) = (rsum(&sq), rsum(score));
    r_all.iter().map(|&r| ((1.0 - r) * s2 + r * (s * s)) / 2.0).collect()
}

/// `param` of the result of `SKAT_META_Optimal`.
#[derive(Clone, Debug, PartialEq)]
pub struct SkatOParam {
    /// `p.val.each`: the p-value at each rho.
    pub p_val_each: Vec<f64>,
    /// `q.val.each`: the statistic at each rho.
    pub q_val_each: Vec<f64>,
    /// `rho`: the grid, with 1 where it was 0.999 or more.
    pub rho: Vec<f64>,
    pub minp: f64,
    /// `rho_est`: the rho (or rhos) of the smallest p-value.
    pub rho_est: Vec<f64>,
}

/// `param` and the two fields beside it of the result of `Get_Davies_PVal` and of
/// `Get_Liu_PVal`, for a single `r.corr`.
#[derive(Clone, Debug, PartialEq)]
pub struct SingleParam {
    /// `param$liu_pval` (Davies), `None` for `r.corr == 1`.
    pub liu_pval: Option<f64>,
    /// `param$Is_Converged` (Davies).
    pub is_converged: Option<i32>,
    /// The parameters of Liu's approximation, for `r.corr == 1`.
    pub liu: Option<LiuParams>,
    /// `Q`.
    pub q: f64,
    /// True where the package also builds `pval.zero.msg` (the p-value is 0).
    pub zero: bool,
}

/// What `Met_SKAT_Get_Pvalue` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct MetSkat {
    /// `p.value`.
    pub p_value: f64,
    /// `param` where `r.corr` had more than one value and the matrix more than rank 1.
    pub optimal: Option<SkatOParam>,
    /// The fields of the result for a single `r.corr`.
    pub single: Option<SingleParam>,
    /// True where the package warns "No polymorphic SNPs!" and returns 1.
    pub no_polymorphic: bool,
}

/// `SKAT_META_Optimal(Score, Phi, r.all, method)`.
pub fn skat_meta_optimal(score: &[f64], phi: &Matrix, r_all: &[f64], method: Method) -> R<MetSkat> {
    let r_all: Vec<f64> = r_all.iter().map(|&r| if r >= 0.999 { 0.999 } else { r }).collect();
    let q_all = skat_meta_optimal_get_q(score, &r_all);
    let mut half = phi.clone();
    for v in half.data.iter_mut() { *v /= 2.0; }
    let out = skat_meta_optimal_get_pvalue(&q_all, &half, &r_all, method)?;
    let minp = rmin(&out.p_val_each);
    let rho: Vec<f64> = r_all.iter().map(|&r| if r >= 0.999 { 1.0 } else { r }).collect();
    let rho_est = (0..rho.len()).filter(|&i| out.p_val_each[i] == minp).map(|i| rho[i]).collect();
    Ok(MetSkat { p_value: out.p_value, optimal: Some(SkatOParam { p_val_each: out.p_val_each, q_val_each: q_all, rho, minp, rho_est }), single: None, no_polymorphic: false })
}

/// `Get_Davies_PVal(Q, W)`: `Get_PValue.Lambda` on the eigenvalues of `W / 2`.
pub fn get_davies_pval(q: f64, w: &Matrix) -> R<PValueLambda> {
    let mut k = w.clone();
    for v in k.data.iter_mut() { *v /= 2.0; }
    get_pvalue_lambda(&get_lambda(&k)?, q)
}

/// `Get_Liu_PVal(Q, W)`: the p-value and the parameters.
pub fn get_liu_pval(q: f64, w: &Matrix) -> R<(f64, LiuParams)> {
    let n = w.nrow;
    let mut a1 = w.clone();
    for v in a1.data.iter_mut() { *v /= 2.0; }
    let a2 = matprod(&a1, &a1)?;
    let diag = |m: &Matrix| -> Vec<f64> { (0..n).map(|i| m.data[i + i * n]).collect() };
    let a2t = a2.t();
    let c1 = [
        rsum(&diag(&a1)),
        rsum(&diag(&a2)),
        rsum(&a1.data.iter().zip(&a2t.data).map(|(a, b)| a * b).collect::<Vec<f64>>()),
        rsum(&a2.data.iter().zip(&a2t.data).map(|(a, b)| a * b).collect::<Vec<f64>>()),
    ];
    let p = get_liu_params(&c1)?;
    let q_norm = (q - p.mu_q) / p.sigma_q;
    let q_norm1 = q_norm * p.sigma_x + p.mu_x;
    Ok((pnchisq(q_norm1, p.l, p.d, false), p))
}

/// `SKAT:::Met_SKAT_Get_Pvalue(Score, Phi, r.corr, method)` without resampling.
///
/// `phi` is the covariance matrix of the scores (a base R matrix; its lower triangle is what
/// the eigenvalues are taken from), `r_corr` the grid of rho (SAIGE passes
/// `c(0, 0.1^2, 0.2^2, 0.3^2, 0.5^2, 0.5, 1)`), or one value. With a grid the result is
/// SKAT-O ([`MetSkat::optimal`]) unless the matrix is 1 x 1 or, with at most 10 columns, of
/// rank 1 by `qr()`: then `r.corr` becomes 0 and the result is that of a single value.
pub fn met_skat_get_pvalue(score: &[f64], phi: &Matrix, r_corr: &[f64], method: Method) -> R<MetSkat> {
    let p_m = phi.nrow;
    let abs: Vec<f64> = phi.data.iter().map(|v| v.abs()).collect();
    let s = rsum(&abs);
    if s.is_nan() { return na_cond(); }
    if s == 0.0 { return Ok(MetSkat { p_value: 1.0, optimal: None, single: None, no_polymorphic: true }); }
    let mut r_corr = r_corr.to_vec();
    if phi.data.len() <= 1 {
        r_corr = vec![0.0];
    } else if phi.ncol <= 10 {
        finite_arg(&phi.data, 1)?;
        if qr(phi, 1e-7).rank <= 1 { r_corr = vec![0.0]; }
    }
    if r_corr.len() > 1 { return skat_meta_optimal(score, phi, &r_corr, method); }
    let r = r_corr[0];
    if r.is_nan() { return na_cond(); }
    let q;
    let w;
    if r == 0.0 {
        let sq: Vec<f64> = score.iter().map(|x| x * x).collect();
        q = rsum(&sq) / 2.0;
        w = phi.clone();
    } else if r == 1.0 {
        q = skat_meta_optimal_get_q(score, &[r])[0];
        let a = Matrix::new(1, 1, vec![rsum(&phi.data)]);
        let (p_value, liu) = get_liu_pval(q, &a)?;
        return Ok(MetSkat { p_value, optimal: None, single: Some(SingleParam { liu_pval: None, is_converged: None, liu: Some(liu), q, zero: false }), no_polymorphic: false });
    } else {
        q = skat_meta_optimal_get_q(score, &[r])[0];
        w = phi_rho(phi, r)?;
    }
    let _ = p_m;
    let re = get_davies_pval(q, &w)?;
    Ok(MetSkat { p_value: re.p_value, optimal: None, single: Some(SingleParam { liu_pval: Some(re.p_val_liu), is_converged: Some(re.is_converge), liu: None, q, zero: re.p_value == 0.0 }), no_polymorphic: false })
}
