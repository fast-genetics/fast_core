// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_skat::v225 against SKAT 2.2.5 itself (R 4.5.2,
//! OpenBLAS 0.3.34 with its Haswell kernels on one thread, glibc 2.31), every bit:
//! tests/fixtures/*.txt, made by validation/skat/make_key.R in the image of SAIGE 1.5.3. A
//! line holds the parameters of a synthetic case, which this file builds again with the
//! generator of the script, and R's results; an R error is compared with its message.
//! `FAST_SKAT_KEY=<directory>` reads another key made by the same script (all its lines, or
//! with every number written).
//! The routines of R under it have their part of the key in their own crates:
//! `integrate()` in fast_rstats (tests/stats_integrate.rs), `eigen()` and `chol(pivot = TRUE)`
//! in fast_r_openblas (tests/eigen_chol.rs) and fast_openblas (tests/v0334_r_lapack.rs).
use fast_r_openblas::Matrix;
use fast_rstats::stats::summary::sum;
use fast_skat::v225::*;
mod common;
use common::*;
const PREFIX: &str = "";

fn rcorr(k: &str) -> Vec<f64> {
    match k { "saige" => optimal_grid().to_vec(), "zero" => vec![0.0], "half" => vec![0.5], "one" => vec![1.0], "two" => vec![0.0, 1.0], "three" => vec![0.0, 0.5, 1.0], "quarter" => vec![0.25], _ => panic!() }
}
fn met_inputs(c: &Case) -> (Vec<f64>, Matrix, Vec<f64>, Method) {
    let (p, seed) = (c.u("p") as usize, c.u("seed"));
    let mut phi = Matrix { nrow: p, ncol: p, data: make_phi(c.s("kind"), p, seed) };
    let e = pow2(c.i("e"));
    for v in phi.data.iter_mut() { *v *= e; }
    match c.s("flag") { "phinan" => phi.data[0] = f64::NAN, "phiinf" => phi.data[p - 1] = f64::INFINITY, _ => {} }
    let mut score = make_score(&phi.data, p, seed, c.f("sc"), c.u("same") == 1);
    match c.s("flag") { "scorenan" => score[0] = f64::NAN, "scoreinf" => score[p - 1] = f64::INFINITY, _ => {} }
    (score, phi, rcorr(c.s("rc")), Method::from_name(c.s("method")).unwrap())
}

#[test]
fn grid() {
    let text = key("grid");
    let want: Vec<f64> = text.lines().next().unwrap().split_once('|').unwrap().1.split_whitespace().map(hex).collect();
    assert_eq!(want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), optimal_grid().iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

#[test]
fn met_skat_get_pvalue_() {
    replay("met", 100, |c, mut w| {
        let (score, phi, r_corr, method) = met_inputs(c);
        match met_skat_get_pvalue(&score, &phi, &r_corr, method) {
            Err(m) => w.err(&m),
            Ok(re) => {
                if let Some(o) = &re.optimal {
                    w.tok("O");
                    w.num(re.p_value); w.nums(&o.p_val_each); w.nums(&o.q_val_each); w.nums(&o.rho); w.num(o.minp); w.num(o.rho_est.len() as f64); w.nums(&o.rho_est);
                } else if let Some(s) = &re.single {
                    if let Some(l) = &s.liu {
                        w.tok("L");
                        w.nums(&[re.p_value, l.l, l.d, l.mu_q, l.mu_x, l.sigma_q, l.sigma_x]);
                    } else {
                        w.tok("S");
                        w.nums(&[re.p_value, s.liu_pval.unwrap(), s.is_converged.unwrap() as f64, s.q, s.zero as u8 as f64]);
                    }
                } else {
                    w.tok("Z");
                    w.num(re.p_value);
                }
            }
        }
        w.done()
    });
}

/// The stages of SKAT-O as the script runs them: the eigenvalues at each rho, the parameters,
/// the p-values at each rho, and the two integrations.
struct Stages { r_all: Vec<f64>, q_all: Vec<f64>, phi2: Matrix, method: Method }
fn stage_inputs(c: &Case) -> Stages {
    let (score, phi, r_corr, method) = met_inputs(c);
    let r_all: Vec<f64> = r_corr.iter().map(|&r| if r >= 0.999 { 0.999 } else { r }).collect();
    let q_all = skat_meta_optimal_get_q(&score, &r_all);
    let mut phi2 = phi;
    for v in phi2.data.iter_mut() { *v /= 2.0; }
    Stages { r_all, q_all, phi2, method }
}
fn lambda_all(s: &Stages) -> Result<Vec<Vec<f64>>, String> { s.r_all.iter().map(|&r| get_lambda(&phi_rho(&s.phi2, r)?)).collect() }

#[test]
fn stage_lambda() {
    replay("stage_lambda", 30, |c, mut w| {
        let s = stage_inputs(c);
        for &r in &s.r_all {
            match phi_rho(&s.phi2, r).and_then(|m| get_lambda(&m)) {
                Err(m) => { w.err(&m); break; }
                Ok(l) => { w.tok(&l.len().to_string()); w.vec(&l); w.tok(";"); }
            }
        }
        w.done()
    });
}

#[test]
fn stage_param() {
    replay("stage_param", 30, |c, mut w| {
        let s = stage_inputs(c);
        match skat_meta_optimal_param(&s.phi2, &s.r_all) {
            Err(m) => w.err(&m),
            Ok(p) => { w.nums(&[p.mu_q, p.var_q, p.ker_q, p.var_remain, p.df]); w.nums(&p.tau); w.tok(&p.lambda.len().to_string()); w.vec(&p.lambda); }
        }
        w.done()
    });
}

#[test]
fn stage_each() {
    replay("stage_each", 30, |c, mut w| {
        let s = stage_inputs(c);
        match lambda_all(&s).and_then(|l| skat_optimal_each_q(&s.q_all, &l, s.method)) {
            Err(m) => w.err(&m),
            Ok(e) => { w.num(e.pmin); w.nums(&e.pval); w.nums(&e.pmin_q); }
        }
        w.done()
    });
}

fn stage_int(name: &str, davies: bool) {
    replay(name, 30, |c, mut w| {
        let s = stage_inputs(c);
        let param = skat_meta_optimal_param(&s.phi2, &s.r_all).unwrap();
        let each = skat_optimal_each_q(&s.q_all, &lambda_all(&s).unwrap(), s.method).unwrap();
        let re = if davies { integrate_davies(&each.pmin_q, &param, &s.r_all) } else { integrate_liu(&each.pmin_q, &param, &s.r_all) };
        match re {
            Err(e) => w.err(&e.to_string()),
            Ok(r) => w.nums(&[r.value, r.abs_error, r.subdivisions as f64]),
        }
        w.done()
    });
}
#[test] fn stage_intdavies() { stage_int("stage_intdavies", true); }
#[test] fn stage_intliu() { stage_int("stage_intliu", false); }

fn lam_q(c: &Case) -> (Vec<f64>, f64) {
    let lam = lamgen(c.u("kind"), c.u("r") as usize, c.u("seed"));
    let s = sum(&lam, false);
    let f = c.f("f");
    (lam, if s > 0.0 { f * s } else { f })
}

#[test]
fn davies() {
    replay("davies", 100, |c, mut w| {
        let (lam, q) = lam_q(c);
        match skat_davies(q, &lam, c.b("acc")) {
            Err(m) => w.err(&m),
            Ok(d) => { w.tok(&d.ifault.to_string()); w.num(d.qq); w.nums(&d.trace); }
        }
        w.done()
    });
}

#[test]
fn liu() {
    replay("liu", 100, |c, mut w| {
        let (lam, q) = lam_q(c);
        match get_liu_params_mod_lambda(&lam).and_then(|p| Ok((p, get_liu_pval_mod_lambda(q, &lam)?))) {
            Err(m) => w.err(&m),
            Ok((p, v)) => w.nums(&[p.l, p.d, p.mu_q, p.mu_x, p.sigma_q, p.sigma_x, v]),
        }
        w.done()
    });
}

/// C's "%e".
fn c_e(x: f64) -> String {
    let s = format!("{x:.6e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

#[test]
fn get_pvalue_lambda_() {
    replay("pvlambda", 100, |c, mut w| {
        let (lam, q) = lam_q(c);
        match get_pvalue_lambda(&lam, q) {
            Err(m) => w.err(&m),
            Ok(g) => {
                w.nums(&[g.p_value, g.p_val_liu, g.is_converge as f64]);
                if g.p_value == 0.0 {
                    let t = liu_zero_threshold(q, &get_liu_params_mod_lambda(&lam).unwrap());
                    w.tok(&format!("Pvalue_<_{}", t.map(c_e).unwrap_or("NA".to_string())));
                } else {
                    w.tok("-");
                }
            }
        }
        w.done()
    });
}

#[test]
fn qfc_() {
    let fs = [0.01, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0, -1.0, 0.0];
    replay("qfc", 100, |c, mut w| {
        let seed = c.u("seed");
        let x: Vec<u64> = rnd(seed, 8).iter().map(|v| *v as u64).collect();
        let r = [1usize, 2, 3, 5, 8, 20][(x[0] % 6) as usize];
        let mut lam = lamgen([0, 1, 3, 5, 7][(x[1] % 5) as usize], r, seed);
        let mut nc: Vec<f64> = if x[2] % 3 == 0 { rnd(seed + 5, r).iter().map(|v| v / M as f64 * 3.0).collect() } else { vec![0.0; r] };
        let mut df: Vec<i32> = rnd(seed + 9, r).iter().map(|v| 1 + (*v as u64 % 3) as i32).collect();
        if x[3] % 40 == 0 { df[0] = -1; }
        if x[3] % 40 == 1 { nc[0] = -1.0; }
        if x[3] % 40 == 2 { lam = vec![0.0; r]; }
        let sigma = [0.0, 0.0, 0.5, 2.0][(x[4] % 4) as usize];
        let lim = [10000, 10000, 200, 30, 5][(x[5] % 5) as usize];
        let acc = [1e-4, 1e-6, 1e-10, 1e-13, 0.05][(x[6] % 5) as usize];
        let f = fs[(x[7] % 14) as usize];
        let a: Vec<f64> = (0..r).map(|i| lam[i] * df[i] as f64).collect();
        let b: Vec<f64> = (0..r).map(|i| lam[i] * nc[i]).collect();
        let q = f * (sum(&a, false) + sum(&b, false));
        let o = qfc(&lam, &nc, &df, sigma, q, lim, acc);
        w.tok(&o.ifault.to_string());
        w.num(o.res);
        w.nums(&o.trace);
        w.done()
    });
}

