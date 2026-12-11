// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_skat::v225 and the routines of R under it against SKAT 2.2.5 itself (R 4.5.2,
//! OpenBLAS 0.3.34 with its Haswell kernels on one thread, glibc 2.31), every bit:
//! tests/fixtures/*.txt, made by validation/skat/make_key.R in the image of SAIGE 1.5.3. A
//! line holds the parameters of a synthetic case, which this file builds again with the
//! generator of the script, and R's results; an R error is compared with its message.
//! `FAST_SKAT_KEY=<directory>` reads another key made by the same script (all its lines, or
//! with every number written).
use fast_base::is_na;
use fast_r_openblas::{chol_pivot, eigen_symmetric_values, Matrix};
use fast_rstats::stats::integrate::{integrate, IntegrateError};
use fast_rstats::stats::summary::sum;
use fast_skat::v225::*;
use std::collections::HashMap;

// ---- the generator of the script
const M: u64 = 67108859;
fn rnd(seed: u64, n: usize) -> Vec<f64> {
    (1..=n as u64).map(|i| {
        let v = (i * 7919 + seed * 104729) % M;
        let w = (v * v + 12345) % M;
        ((w * 48271 + i) % M) as f64
    }).collect()
}
fn pow2(e: i32) -> f64 { f64::from_bits(((e + 1023) as u64) << 52) }
fn rmod(x: f64, m: f64) -> f64 { x - (x / m).floor() * m }

fn unif(p: usize, seed: u64) -> Matrix {
    let u: Vec<f64> = rnd(seed, p * p).iter().map(|w| w / M as f64 - 0.5).collect();
    let mut s = Matrix::zeros(p, p);
    for j in 0..p { for i in 0..p { s.data[i + j * p] = if i >= j { u[i + j * p] } else { u[j + i * p] }; } }
    s
}

fn make_phi(kind: &str, p: usize, seed: u64) -> Matrix {
    let mut phi = Matrix::zeros(p, p);
    match kind {
        "gram" | "lowrank" | "negdef" | "indef" => {
            let m = if kind == "lowrank" { (p / 3).max(1) } else { p + 5 };
            let a: Vec<f64> = rnd(seed, m * p).iter().map(|w| rmod(*w, 7.0) - 3.0).collect();
            for j in 0..p { for i in 0..p {
                let mut s = 0.0;
                for r in 0..m { s += a[r + i * m] * a[r + j * m]; }
                phi.data[i + j * p] = s / m as f64;
            } }
            if kind == "negdef" { for v in phi.data.iter_mut() { *v = -*v; } }
            if kind == "indef" { for i in 0..p { phi.data[i + i * p] -= 2.0; } }
        }
        "rare" => {
            let n = 200usize;
            let mut g = vec![0.0f64; n * p];
            let w = rnd(seed, 3 * p);
            for j in 0..p {
                let r1 = rmod(w[3 * j], 12.0) as usize;
                let r2 = rmod(w[3 * j + 1], n as f64) as usize;
                let k = rmod(w[3 * j + 2], 3.0);
                g[r1 + j * n] += 1.0;
                if k == 1.0 { g[r2 + j * n] += 1.0; }
                if k == 2.0 { g[r1 + j * n] += 1.0; }
            }
            let cs: Vec<f64> = (0..p).map(|j| g[j * n..(j + 1) * n].iter().sum()).collect();
            let wt: Vec<f64> = (0..p).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect();
            for j in 0..p { for i in 0..p {
                let mut s = 0.0;
                for r in 0..n { s += g[r + i * n] * g[r + j * n]; }
                phi.data[i + j * p] = (n as f64 * s - cs[i] * cs[j]) / n as f64 * (wt[i] * wt[j]);
            } }
        }
        "dup" => { let v = (rmod(rnd(seed, 1)[0], 5.0) + 1.0) / 4.0; for x in phi.data.iter_mut() { *x = v; } }
        "rank1" => {
            let v: Vec<f64> = rnd(seed, p).iter().map(|w| rmod(*w, 5.0) - 2.0).collect();
            for j in 0..p { for i in 0..p { phi.data[i + j * p] = (0.0 + v[i] * v[j]) / 8.0; /* outer() is a matrix product: no -0 */ } }
        }
        "diag" => { let d = rnd(seed, p); for i in 0..p { phi.data[i + i * p] = rmod(d[i], 4.0) / 2.0; } }
        "zero" => {}
        "unif" => phi = unif(p, seed),
        "graded" => {
            phi = unif(p, seed);
            for j in 0..p { for i in 0..p { phi.data[i + j * p] *= pow2(-(((i + j + 2) % 60) as i32)); } }
        }
        "ident1" => { for j in 0..p { for i in 0..p { phi.data[i + j * p] = if i == j { 2.0 } else { 1.0 }; } } }
        "cluster" => {
            phi = unif(p, seed);
            for j in 0..p { for i in 0..p { phi.data[i + j * p] = (if i == j { ((i + 1) % 3) as f64 } else { 0.0 }) + phi.data[i + j * p] * pow2(-33); } }
        }
        k => panic!("kind {k}"),
    }
    phi
}

fn make_score(phi: &Matrix, seed: u64, sc: f64, same: bool) -> Vec<f64> {
    let p = phi.ncol;
    rnd(seed + 17, p).iter().enumerate().map(|(i, w)| {
        let mut z = (w / M as f64 - 0.5) * 2.0 * sc;
        if same { z = z.abs(); }
        z * phi.data[i + i * p].abs().sqrt()
    }).collect()
}

fn lamgen(kind: u64, r: usize, seed: u64) -> Vec<f64> {
    let u: Vec<f64> = rnd(seed, r).iter().map(|w| w / M as f64).collect();
    (0..r).map(|k| {
        let i = k + 1;
        match kind {
            0 => u[k],
            1 => u[k] * u[k],
            2 => pow2(-((k % 900) as i32)),
            3 => u[k] - 0.3,
            4 => if k == 0 { 1000.0 } else { u[k] },
            5 => 1.0,
            6 => u[k] * pow2(-300),
            7 => u[k] * ((i % 3) as f64 - 1.0),
            8 => u[k] * u[k] / i as f64,
            9 => u[k] * pow2(300),
            _ => panic!(),
        }
    }).collect()
}

// ---- reading and comparing
fn key(name: &str) -> String {
    let dir = std::env::var("FAST_SKAT_KEY").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures").to_string());
    std::fs::read_to_string(format!("{dir}/{name}.txt")).unwrap_or_else(|e| panic!("{dir}/{name}.txt: {e}"))
}
struct Case<'a> { p: HashMap<&'a str, &'a str> }
impl Case<'_> {
    fn s(&self, k: &str) -> &str { self.p.get(k).unwrap_or_else(|| panic!("no {k}")) }
    fn u(&self, k: &str) -> u64 { self.s(k).parse().unwrap() }
    fn i(&self, k: &str) -> i32 { self.s(k).parse().unwrap() }
    fn f(&self, k: &str) -> f64 { self.s(k).parse().unwrap() }
    fn b(&self, k: &str) -> f64 { hex(self.s(k)) }
}
fn hex(s: &str) -> f64 {
    match s { "NaN" => f64::NAN, "NA" => fast_base::NA_REAL, _ => f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
}
fn same(tok: &str, got: f64) -> bool {
    match tok { "NaN" => got.is_nan() && !is_na(got), "NA" => is_na(got), _ => !got.is_nan() && u64::from_str_radix(tok, 16).map(|b| b == got.to_bits()).unwrap_or(false) }
}
fn hash(x: &[f64]) -> String {
    const M1: u64 = 2147483647;
    const M2: u64 = 2147483629;
    let (mut h1, mut h2, mut w1, mut w2) = (0u64, 0u64, 1u64, 1u64);
    for &v in x {
        let b = if is_na(v) { 1.0f64.to_bits() } else if v.is_nan() { 0 } else { v.to_bits() };
        for sh in [48, 32, 16, 0] {
            let ch = (b >> sh) & 0xffff;
            h1 += (ch * w1) % M1;
            h2 += ((ch + 1) * w2) % M2;
            w1 = (w1 * 65599) % M1;
            w2 = (w2 * 65537) % M2;
        }
    }
    format!("h:{:08x}{:08x}", h1 % M1, h2 % M2)
}
/// The words of a line after the bar, compared one result at a time.
struct Want<'a> { t: Vec<&'a str>, at: usize, ok: bool }
impl<'a> Want<'a> {
    fn new(body: &'a str) -> Self { Want { t: body.split_whitespace().collect(), at: 0, ok: true } }
    fn next(&mut self) -> &'a str { let s = self.t.get(self.at).copied().unwrap_or("<end>"); self.at += 1; s }
    fn num(&mut self, got: f64) { let t = self.next(); if !same(t, got) { self.ok = false; } }
    fn nums(&mut self, got: &[f64]) { for &g in got { self.num(g); } }
    fn tok(&mut self, got: &str) { if self.next() != got { self.ok = false; } }
    /// What the script's `words()` wrote for a vector of this length.
    fn vec(&mut self, got: &[f64]) {
        if got.is_empty() { return self.tok("-"); }
        if self.t.get(self.at).is_some_and(|s| s.starts_with("h:")) { let h = hash(got); self.tok(&h) } else { self.nums(got) }
    }
    /// An R error: the rest of the line is "E" and the message.
    fn err(&mut self, msg: &str) { let rest = self.t[self.at.min(self.t.len())..].join(" "); self.at = self.t.len(); if rest != format!("E {msg}") { self.ok = false; } }
    fn done(mut self) -> bool { if self.at != self.t.len() { self.ok = false; } self.ok }
}
/// Runs `f` on every line of a key file; `f` returns whether the line is reproduced.
fn replay(name: &str, min: usize, mut f: impl FnMut(&Case, Want) -> bool) {
    let text = key(name);
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let (head, body) = line.split_once('|').expect("a bar");
        let p: HashMap<&str, &str> = head.split_whitespace().skip(1).map(|kv| kv.split_once('=').unwrap()).collect();
        n += 1;
        if !f(&Case { p }, Want::new(body)) {
            bad += 1;
            if bad <= 8 { eprintln!("differs: {}", &line[..line.len().min(330)]); }
        }
    }
    eprintln!("{name}: {} of {n} identical", n - bad);
    assert!(n >= min, "{name}: only {n} lines");
    assert_eq!(bad, 0, "{name}: {bad} of {n} lines differ");
}

fn rcorr(k: &str) -> Vec<f64> {
    match k { "saige" => optimal_grid().to_vec(), "zero" => vec![0.0], "half" => vec![0.5], "one" => vec![1.0], "two" => vec![0.0, 1.0], "three" => vec![0.0, 0.5, 1.0], "quarter" => vec![0.25], _ => panic!() }
}
fn met_inputs(c: &Case) -> (Vec<f64>, Matrix, Vec<f64>, Method) {
    let (p, seed) = (c.u("p") as usize, c.u("seed"));
    let mut phi = make_phi(c.s("kind"), p, seed);
    let e = pow2(c.i("e"));
    for v in phi.data.iter_mut() { *v *= e; }
    match c.s("flag") { "phinan" => phi.data[0] = f64::NAN, "phiinf" => phi.data[p - 1] = f64::INFINITY, _ => {} }
    let mut score = make_score(&phi, seed, c.f("sc"), c.u("same") == 1);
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

#[test]
fn eigen() {
    replay("eigen", 100, |c, mut w| {
        let mut s = make_phi(c.s("kind"), c.u("p") as usize, c.u("seed"));
        let e = pow2(c.i("e"));
        for v in s.data.iter_mut() { *v *= e; }
        match eigen_symmetric_values(&s) { Err(m) => w.err(&m), Ok(v) => w.vec(&v) }
        w.done()
    });
}

#[test]
fn chol() {
    replay("chol", 100, |c, mut w| {
        let p = c.u("p") as usize;
        let a = if c.s("kind") == "rm" {
            let g = optimal_grid()[c.u("seed") as usize - 1];
            let r = if g < 0.999 { g } else { 0.999 };
            let mut m = Matrix::zeros(p, p);
            for j in 0..p { for i in 0..p { m.data[i + j * p] = (if i == j { 1.0 - r } else { 0.0 }) + r; } }
            m
        } else { make_phi(c.s("kind"), p, c.u("seed")) };
        let l = chol_pivot(&a).unwrap();
        w.vec(&l.r.data);
        w.vec(&l.pivot.iter().map(|&v| v as f64).collect::<Vec<f64>>());
        w.tok(&l.rank.to_string());
        w.done()
    });
}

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

fn integrand(k: u64, x: f64) -> f64 {
    match k {
        1 => 1.0 / (1.0 + x * x),
        2 => x * (1.0 - x),
        3 => x.abs().sqrt(),
        4 => 1.0 / x.abs().sqrt(),
        5 => (x - 1.0 / 3.0).abs(),
        6 => 1.0 / ((x - 0.3) * (x - 0.3) + 1e-4),
        7 => if x > 0.4321 { 1.0 } else { 0.0 },
        8 => 1.0 / x,
        9 => ((((x - 2.0) * x + 3.0) * x - 1.0) * x + 0.5) * x,
        10 => x - x.floor(),
        11 => 1.0 / ((1.0 + x) * (1.0 + x)),
        12 => if x > 0.7 { f64::NAN } else { x },
        13 => 1.0 / (1.0 + x * x * x * x),
        14 => x.abs().sqrt() / (1.0 + x * x),
        15 => 1.0 / (1e-12 + x * x),
        16 => x * 0.0,
        17 => 1.0 / (x * (1.0 - x)).abs().sqrt(),
        18 => 1.0,
        _ => panic!(),
    }
}

#[test]
fn integrate_() {
    replay("integrate", 100, |c, mut w| {
        let k = c.u("f");
        let re = integrate(|x, y| { for (yi, &xi) in y.iter_mut().zip(x) { *yi = integrand(k, xi); } Ok(()) }, c.b("lo"), c.b("hi"), c.i("sub"), c.b("rel"), c.b("abs"), c.u("stop") == 1);
        match re {
            Err(e) => w.err(&e.to_string()),
            Ok(r) => { w.tok(&r.subdivisions.to_string()); w.tok(&r.ierr.to_string()); w.nums(&[r.value, r.abs_error]); }
        }
        let _: Option<IntegrateError> = None;
        w.done()
    });
}
