// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Times the steps of `solve(S, g, sparse = TRUE)` on a synthetic sparse relationship matrix
//! (the matrices of validation/cholmod/make_key.R, whose TIMING=1 measures R on the same):
//!   cargo run --release -p fast_cholmod --example bench_solve -- <n> <per mille of pairs within a family>
#[path = "../tests/common/mod.rs"]
mod common;
use common::*;
use fast_cholmod::matrix176::{Solver, SymCsc};
use std::time::Instant;

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut b = f64::INFINITY;
    for _ in 0..reps { let t = Instant::now(); f(); b = b.min(t.elapsed().as_secs_f64()); }
    b
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(50000);
    let dens: u64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(300);
    let seed = 77000 + dens;
    let (i, j, x) = gen("fam", n, seed, dens, 20);
    let t = Instant::now();
    let grm = SymCsc::from_triplets(n, false, &i, &j, &x).unwrap();
    let t_csc = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let sub = grm.subset(&index(1, n, seed)).unwrap();
    let t_sub = t.elapsed().as_secs_f64();
    let wt = weights(seed, n);
    let tau2 = 0.371826171875;
    let mut s = sub.clone();
    for v in s.x.iter_mut() { *v *= tau2; }
    let d: Vec<f64> = s.diag().iter().zip(&wt).map(|(d, w)| d + (1.0 / w) * 1.0).collect();
    let s = s.with_diag(&d);
    let mut solver = Solver::new(&s).unwrap();
    let t_new = best(3, || { solver = Solver::new(&s).unwrap(); });
    let t_refactor = best(5, || solver.refactor(&s).unwrap());
    let g = rhs(100, n, seed, 1);       // a common variant: about one in five entries
    let rare = rhs(1, n, seed, 1);      // a rare one: about two in a thousand
    let dense = rhs(1000, n, seed, 1);
    let mut sink = 0.0;
    let t_solve = best(20, || sink += solver.quad(&g));
    let t_rare = best(20, || sink += solver.quad(&rare));
    let t_dense = best(20, || sink += solver.quad(&dense));
    println!("n={n} dens={dens} nnz={} lnz={} | triplets_to_columns_s={t_csc:.4} subset_s={t_sub:.4} analyse_and_factorise_s={t_new:.4} refactor_s={t_refactor:.4} solve_and_product_s={t_solve:.5} rare_s={t_rare:.5} dense_s={t_dense:.5} ({sink:e})",
        s.x.len(), solver.factor.x.len());
}
