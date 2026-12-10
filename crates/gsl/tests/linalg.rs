// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_gsl::v26::linalg against the key of validation/gsl/gen_linalg.c: GSL 2.6's LU and
//! Cholesky routines as the pinned GEMMA binary runs them, every bit.
mod common;
use common::{replay, Case, Gen};
use fast_gsl::v26::linalg as la;

fn small(g: &mut Gen) -> f64 { ((g.next() % 5) as i64 - 2) as f64 }

fn mat(g: &mut Gen, n: usize, tda: usize, kind: usize) -> Vec<f64> {
    let mut a: Vec<f64> = (0..n * tda).map(|_| if kind == 0 { g.rd() } else { small(g) }).collect();
    if kind == 2 && n > 1 { for j in 0..n { a[(n - 1) * tda + j] = a[j]; } }
    a
}

fn rows(out: &mut Vec<u64>, a: &[f64], n: usize, tda: usize) { for i in 0..n { for j in 0..n { out.push(a[i * tda + j].to_bits()); } } }

fn lu_case(c: &Case) -> Vec<u64> {
    let (n, tda, kind) = (c.u("n"), c.u("tda"), c.u("kind"));
    let mut g = c.gen();
    let mut a = mat(&mut g, n, tda, kind);
    let b = g.dv(n);
    let mut out = Vec::new();
    let mut p = vec![0usize; n];
    let signum = la::lu_decomp(&mut a, n, tda, &mut p);
    out.push(0);
    rows(&mut out, &a, n, tda);
    out.extend(p.iter().map(|&v| v as u64));
    out.push(signum as i64 as u64);
    let mut inv = vec![0.0; n * tda];
    out.push(la::lu_invert(&a, n, tda, &p, &mut inv, tda) as i32 as i64 as u64);
    rows(&mut out, &inv, n, tda);
    let mut x = vec![0.0; n];
    out.push(la::lu_solve(&a, n, tda, &p, &b, &mut x) as i32 as i64 as u64);
    out.extend(x.iter().map(|v| v.to_bits()));
    out.push(la::lu_lndet(&a, n, tda).to_bits());
    out.push(la::lu_det(&a, n, tda, signum).to_bits());
    out.push(la::lu_sgndet(&a, n, tda, signum) as i64 as u64);
    out
}

fn sym(g: &mut Gen, n: usize, tda: usize, kind: usize) -> Vec<f64> {
    let mut a: Vec<f64> = (0..n * tda).map(|_| g.rd()).collect();
    let b: Vec<f64> = (0..n * n).map(|_| if kind == 1 { small(g) } else { g.rd() * 0.0625 }).collect();
    let k = if kind == 1 { n - 1 } else { n };
    for i in 0..n {
        for j in 0..=i {
            let v = if kind == 2 { b[i * n + j] } else {
                let mut v = 0.0;
                for l in 0..k { v += b[i * n + l] * b[j * n + l]; }
                if kind == 0 && i == j { v += n as f64; }
                v
            };
            a[i * tda + j] = v;
            a[j * tda + i] = v;
        }
    }
    a
}

fn chol_case(c: &Case) -> Vec<u64> {
    let (n, tda, kind) = (c.u("n"), c.u("tda"), c.u("kind"));
    let mut g = c.gen();
    let mut a = sym(&mut g, n, tda, kind);
    let mut d = a.clone();
    let mut out = Vec::new();
    out.push(la::cholesky_decomp1(&mut a, n, tda) as i32 as i64 as u64);
    rows(&mut out, &a, n, tda);
    out.push(la::cholesky_decomp(&mut d, n, tda) as i32 as i64 as u64);
    rows(&mut out, &d, n, tda);
    out
}

#[test]
fn lu() { replay("lu", 800, lu_case); }
#[test]
fn cholesky() { replay("chol", 800, chol_case); }
#[test]
fn lu_recursive() { replay("lu_l3", 270, lu_case); }
#[test]
fn cholesky_recursive() { replay("chol_l3", 270, chol_case); }
