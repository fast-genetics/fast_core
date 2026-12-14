// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `eigen_symmetric_values` and `chol_pivot` against R 4.5.2 over OpenBLAS 0.3.34 (Haswell
//! kernels, one thread), every bit: tests/fixtures/eigen.txt and chol.txt, made by
//! validation/skat/make_key.R (every third line of its files; `FAST_SKAT_KEY=<directory>`
//! reads a whole key).
use fast_r_openblas::{chol_pivot, eigen_symmetric_values, Matrix};
#[path = "../../skat/tests/common/mod.rs"]
mod keyfile;
use keyfile::*;
const PREFIX: &str = "";
/// The correlations of the script's matrices "rm": c(0, 0.1^2, 0.2^2, 0.3^2, 0.5^2, 0.5, 1).
const GRID: [f64; 7] = [0.0, 0.1 * 0.1, 0.2 * 0.2, 0.3 * 0.3, 0.5 * 0.5, 0.5, 1.0];

#[test]
fn eigen() {
    replay("eigen", 100, |c, mut w| {
        let p = c.u("p") as usize;
        let mut s = Matrix { nrow: p, ncol: p, data: make_phi(c.s("kind"), p, c.u("seed")) };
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
            let g = GRID[c.u("seed") as usize - 1];
            let r = if g < 0.999 { g } else { 0.999 };
            let mut m = Matrix::zeros(p, p);
            for j in 0..p { for i in 0..p { m.data[i + j * p] = (if i == j { 1.0 - r } else { 0.0 }) + r; } }
            m
        } else { Matrix { nrow: p, ncol: p, data: make_phi(c.s("kind"), p, c.u("seed")) } };
        let l = chol_pivot(&a).unwrap();
        w.vec(&l.r.data);
        w.vec(&l.pivot.iter().map(|&v| v as f64).collect::<Vec<f64>>());
        w.tok(&l.rank.to_string());
        w.done()
    });
}

