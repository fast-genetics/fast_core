// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `v0334::lapack::dsyevr_values_lower` and `dpstrf_upper` against the library itself as R
//! 4.5.2 calls it in `eigen(symmetric = TRUE, only.values = TRUE)` and `chol(pivot = TRUE)`,
//! every bit: tests/fixtures/v0334_r_eigen.txt and v0334_r_chol.txt, made by
//! validation/skat/make_key.R (every third line of its files eigen.txt and chol.txt;
//! `FAST_SKAT_KEY=<directory>` reads a whole key). R returns the eigenvalues largest first,
//! and zeroes the lower triangle before the factorisation.
use fast_openblas::v0334::lapack::{dpstrf_upper, dsyevr_values_lower};
#[path = "../../skat/tests/common/mod.rs"]
mod keyfile;
use keyfile::*;
const PREFIX: &str = "v0334_r_";
const GRID: [f64; 7] = [0.0, 0.1 * 0.1, 0.2 * 0.2, 0.3 * 0.3, 0.5 * 0.5, 0.5, 1.0];

#[test]
fn dsyevr() { dsyevr_key() }
/// The path of a processor without AVX2 and FMA: the same bits.
#[test]
fn dsyevr_portable_path() { fast_openblas::with_portable_path(dsyevr_key) }
fn dsyevr_key() {
    replay("eigen", 100, |c, mut w| {
        let p = c.u("p") as usize;
        let mut a = make_phi(c.s("kind"), p, c.u("seed"));
        let e = pow2(c.i("e"));
        for v in a.iter_mut() { *v *= e; }
        let mut v = vec![0.0f64; p];
        assert_eq!(dsyevr_values_lower(p, &mut a, p, &mut v), 0);
        v.reverse();
        w.vec(&v);
        w.done()
    });
}

#[test]
fn dpstrf() { dpstrf_key() }
#[test]
fn dpstrf_portable_path() { fast_openblas::with_portable_path(dpstrf_key) }
fn dpstrf_key() {
    replay("chol", 100, |c, mut w| {
        let p = c.u("p") as usize;
        let mut a = if c.s("kind") == "rm" {
            let g = GRID[c.u("seed") as usize - 1];
            let r = if g < 0.999 { g } else { 0.999 };
            let mut m = vec![0.0f64; p * p];
            for j in 0..p { for i in 0..p { m[i + j * p] = (if i == j { 1.0 - r } else { 0.0 }) + r; } }
            m
        } else { make_phi(c.s("kind"), p, c.u("seed")) };
        for j in 0..p { for i in j + 1..p { a[i + j * p] = 0.0; } }
        let f = dpstrf_upper(p, &mut a, p, -1.0);
        w.vec(&a);
        w.vec(&f.piv.iter().map(|&v| v as f64).collect::<Vec<f64>>());
        w.tok(&f.rank.to_string());
        w.done()
    });
}
