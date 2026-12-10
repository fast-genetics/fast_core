// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_gsl::v26::blas against the key of validation/gsl/gen_blas.c: the gsl_blas_* calls as
//! the pinned GEMMA binary runs them, every bit.
mod common;
use common::{dw, replay, Gen};
use fast_gsl::v26::blas;

fn sp(n: usize, inc: usize) -> usize { if n > 0 { (n - 1) * inc + 1 } else { 1 } }
fn fac(g: &mut Gen, v: usize) -> f64 { match v { 0 => 1.0, 1 => -1.0, 2 => 0.0, _ => g.rd() } }

#[test]
fn ddot() {
    replay("blas_ddot", 400, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (x, y) = (g.dv(sp(n, ix)), g.dv(sp(n, iy)));
        vec![blas::ddot(n, &x, ix, &y, iy).to_bits()]
    });
}

#[test]
fn daxpy() {
    replay("blas_daxpy", 400, |c| {
        let (n, ix, iy, v) = (c.u("n"), c.u("incx"), c.u("incy"), c.u("variant"));
        let mut g = c.gen();
        let (x, mut y) = (g.dv(sp(n, ix)), g.dv(sp(n, iy)));
        let al = fac(&mut g, v);
        blas::daxpy(n, al, &x, ix, &mut y, iy);
        dw(&y)
    });
}

#[test]
fn dgemv() {
    replay("blas_dgemv", 2000, |c| {
        let (m, n, tda, ix, iy, v) = (c.u("m"), c.u("n"), c.u("tda"), c.u("incx"), c.u("incy"), c.u("variant"));
        let t = c.s("trans").as_bytes()[0];
        let st = (0..4).find(|&s| [1, 1, 5, 2][s] == ix && [1, 3, 1, 7][s] == iy && (tda == n) == (s != 3)).unwrap();
        let (lx, ly) = if t == b'T' { (m, n) } else { (n, m) };
        let mut g = c.gen();
        let (a, x, mut y) = (g.dv(m * tda), g.dv(sp(lx, ix)), g.dv(sp(ly, iy)));
        let al = fac(&mut g, v);
        let be = fac(&mut g, (v + st + 1) % 4);
        blas::dgemv(t, m, n, al, &a, tda, &x, ix, be, &mut y, iy);
        dw(&y)
    });
}

#[test]
fn dgemm() {
    replay("blas_dgemm", 2200, |c| {
        let (m, n, k, pad, v) = (c.u("m"), c.u("n"), c.u("k"), c.u("pad"), c.u("variant"));
        let (ta, tb) = (c.s("ta").as_bytes()[0], c.s("tb").as_bytes()[0]);
        let (ar, ac) = if ta == b'T' { (k, m) } else { (m, k) };
        let (br, bc) = if tb == b'T' { (n, k) } else { (k, n) };
        let mut g = c.gen();
        let (a, b, mut cc) = (g.dv(ar * (ac + pad)), g.dv(br * (bc + pad)), g.dv(m * (n + pad)));
        let al = fac(&mut g, v);
        let be = fac(&mut g, (v + m + n) % 4);
        blas::dgemm(ta, tb, m, n, k, al, &a, ac + pad, &b, bc + pad, be, &mut cc, n + pad);
        dw(&cc)
    });
}

#[test]
fn dger() {
    replay("blas_dger", 1000, |c| {
        let (m, n, tda, ix, iy, v) = (c.u("m"), c.u("n"), c.u("tda"), c.u("incx"), c.u("incy"), c.u("variant"));
        let mut g = c.gen();
        let (mut a, x, y) = (g.dv(m * tda), g.dv(sp(m, ix)), g.dv(sp(n, iy)));
        let al = fac(&mut g, v);
        blas::dger(m, n, al, &x, ix, &y, iy, &mut a, tda);
        dw(&a)
    });
}

fn syr(part: &str, two: bool) {
    replay(part, 600, |c| {
        let (n, tda, ix, iy, v) = (c.u("n"), c.u("tda"), c.u("incx"), c.u("incy"), c.u("variant"));
        let u = c.s("uplo").as_bytes()[0];
        let mut g = c.gen();
        let (mut a, mut x, y) = (g.dv(n * tda), g.dv(sp(n, ix)), g.dv(sp(n, iy)));
        let al = fac(&mut g, v);
        if v == 1 && n > 2 { x[0] = 0.0; x[(n - 1) * ix] = -0.0; }
        if two { blas::dsyr2(u, n, al, &x, ix, &y, iy, &mut a, tda); } else { blas::dsyr(u, n, al, &x, ix, &mut a, tda); }
        dw(&a)
    });
}
#[test]
fn dsyr() { syr("blas_dsyr", false); }
#[test]
fn dsyr2() { syr("blas_dsyr2", true); }

#[test]
fn dsyrk() {
    replay("blas_dsyrk", 700, |c| {
        let (n, k, pad, v) = (c.u("n"), c.u("k"), c.u("pad"), c.u("variant"));
        let (u, t) = (c.s("uplo").as_bytes()[0], c.s("trans").as_bytes()[0]);
        let (ar, ac) = if t == b'T' { (k, n) } else { (n, k) };
        let mut g = c.gen();
        let (a, mut cc) = (g.dv(ar * (ac + pad)), g.dv(n * (n + pad)));
        let al = fac(&mut g, v);
        let be = fac(&mut g, (v + n) % 4);
        blas::dsyrk(u, t, n, k, al, &a, ac + pad, be, &mut cc, n + pad);
        dw(&cc)
    });
}
