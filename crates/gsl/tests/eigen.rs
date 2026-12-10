// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_gsl::v26::eigen against GSL 2.6 over OpenBLAS 0.3.9 in the pinned GEMMA binary, every
//! bit (tests/fixtures/v26_eigen_symm.txt and v26_libm_hypot.txt, made by
//! validation/gsl/gen_eigen.c, whose matrices are repeated here): the eigenvalues in the
//! order the routine leaves them and the matrix as it is afterwards, for symmetric matrices
//! of 1 to 12 rows of eleven kinds, and of 13 to 48 rows.
mod common;
use common::*;
use fast_gsl::v26::eigen;

/// The matrix of a kind: 0 random, 1 random with an upper triangle of other numbers, 2
/// diagonal, 3 `c0 I + c1 J` of small integers (an eigenvalue repeated n - 1 times), 4 mostly
/// zeros, 5 rank one plus a diagonal of 2^-40 (near singular), 6 exponents from -400 to 400,
/// 7 subnormal numbers off the diagonal, 8 small integers, 9 random of 13 to 48 rows, 10
/// tridiagonal with some tiny off-diagonal elements.
fn fill(g: &mut Gen, kind: usize, n: usize) -> Vec<f64> {
    let mut a = vec![0.0f64; n * n];
    let u: Vec<f64> = if kind == 5 { (0..n).map(|_| g.rd()).collect() } else { Vec::new() };
    let (mut c0, mut c1) = (0.0, 0.0);
    if kind == 3 { c0 = g.ri(-9, 9); c1 = g.ri(-9, 9); }
    for i in 0..n {
        for j in 0..=i {
            let v = match kind {
                0 | 1 | 9 => g.rd(),
                2 => if i == j { g.rd() } else { 0.0 },
                3 => if i == j { c0 + c1 } else { c1 },
                4 => { let z = g.next() % 5; let v = g.rd(); if z < 3 { 0.0 } else { v } }
                5 => { let mut v = u[i] * u[j]; if i == j { let e = g.rd(); v += e * p2(-40); } v }
                6 => g.rde(-400, 400, true),
                7 => if i == j { g.rd() } else { g.rde(-1074, -1010, true) },
                8 => g.ri(-3, 3),
                _ => {
                    let dd = i - j;
                    let mut v = if dd <= 1 { g.rd() } else { 0.0 };
                    if dd == 1 && g.next() % 4 == 0 { v *= p2(-60); }
                    v
                }
            };
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
    if kind == 1 { for i in 0..n { for j in i + 1..n { a[i * n + j] = g.rd(); } } }
    a
}

#[test]
fn eigen_symm() {
    let mut by_kind = [0usize; 11];
    let words = replay("eigen_symm", 1032, |c| {
        let mut g = c.gen();
        let (kind, n) = (c.u("kind"), c.u("n"));
        by_kind[kind] += 1;
        let mut a = fill(&mut g, kind, n);
        let e = eigen::eigen_symm(&mut a, n);
        let mut out = vec![0u64];
        out.extend(dw(&e));
        out.extend(dw(&a));
        out
    });
    assert!(by_kind.iter().all(|&k| k >= 72), "{by_kind:?}");
    assert!(words > 1032 * 2, "{words} words");
}

#[test]
fn hypot() {
    let words = replay("libm_hypot", 160, |c| {
        let mut g = c.gen();
        (0..c.u("n")).map(|_| {
            let (x, y);
            match c.u("range") {
                0 => { x = g.rd(); y = g.rd(); }
                1 => { x = g.rde(-1074, 1023, true); y = g.rde(-1074, 1023, true); }
                2 => { x = g.rde(-1074, 1023, true); y = x * g.rd(); }
                3 => { x = g.rde(480, 1023, true); y = x * g.rd(); }
                4 => { x = g.rde(-1074, -430, true); y = x * g.rd(); }
                5 => { x = g.rd(); y = x * g.scaled(40, 30); }
                6 => { x = g.rde(-1074, -1000, true); y = g.rde(-1074, -1000, true); }
                7 => { x = g.ri(-40, 40); y = g.ri(-40, 40); }
                8 => {
                    let z = g.next() % 6;
                    let (mut a, mut b) = (0.0, 0.0);
                    a += g.rd();
                    b += g.rd();
                    if z == 0 { a = 0.0; }
                    if z == 1 { b = -0.0; }
                    if z == 2 { a = f64::INFINITY; }
                    if z == 3 { b = f64::NEG_INFINITY; }
                    if z == 4 { a = f64::from_bits(0x7ff8_0000_0000_0000); }
                    x = a; y = b;
                }
                _ => { x = g.rd(); y = f64::from_bits(x.to_bits().wrapping_add(g.next() % 9).wrapping_sub(4)); }
            }
            note(|| hx(&[x, y]));
            eigen::hypot(x, y).to_bits()
        }).collect()
    });
    assert_eq!(words, 327_680);
}
