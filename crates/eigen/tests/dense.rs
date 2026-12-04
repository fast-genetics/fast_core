// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! The dense kernels against Eigen 3.3.9 itself (`tests/dense_fixture.tsv`, made by
//! validation/eigen/make_key.sh with R's compiler flags): every bit of every result.
use fast_eigen::v339::{self as e, Mat};

fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn v(s: &str) -> Vec<f64> { s.split(' ').filter(|t| !t.is_empty()).map(h).collect() }
fn sq(s: &str, n: usize) -> Mat { Mat::new(n, n, v(s)) }
fn same(a: f64, b: f64) -> bool { if a.is_nan() || b.is_nan() { a.is_nan() && b.is_nan() } else { a.to_bits() == b.to_bits() } }
fn same_mat(a: &Mat, b: &Mat) -> bool { a.r == b.r && a.c == b.c && a.d.iter().zip(&b.d).all(|(x, y)| same(*x, *y)) }
/// The same up to the sign of a zero.
fn near(a: &Mat, b: &Mat) -> bool { a.d.iter().zip(&b.d).all(|(x, y)| same(*x, *y) || (*x == 0.0 && *y == 0.0)) }

/// hyprcoloc's exponent of a Bayes factor from the kernels: the matrices and the number.
fn bf(s: &Mat, z: &[f64], w: &[f64]) -> Option<(Mat, Mat, Mat, Mat, f64)> {
    let n = s.r;
    let mut wd = Mat::zeros(n, n);
    for i in 0..n { wd.set(i, i, w[i]); }
    let adj = e::mat_mul(&e::mat_mul(&wd, s), &wd);
    let id = Mat::identity(n);
    let zl = e::solve_lower(&e::llt(s).ok()?.0, &id).ok()?;
    let sum = Mat::new(n, n, s.d.iter().zip(&adj.d).map(|(a, b)| a + b).collect());
    let zal = e::solve_lower(&e::llt(&sum).ok()?.0, &id).ok()?;
    let c = e::scaled_mat_mul(0.5, &e::tmat_mul(&zal, &zal), &adj, true);
    let siginv = e::mat_mul(&c, &e::tmat_mul(&zl, &zl));
    let out = -fast_libm::log(e::prod_seq(n, |i| zl.at(i, i)) / e::prod_seq(n, |i| zal.at(i, i))) + e::row_quad(z, &siginv);
    Some((adj, zl, zal, siginv, out))
}

#[test]
fn as_eigen() {
    let path = std::env::var("EIGEN_DENSE_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/dense_fixture.tsv").to_string());
    let text = std::fs::read_to_string(path).unwrap();
    let mut per: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
    let (mut total, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let n: usize = f[1].parse().unwrap();
        let mut zero_sign = false;
        let ok: Option<bool> = match f[0] {
            "llt" => e::llt(&sq(f[2], n)).ok().map(|(m, good)| same_mat(&m, &sq(f[3], n)) && good == (f[4] == "1")),
            "solve" => e::solve_lower(&sq(f[2], n), &Mat::identity(n)).ok().map(|x| same_mat(&x, &sq(f[3], n))),
            "mm" => { let (got, want) = (e::mat_mul(&sq(f[2], n), &sq(f[3], n)), sq(f[4], n)); zero_sign = near(&got, &want); Some(same_mat(&got, &want)) }
            "mmm" => { let a = sq(f[2], n); let (got, want) = (e::mat_mul(&e::mat_mul(&a, &sq(f[3], n)), &a), sq(f[4], n)); zero_sign = near(&got, &want); Some(same_mat(&got, &want)) }
            "tmm" => { let a = sq(f[2], n); let (got, want) = (e::tmat_mul(&a, &a), sq(f[3], n)); zero_sign = near(&got, &want); Some(same_mat(&got, &want)) }
            "htmm" => { let a = sq(f[2], n); let (got, want) = (e::scaled_mat_mul(0.5, &e::tmat_mul(&a, &a), &sq(f[3], n), true), sq(f[4], n)); zero_sign = near(&got, &want); Some(same_mat(&got, &want)) }
            "chain" => { let (a, b) = (sq(f[2], n), sq(f[3], n)); let c = e::scaled_mat_mul(0.5, &e::tmat_mul(&a, &a), &b, true); let (got, want) = (e::mat_mul(&c, &e::tmat_mul(&b, &b)), sq(f[4], n)); zero_sign = near(&got, &want); Some(same_mat(&got, &want)) }
            "rowquad" => Some(same(e::row_quad(&v(f[2]), &sq(f[3], n)), h(f[4]))),
            "bf" => bf(&sq(f[2], n), &v(f[3]), &v(f[4])).map(|(adj, zl, zal, si, out)| {
                let parts = [same_mat(&adj, &sq(f[5], n)), same_mat(&zl, &sq(f[6], n)), same_mat(&zal, &sq(f[7], n)), same_mat(&si, &sq(f[8], n)), same(out, h(f[9]))];
                if parts.iter().any(|p| !p) && std::env::var("EIGEN_VERBOSE").is_ok() { eprintln!("bf n={n}: adjZ {} ZL {} ZAL {} SIGINV {} out {}", parts[0], parts[1], parts[2], parts[3], parts[4]); }
                parts.iter().all(|p| *p)
            }),
            other => panic!("kernel {other}"),
        };
        total += 1;
        let c = per.entry(f[0].to_string()).or_default(); c.0 += 1;
        match ok { None => c.2 += 1, Some(true) => {}, Some(false) => { bad += 1; c.1 += 1; if c.1 <= 3 { eprintln!("differs: {} n={n}{}", f[0], if zero_sign { " (only in the sign of zeros)" } else { "" }); } } }
    }
    for (k, (a, b, s)) in &per { eprintln!("{k}: {a} lines, {b} differ, {s} beyond the ported sizes"); }
    assert!(total > 100 && bad == 0, "{bad} of {total} results differ from Eigen");
}
