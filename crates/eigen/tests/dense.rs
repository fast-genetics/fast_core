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

/// The kernels that write into buffers of the caller against the ones that return a matrix
/// (which the fixture checks against Eigen): every bit, for every size up to 31 rows, with
/// buffers that held other numbers before.
#[test]
fn into_buffers() {
    let mut state = 0x9e3779b97f4a7c15u64;
    let mut unif = move || { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
    let mut checked = 0;
    for n in 1..32usize {
        // a positive definite matrix, a general one and a rectangular one
        let g = Mat::new(n, n, (0..n * n).map(|_| unif() * 2.0 - 1.0).collect());
        let mut spd = e::tmat_mul(&g, &g);
        for i in 0..n { spd.d[i * n + i] += 0.5 + unif(); }
        let cols = 1 + n % 5;
        let rect = Mat::new(n, cols, (0..n * cols).map(|_| unif() * 4.0 - 2.0).collect());
        let z: Vec<f64> = (0..n).map(|_| unif() * 6.0 - 3.0).collect();
        assert!(same(e::row_quad_of(&z, &g.d), e::row_quad(&z, &g)), "row_quad_of, {n}");
        let mut junk = |len: usize| -> Vec<f64> { (0..len).map(|_| unif() * 1e6).collect() };

        let mut c = junk(n * n);
        e::mat_mul_into(&g.d, n, n, &spd.d, n, &mut c);
        assert!(same_mat(&Mat::new(n, n, c), &e::mat_mul(&g, &spd)), "mat_mul_into, {n}");
        let mut c = junk(n * cols);
        e::scaled_mat_mul_into(0.5, &g.d, n, n, &rect.d, cols, true, &mut c);
        assert!(same_mat(&Mat::new(n, cols, c), &e::scaled_mat_mul(0.5, &g, &rect, true)), "scaled_mat_mul_into, {n}");
        let mut c = junk(cols * n);
        e::tmat_mul_into(&rect.d, n, cols, &g.d, n, &mut c);
        assert!(same_mat(&Mat::new(cols, n, c), &e::tmat_mul(&rect, &g)), "tmat_mul_into, {n}");

        let (l, ok) = e::llt(&spd).unwrap();
        let mut a = spd.d.clone();
        let mut scratch = junk(n * n);
        assert_eq!(e::llt_in_place(&mut a, n, &mut scratch), ok);
        assert!(same_mat(&Mat::new(n, n, a.clone()), &l), "llt_in_place, {n}");
        // a matrix on which the factorisation stops
        let mut bad = spd.clone();
        bad.d[(n / 2) * n + n / 2] = -1.0;
        let (lb, okb) = e::llt(&bad).unwrap();
        let mut ab = bad.d.clone();
        assert_eq!(e::llt_in_place(&mut ab, n, &mut scratch), okb);
        assert!(!okb && same_mat(&Mat::new(n, n, ab), &lb), "llt_in_place on a matrix that is not positive definite, {n}");

        let mut x = rect.d.clone();
        e::solve_lower_in_place(&l.d, n, &mut x, cols);
        assert!(same_mat(&Mat::new(n, cols, x), &e::solve_lower(&l, &rect).unwrap()), "solve_lower_in_place, {n}");
        let mut x = Mat::identity(n).d;
        e::solve_lower_in_place(&l.d, n, &mut x, n);
        assert!(same_mat(&Mat::new(n, n, x), &e::solve_lower(&l, &Mat::identity(n)).unwrap()), "solve_lower_in_place with the identity, {n}");
        checked += 8;
    }
    assert_eq!(checked, 248);
}
