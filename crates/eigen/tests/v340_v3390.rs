// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! `fast_eigen::v340` and `fast_eigen::v3390` against Eigen 3.4.0 and 3.3.90 themselves
//! (`tests/v340_fixture.tsv`, `tests/v3390_fixture.tsv`, made by
//! validation/eigen/make_key_v340_v3390.sh from validation/eigen/sparse_key.cpp; the two keys
//! have the same inputs). Every bit of every result, with one exception: where an arithmetic
//! result is a NaN, any NaN is accepted (its sign follows the order of the operands in the
//! instruction the compiler chose: the two builds of the key differ in it, and so do processors
//! other than x86-64). The minimum and the maximum, which select a coefficient, are compared
//! with every bit, NaNs included.
use fast_eigen::{v340, v3390};
use std::collections::BTreeMap;

fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn v(s: &str) -> Vec<f64> { s.split(' ').filter(|t| !t.is_empty()).map(h).collect() }
fn us(s: &str) -> Vec<usize> { s.split(' ').filter(|t| !t.is_empty()).map(|t| t.parse().unwrap()).collect() }
fn same(a: f64, b: f64) -> bool { if a.is_nan() || b.is_nan() { a.is_nan() && b.is_nan() } else { a.to_bits() == b.to_bits() } }
fn exact(a: f64, b: f64) -> bool { a.to_bits() == b.to_bits() }
fn all_same(a: &[f64], b: &[f64]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| same(*x, *y)) }
fn codes(s: &str) -> Vec<u8> { (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect() }
fn lut(s: &str) -> [f64; 4] { let x = v(s); [x[0], x[1], x[2], x[3]] }
fn fnv(mut hh: u64, w: u64) -> u64 { for i in 0..8 { hh ^= (w >> (8 * i)) & 0xff; hh = hh.wrapping_mul(0x100000001b3); } hh }

#[derive(Clone, Copy, PartialEq)]
enum Version { V340, V3390 }

fn min_coeff(ver: Version, a: &[f64]) -> f64 { if ver == Version::V340 { v340::dense::min_coeff(a) } else { v3390::min_coeff(a) } }
fn max_coeff(ver: Version, a: &[f64]) -> f64 { if ver == Version::V340 { v340::dense::max_coeff(a) } else { v3390::max_coeff(a) } }

/// One ldlt line against the factorisation and what PWCoCo does with the inverse.
/// Returns (ok, the moved diag_min/diag_max agree with the key, D has a NaN).
fn ldlt_line(ver: Version, f: &[&str], by_columns: bool) -> (bool, bool, bool) {
    let n: usize = f[1].parse().unwrap();
    let m = v340::sparse::LowerMat { n, colptr: us(f[2]), row: us(f[3]), val: v(f[4]) };
    let fac = v340::sparse::Ldlt::compute(&m);
    let info: u32 = f[5].parse().unwrap();
    let mut ok = (info == 0) == fac.ok && fac.p == us(f[6]);
    let d = v(f[7]);
    let defined = if fac.ok { n } else { fac.n_diag_defined };
    ok &= d.len() == defined && all_same(&d, &fac.diag[..defined]);
    if info != 0 {
        return (ok && f[8] == "-", true, false);
    }
    let inv = if by_columns { fac.inverse_by_columns() } else { fac.inverse() };
    if let Some(hx) = f[8].strip_prefix("h:") {
        let mut hh = 0xcbf29ce484222325u64;
        for c in 0..n {
            hh = fnv(hh, (inv.colptr[c + 1] - inv.colptr[c]) as u64);
            for q in inv.colptr[c]..inv.colptr[c + 1] { hh = fnv(hh, inv.row[q] as u64); hh = fnv(hh, inv.val[q].to_bits()); }
        }
        ok &= format!("{hh:016x}") == hx;
    } else {
        let p: Vec<&str> = f[8].split('|').collect();
        ok &= inv.colptr == us(p[0]) && inv.row == us(p[1]) && all_same(&inv.val, &v(p[2]));
    }
    let dg = inv.diagonal();
    ok &= all_same(&dg, &v(f[9]));
    let mm = v(f[10]);
    let has_nan = fac.diag.iter().any(|x| x.is_nan());
    ok &= same(min_coeff(ver, &fac.diag), mm[0]) && same(max_coeff(ver, &fac.diag), mm[1]);
    let moved = same(fac.diag_min(), mm[0]) && same(fac.diag_max(), mm[1]);
    let diag_b: Vec<f64> = (0..n).map(|i| m.coeff(i, i)).collect();
    ok &= same(v340::dense::collinearity_max(&diag_b, &dg), h(f[11]));
    let (zr, zv) = (us(f[12]), v(f[13]));
    let z = v340::products::SparseVec { rows: &zr, vals: &zv };
    let zb = v340::products::sparse_row_times(z, &inv);
    ok &= all_same(&zb, &v(f[14]));
    ok &= same(v340::products::sparse_dot(z, &zb), h(f[15]));
    let (dd, b) = (v(f[16]), v(f[17]));
    ok &= all_same(&v340::products::times_diagonal_times(&inv, &dd, &b), &v(f[18]));
    ok &= same(v340::dense::cwise_dot(&zb, &dd, &b), h(f[19]));
    (ok, moved, has_nan)
}

fn check(ver: Version, file: &str) {
    let text = std::fs::read_to_string(format!("{}/tests/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let mut per: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let (mut moved_bad, mut moved_nan) = (0usize, 0usize);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let ok = match f[0] {
            "sum" => same(v340::dense::sum(&v(f[1])), h(f[2])),
            "sqnorm" => same(v340::dense::squared_norm(&v(f[1])), h(f[2])),
            "min" => exact(min_coeff(ver, &v(f[1])), h(f[2])),
            "max" => exact(max_coeff(ver, &v(f[1])), h(f[2])),
            "dot" => same(v340::dense::dot(&v(f[1]), &v(f[2])), h(f[3])),
            "cwdot" => same(v340::dense::cwise_dot(&v(f[1]), &v(f[2]), &v(f[3])), h(f[4])),
            "collin" => same(v340::dense::collinearity_max(&v(f[1]), &v(f[2])), h(f[3])),
            "msx" => all_same(&v340::dense::msx(&v(f[1])), &v(f[2])),
            "psq" | "pdot" => {
                let n: usize = f[1].parse().unwrap();
                let (a, la) = (codes(f[2]), lut(f[3]));
                let mut ok = true;
                for scalar in [true, false] {
                    v340::kernels::force_scalar(scalar);
                    ok &= if f[0] == "psq" {
                        same(v340::kernels::sqnorm_codes(&a, &la, n), h(f[4]))
                            && same(v340::kernels::sqnorm_codes_x4([&a, &a, &a, &a], [&la, &la, &la, &la], n)[2], h(f[4]))
                    } else {
                        let (b, lb) = (codes(f[4]), lut(f[5]));
                        same(v340::kernels::dot_codes(&a, &la, &b, &lb, n), h(f[6]))
                            && same(v340::kernels::dot_codes_x4(&a, &la, [&a, &b, &a, &b], [&la, &lb, &la, &lb], n)[3], h(f[6]))
                    };
                }
                v340::kernels::force_scalar(false);
                ok
            }
            "ldlt" => {
                let (a, moved, nan) = ldlt_line(ver, &f, false);
                let (b, _, _) = ldlt_line(ver, &f, true);
                if !moved {
                    moved_bad += 1;
                    if nan { moved_nan += 1; }
                }
                a && b
            }
            k => panic!("kind {k}"),
        };
        let c = per.entry(f[0].to_string()).or_default();
        c.0 += 1;
        if !ok {
            c.1 += 1;
            if c.1 <= 3 { eprintln!("differs: {}", &line[..line.len().min(300)]); }
        }
    }
    let bad: usize = per.values().map(|c| c.1).sum();
    for (k, (a, b)) in &per { eprintln!("{k}: {a} lines, {b} differ"); }
    assert_eq!(per["ldlt"].0, 375);
    assert_eq!(bad, 0, "{bad} lines differ from Eigen");
    // cojo_fast's Ldlt::diag_min / diag_max are 3.3.90's last step: identical to that key, and
    // to 3.4.0's except where vectorD() holds a NaN (2 lines)
    match ver {
        Version::V3390 => assert_eq!(moved_bad, 0),
        Version::V340 => { assert_eq!(moved_bad, moved_nan); assert_eq!(moved_bad, 2); }
    }
}

#[test]
fn as_eigen_340() { check(Version::V340, "v340_fixture.tsv"); }

#[test]
fn as_eigen_3390() { check(Version::V3390, "v3390_fixture.tsv"); }
