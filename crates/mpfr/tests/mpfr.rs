// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The crate against Rmpfr 0.9-5 on MPFR 4.2.1 (`tests/mpfr_fixture.tsv`, made by
//! validation/mpfr/make_key.R): every bit of every result.
use fast_mpfr::{Kind, Mpfr};
use std::cmp::Ordering;

fn dbl(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn mp(s: &str, prec: u32) -> Mpfr {
    let f: Vec<&str> = s.split(':').collect();
    let neg = f[1] == "-";
    match f[0] {
        "N" => Mpfr::nan(prec), "I" => Mpfr::inf(neg, prec), "Z" => Mpfr::zero(neg, prec),
        _ => {
            let bits = f[3].len() as u32 * 4;
            let v = u128::from_str_radix(f[3], 16).unwrap();
            assert!(bits <= 128 && v & ((1u128 << (bits - prec)) - 1) == 0, "bits below the precision in {s}");
            Mpfr { kind: Kind::Finite, neg, mant: v >> (bits - prec), exp: f[2].parse().unwrap(), prec }
        }
    }
}
fn same(a: &Mpfr, b: &Mpfr) -> bool { if a.is_nan() || b.is_nan() { a.is_nan() && b.is_nan() } else { a == b } }
fn same_f64(a: f64, b: f64) -> bool { if a.is_nan() || b.is_nan() { a.is_nan() && b.is_nan() } else { a.to_bits() == b.to_bits() } }
fn word(c: Option<Ordering>) -> &'static str { match c { None => "NA", Some(Ordering::Less) => "lt", Some(Ordering::Equal) => "eq", Some(Ordering::Greater) => "gt" } }

#[test]
fn as_rmpfr() {
    let path = std::env::var("MPFR_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/mpfr_fixture.tsv").to_string());
    let text = std::fs::read_to_string(path).unwrap();
    let (mut n, mut bad) = (0usize, 0usize);
    let mut per: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let prec: u32 = f[1].parse().unwrap();
        let m = |k: usize| mp(f[k], prec);
        let ok = match f[0] {
            "from_f64" => same(&Mpfr::from_f64(dbl(f[2]), prec), &m(3)),
            // also from a working precision too small to decide, so that the widening loop runs
            "exp" => same(&Mpfr::from_f64(dbl(f[2]), prec).exp(), &m(3)) && same(&Mpfr::from_f64(dbl(f[2]), prec).exp_from(1), &m(3)),
            "log" => same(&m(2).log(), &m(3)) && same(&m(2).log_from(1), &m(3)),
            "to_f64" => same_f64(m(2).to_f64(), dbl(f[3])),
            "add" => same(&m(2).add(&m(3)), &m(4)),
            "sub" => same(&m(2).sub(&m(3)), &m(4)),
            "mul" => same(&m(2).mul(&m(3)), &m(4)),
            "div" => same(&m(2).div(&m(3)), &m(4)),
            "add_f64" => same(&m(2).add_f64(dbl(f[3])), &m(4)),
            "sub_f64" => same(&m(2).sub_f64(dbl(f[3])), &m(4)),
            "mul_f64" | "f64_mul" => same(&m(2).mul_f64(dbl(f[3])), &m(4)),
            "div_f64" => same(&m(2).div_f64(dbl(f[3])), &m(4)),
            "f64_div" => same(&Mpfr::f64_div(dbl(f[3]), &m(2)), &m(4)),
            "cmp" => word(m(2).partial_cmp(&m(3))) == f[4],
            "cmp_f64" => word(m(2).cmp_f64(dbl(f[3]))) == f[4],
            "sum" => { let mut acc = Mpfr::zero(false, prec); for t in f[2].split(' ') { acc = acc.add(&mp(t, prec)); } same(&acc, &m(3)) }
            other => panic!("operation {other}"),
        };
        n += 1;
        let e = per.entry(f[0].to_string()).or_default(); e.0 += 1;
        if !ok { bad += 1; e.1 += 1; if bad <= 12 { eprintln!("differs: {line}"); } }
    }
    for (k, (a, b)) in &per { if *b > 0 { eprintln!("{k}: {b} of {a} differ"); } }
    assert!(n > 10_000 && bad == 0, "{bad} of {n} results differ from Rmpfr");
}
