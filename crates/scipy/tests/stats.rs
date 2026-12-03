// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The functions of `fast_scipy` against scipy 1.15.0, bit for bit. The fixtures
//! `fixtures/stats_<function>.tsv` are made by `fixtures/stats_gen.py`: on each line the
//! arguments and scipy's result, as C99 hexadecimal (`float.hex()`); a NaN is "nan" for the
//! bits 0x7ff8000000000000 and "nan:<64 bits in hexadecimal>" for any other NaN. Every bit is
//! compared, those of a NaN included. Set FAST_SCIPY_FIXTURES to a directory to run a larger
//! set made by the same script (`stats_gen.py <directory> <scale>`).

use fast_scipy::*;
use std::path::PathBuf;

fn dir() -> PathBuf {
    match std::env::var("FAST_SCIPY_FIXTURES") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
    }
}

/// A double written by Python's float.hex() (or "nan", "nan:<bits>").
fn parse(s: &str) -> f64 {
    if s == "nan" {
        return f64::from_bits(0x7ff8_0000_0000_0000);
    }
    if let Some(b) = s.strip_prefix("nan:") {
        return f64::from_bits(u64::from_str_radix(b, 16).expect("NaN bits"));
    }
    if s == "inf" {
        return f64::INFINITY;
    }
    if s == "-inf" {
        return f64::NEG_INFINITY;
    }
    let (neg, t) = match s.strip_prefix('-') { Some(t) => (true, t), None => (false, s) };
    let t = t.strip_prefix("0x").unwrap_or_else(|| panic!("not a hexadecimal double: {s}"));
    let (mant, exp) = t.split_once('p').unwrap_or_else(|| panic!("no exponent: {s}"));
    let exp: i32 = exp.parse().unwrap_or_else(|_| panic!("bad exponent: {s}"));
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    assert!(frac.len() <= 13, "{s}");
    let lead = u64::from_str_radix(int, 16).unwrap();
    let f = if frac.is_empty() { 0 } else { u64::from_str_radix(frac, 16).unwrap() << (4 * (13 - frac.len())) };
    let bits = match (lead, exp) {
        (0, _) if f == 0 => 0,
        (0, -1022) => f,                                   // subnormal
        (1, e) if (-1022..=1023).contains(&e) => (((e + 1023) as u64) << 52) | f,
        _ => panic!("unexpected hexadecimal double: {s}"),
    };
    f64::from_bits(bits | if neg { 1 << 63 } else { 0 })
}

#[test]
fn parser() {
    for v in [0.0, -0.0, 1.0, -2.5, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 0.1, 1e-310] {
        // Python's float.hex() of these.
        let s = hex(v);
        assert_eq!(parse(&s).to_bits(), v.to_bits(), "{s}");
    }
}

/// float.hex() as Python writes it, for the parser's own test.
fn hex(v: f64) -> String {
    let b = v.to_bits();
    let sign = if b >> 63 == 1 { "-" } else { "" };
    let e = ((b >> 52) & 0x7ff) as i32;
    let m = b & ((1 << 52) - 1);
    if e == 0 && m == 0 {
        return format!("{sign}0x0.0p+0");
    }
    let (lead, exp) = if e == 0 { (0, -1022) } else { (1, e - 1023) };
    format!("{sign}0x{lead}.{m:013x}p{}{}", if exp >= 0 { "+" } else { "-" }, exp.abs())
}

/// Runs `f` on the arguments of every line of the fixture and compares every bit of the result.
fn check(name: &str, f: impl Fn(&[f64]) -> f64) {
    let path = dir().join(format!("stats_{name}.tsv"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let v: Vec<f64> = line.split('\t').map(parse).collect();
        let (args, exp) = v.split_at(v.len() - 1);
        let exp = exp[0];
        let got = f(args);
        n += 1;
        if exp.to_bits() != got.to_bits() {
            bad += 1;
            if bad <= 10 {
                eprintln!("{name}({}): scipy {:e} [{:016x}], port {:e} [{:016x}]",
                    args.iter().map(|a| format!("{a:e}")).collect::<Vec<_>>().join(", "),
                    exp, exp.to_bits(), got, got.to_bits());
            }
        }
    }
    eprintln!("{name}: {} identical, {bad} different", n - bad);
    assert!(n > 0, "{name}: empty fixture");
    assert_eq!(bad, 0, "{name}: {bad} of {n} values differ from scipy");
}

#[test] fn chi2_sf_df1() { check("chi2_sf_df1", |a| chi2_sf(a[0], 1.0)); }
#[test] fn chi2_sf_() { check("chi2_sf", |a| chi2_sf(a[0], a[1])); }
#[test] fn chi2_isf_df1() { check("chi2_isf_df1", |a| chi2_isf(a[0], 1.0)); }
#[test] fn chi2_isf_() { check("chi2_isf", |a| chi2_isf(a[0], a[1])); }
#[test] fn norm_sf_() { check("norm_sf", |a| norm_sf(a[0])); }
#[test] fn norm_isf_() { check("norm_isf", |a| norm_isf(a[0])); }
#[test] fn norm_pdf_() { check("norm_pdf", |a| norm_pdf(a[0])); }
#[test] fn t_sf_() { check("t_sf", |a| t_sf(a[0], a[1])); }
