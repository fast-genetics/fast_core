// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_boost::v190` against Boost 1.90 (BH 1.90.0-1) compiled by R 4.5.2 in the image of
//! SAIGE 1.5.3 (fixtures made by validation/boost/make_key_v190.sh). A line is the function,
//! its arguments as the 64 bits of doubles in hexadecimal, and the result, or E and the
//! message of the exception.
//!
//! * `cauchy_cdf.tsv`: every bit and every message.
//! * `beta_pdf_<processor>.tsv` (the vendor with the cpuid family and model of the processor
//!   that made it): every message, and every bit except on at most `MEASURED` lines, where the
//!   processor's x87 instructions round otherwise than this port's (see
//!   `fast_libm::v231::x87`); such a line must be one unit in the last place away.
//!
//! `FAST_BOOST_KEY=<file>` compares a larger key made by the same program and prints the counts.
use fast_boost::v190::{beta_pdf, cauchy_cdf, BetaDistribution};

/// (processor, lines of the bundled key of `beta_pdf` that differ by one unit in the last place)
const MEASURED: &[(&str, usize)] = &[];

fn f(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[derive(Default)]
struct Count { n: usize, differ: usize, neighbour: usize, worst: Vec<String> }

fn compare(path: &std::path::Path) -> Count {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut c = Count::default();
    for line in text.lines() {
        let v: Vec<&str> = line.splitn(5, '\t').collect();
        let (a, b, x) = (f(v[1]), f(v[2]), f(v[3]));
        let got = match v[0] {
            "beta_pdf" => {
                let d = BetaDistribution::new(a, b).and_then(|d| d.pdf(x));
                let v = beta_pdf(a, b, x);
                assert_eq!(d.as_ref().map(|v| v.to_bits()), v.as_ref().map(|v| v.to_bits()), "{line}");
                v
            }
            "cauchy_cdf" => cauchy_cdf(x, a, b, false),
            "cauchy_ccdf" => cauchy_cdf(x, a, b, true),
            name => panic!("{name}"),
        };
        c.n += 1;
        let want: Result<f64, String> = match v[4].strip_prefix("E\t") { Some(m) => Err(m.to_string()), None => Ok(f(v[4])) };
        let same = match (&got, &want) {
            (Ok(g), Ok(w)) => g.to_bits() == w.to_bits(),
            (Err(g), Err(w)) => g == w,
            _ => false,
        };
        if same { continue; }
        c.differ += 1;
        match (&got, &want) {
            (Ok(g), Ok(w)) if g.is_finite() && w.is_finite() && g.signum() == w.signum() && g.to_bits().abs_diff(w.to_bits()) == 1 => c.neighbour += 1,
            _ => if c.worst.len() < 5 { c.worst.push(format!("{line}: port {got:?}")) },
        }
    }
    c
}

#[test]
fn cauchy() {
    let c = compare(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cauchy_cdf.tsv"));
    eprintln!("cauchy_cdf: {} of {} identical", c.n - c.differ, c.n);
    assert!(c.n > 4000);
    assert!(c.differ == 0, "{:#?}", c.worst);
}

#[test]
fn beta() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("beta_pdf_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), dir.join(&name)))
    }).collect();
    files.sort();
    assert!(!files.is_empty(), "no key");
    let mut failed = Vec::new();
    for (cpu, path) in &files {
        let c = compare(path);
        eprintln!("{cpu} beta_pdf: {} of {} identical, {} one unit in the last place away", c.n - c.differ, c.n, c.neighbour);
        assert!(c.n > 6000, "{cpu}: the key is not whole");
        failed.extend(c.worst.iter().map(|w| format!("{cpu}: {w}")));
        let allowed = MEASURED.iter().find(|m| m.0 == cpu).map(|m| m.1).unwrap_or(0);
        if c.neighbour > allowed { failed.push(format!("{cpu}: {} neighbours, {allowed} measured", c.neighbour)); }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A larger key, by hand: FAST_BOOST_KEY=<file> cargo test --release -p fast_boost -- --nocapture larger_key
#[test]
fn larger_key() {
    let Ok(path) = std::env::var("FAST_BOOST_KEY") else { return };
    let c = compare(std::path::Path::new(&path));
    println!("{path}: {} of {} identical, {} one unit in the last place away; other differences: {:#?}", c.n - c.differ, c.n, c.neighbour, c.worst);
}
