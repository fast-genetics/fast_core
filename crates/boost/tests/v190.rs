// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_boost::v190` against Boost 1.90 (BH 1.90.0-1) compiled by R 4.5.2 in the image of
//! SAIGE 1.5.3 (fixtures made by validation/boost/make_key_v190.sh). A line is the function,
//! its arguments as the 64 bits of doubles in hexadecimal, and the result, or E and the
//! message of the exception. Every line is compared exactly, every bit and every message.
//!
//! * `cauchy_cdf.tsv`: every line identical.
//! * `beta_pdf_<processor>.tsv` (the vendor with the cpuid family and model of the processor
//!   that made it): the density rests on the processor's x87 instructions, which this port
//!   computes correctly rounded (see `fast_libm::v231::x87`). The lines where the key's density
//!   is therefore another one are listed, with both values, in
//!   validation/boost/beta_pdf_<processor>_known_differences.tsv. A line that is not listed
//!   must give the key's value, a listed one the port's value of the list (so the test fails as
//!   well when a listed line starts to agree).
//!
//! `FAST_CORE_WRITE_KNOWN=<directory>` writes the lists instead of comparing;
//! `FAST_BOOST_KEY=<file>` lists the differences on a larger key made by the same program.
use fast_boost::v190::{beta_pdf, cauchy_cdf, BetaDistribution};
use std::path::{Path, PathBuf};

fn f(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

fn show(r: &Result<f64, String>) -> String { match r { Ok(v) => format!("{:016x}", v.to_bits()), Err(m) => format!("E\t{m}") } }

/// The lines (1, 2, ...) of a key where the port gives another result: the line, the line of
/// the key and the port's result.
fn differences(path: &Path) -> (usize, Vec<String>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let v: Vec<&str> = line.splitn(5, '\t').collect();
        let (a, b, x) = (f(v[1]), f(v[2]), f(v[3]));
        let got = match v[0] {
            "beta_pdf" => {
                let d = BetaDistribution::new(a, b).and_then(|d| d.pdf(x));
                let v = beta_pdf(a, b, x);
                assert_eq!(show(&d), show(&v), "{line}");
                v
            }
            "cauchy_cdf" => cauchy_cdf(x, a, b, false),
            "cauchy_ccdf" => cauchy_cdf(x, a, b, true),
            name => panic!("{name}"),
        };
        if show(&got) != v[4] { out.push(format!("{}\t{line}\t{}", i + 1, show(&got))); }
    }
    (text.lines().count(), out)
}

fn fixtures() -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures") }

#[test]
fn cauchy() {
    let (n, d) = differences(&fixtures().join("cauchy_cdf.tsv"));
    eprintln!("cauchy_cdf: {} of {n} identical", n - d.len());
    assert!(n > 4000);
    assert!(d.is_empty(), "{:#?}", &d[..d.len().min(8)]);
}

const HEADER: &str = "# line\tfunction\ta\tb\tx\tkey\tport: the lines of the key where fast_boost::v190::beta_pdf gives another density; doubles as their 64 bits in hexadecimal\n";

#[test]
fn beta() {
    let mut files: Vec<_> = std::fs::read_dir(fixtures()).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("beta_pdf_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), fixtures().join(&name)))
    }).collect();
    files.sort();
    assert!(!files.is_empty(), "no key");
    let write = std::env::var("FAST_CORE_WRITE_KNOWN").ok();
    let mut failed = Vec::new();
    for (cpu, path) in &files {
        let (n, found) = differences(path);
        assert!(n > 6000, "{cpu}: the key is not whole");
        let list = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../validation/boost/beta_pdf_{cpu}_known_differences.tsv"));
        if let Some(dir) = &write {
            std::fs::write(Path::new(dir).join(format!("beta_pdf_{cpu}_known_differences.tsv")), format!("{HEADER}{}", found.iter().map(|l| format!("{l}\n")).collect::<String>())).unwrap();
            continue;
        }
        let text = std::fs::read_to_string(&list).unwrap_or_default();
        let listed: std::collections::BTreeSet<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        let found: std::collections::BTreeSet<&str> = found.iter().map(String::as_str).collect();
        eprintln!("{cpu} beta_pdf: {n} lines, {} of them listed known differences", listed.len());
        failed.extend(found.difference(&listed).take(8).map(|l| format!("{cpu}: differs, not listed: {l}")));
        failed.extend(listed.difference(&found).take(8).map(|l| format!("{cpu}: listed, not found: {l}")));
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A larger key, by hand: FAST_BOOST_KEY=<file> cargo test --release -p fast_boost -- --nocapture larger_key
#[test]
fn larger_key() {
    let Ok(path) = std::env::var("FAST_BOOST_KEY") else { return };
    let (n, d) = differences(Path::new(&path));
    println!("{path}: {} of {n} identical", n - d.len());
    for l in d.iter().take(40) { println!("  {l}"); }
}
