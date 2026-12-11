// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_libm::v231::x87` against glibc 2.31 on x86-64: `expl`, `expm1l`, `logl`, `log1pl`,
//! `powl` and the x87 instructions `f2xm1`, `fyl2x`, `fyl2xp1` under them, as each kind of
//! processor computes them (tests/v231_x87_<processor>.tsv, made by
//! validation/libm/gen_v231_x87.c in the image of SAIGE 1.5.3; <processor> is the vendor with
//! the cpuid family and model).
//!
//! Every line is compared exactly. The instructions are computed here correctly rounded, which
//! AMD's are not always, so a few lines of a key give another 64-bit result: those are listed,
//! with both values, in validation/libm/v231_x87_<processor>_known_differences.tsv. A line that
//! is not listed must give the key's value; a listed line must give the port's value written in
//! the list (so the test fails as well when a listed line starts to agree).
//!
//! `FAST_CORE_WRITE_KNOWN=<directory>` writes the lists for the keys instead of comparing (for
//! a new key; the list is then read and committed). `FAST_LIBM_X87_KEY=<file>` describes the
//! differences on a larger key made by the same program.
use fast_base::f80::F80;
use fast_libm::v231::x87;
use std::path::{Path, PathBuf};

fn h(m: &str, e: &str) -> F80 { F80::from_x87(u64::from_str_radix(m, 16).unwrap(), u16::from_str_radix(e, 16).unwrap()) }

/// The place of a finite value among the values of its sign: neighbours differ by one, also
/// across a power of two.
fn ord(x: F80) -> i128 { let (m, se) = x.to_x87(); ((se & 0x7fff) as i128) * (1i128 << 63) + (m & 0x7fff_ffff_ffff_ffff) as i128 }

fn finite(v: F80) -> bool { !v.is_nan() && v.to_x87().1 & 0x7fff != 0x7fff && !v.is_zero() }

/// The port on the arguments of a line of a key.
fn port(f: &[&str]) -> F80 {
    let (x, y) = (h(f[1], f[2]), h(f[3], f[4]));
    match f[0] {
        "f2xm1" => x87::f2xm1(x),
        "fyl2x" => x87::fyl2x(x, y),
        "fyl2xp1" => x87::fyl2xp1(x, y),
        "expl" => x87::expl(x),
        "expm1l" => x87::expm1l(x),
        "logl" => x87::logl(x),
        "log1pl" => x87::log1pl(x),
        "powl" => x87::powl(x, y),
        name => panic!("{name}"),
    }
}

fn hex(v: F80) -> String { let (m, se) = v.to_x87(); format!("{m:016x}\t{se:04x}") }

/// The lines of a key (1, 2, ...) on which the port gives another result, as a line of the
/// list: the line, the line of the key (function, arguments, the key's result) and the port's
/// result.
fn differences(key: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(key).unwrap_or_else(|e| panic!("{}: {e}", key.display()));
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 7, "{line}");
        let (got, want) = (port(&f), h(f[5], f[6]));
        if got.to_x87() != want.to_x87() { out.push(format!("{}\t{line}\t{}", i + 1, hex(got))); }
    }
    out
}

const HEADER: &str = "# line\tfunction\tx\tx_se\ty\ty_se\tkey\tkey_se\tport\tport_se: the lines of the key where fast_libm::v231::x87 gives another result; values as the 64-bit significand and the sign with the exponent of the x87 format, in hexadecimal";

fn keys() -> Vec<(String, PathBuf)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("v231_x87_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), dir.join(&name)))
    }).collect();
    files.sort();
    files
}

fn list_path(cpu: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../validation/libm/v231_x87_{cpu}_known_differences.tsv"))
}

#[test]
fn glibc_2_31_long_double() {
    let files = keys();
    assert!(!files.is_empty(), "no key");
    if let Ok(dir) = std::env::var("FAST_CORE_WRITE_KNOWN") {
        for (cpu, path) in &files {
            let d = differences(path);
            // only neighbours of finite values of one sign are listed; anything else is an error to fix
            for l in &d {
                let f: Vec<&str> = l.split('\t').collect();
                let (want, got) = (h(f[6], f[7]), h(f[8], f[9]));
                assert!(finite(got) && finite(want) && got.to_x87().1 >> 15 == want.to_x87().1 >> 15 && (ord(got) - ord(want)).abs() <= 4, "not a difference of rounding: {l}");
            }
            let out = Path::new(&dir).join(format!("v231_x87_{cpu}_known_differences.tsv"));
            std::fs::write(&out, format!("{HEADER}\n{}", d.iter().map(|l| format!("{l}\n")).collect::<String>())).unwrap();
            eprintln!("{cpu}: {} lines listed in {}", d.len(), out.display());
        }
        return;
    }
    let mut failed = Vec::new();
    for (cpu, path) in &files {
        let listed: Vec<String> = match std::fs::read_to_string(list_path(cpu)) {
            Ok(t) => t.lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect(),
            Err(_) => Vec::new(),
        };
        let found = differences(path);
        let n = std::fs::read_to_string(path).unwrap().lines().count();
        eprintln!("{cpu}: {n} lines, {} of them listed known differences", listed.len());
        // the same lines, with the same key and port values: a line that differs and is not
        // listed, a listed line that agrees now or gives another value, all fail
        let (a, b): (std::collections::BTreeSet<&String>, std::collections::BTreeSet<&String>) = (found.iter().collect(), listed.iter().collect());
        failed.extend(a.difference(&b).take(12).map(|l| format!("{cpu}: differs, not listed: {l}")));
        failed.extend(b.difference(&a).take(12).map(|l| format!("{cpu}: listed, not found: {l}")));
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A larger key, by hand: FAST_LIBM_X87_KEY=<file> cargo test --release --test v231_x87 -- --nocapture larger_key
#[test]
fn larger_key() {
    let Ok(path) = std::env::var("FAST_LIBM_X87_KEY") else { return };
    let text = std::fs::read_to_string(&path).unwrap();
    // per function: lines, lines that differ, the largest distance in units of the 64-bit significand, differences after rounding to double
    let mut count: std::collections::BTreeMap<String, (usize, usize, i128, usize)> = Default::default();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = (port(&f), h(f[5], f[6]));
        let c = count.entry(f[0].to_string()).or_default();
        c.0 += 1;
        if got.to_x87() == want.to_x87() { continue; }
        c.1 += 1;
        if finite(got) && finite(want) && got.to_x87().1 >> 15 == want.to_x87().1 >> 15 {
            c.2 = c.2.max((ord(got) - ord(want)).abs());
        } else {
            println!("  another kind of value: {line}: port {}", hex(got));
        }
        if got.to_f64().to_bits() != want.to_f64().to_bits() && !(got.is_nan() && want.is_nan()) { c.3 += 1; }
    }
    for (name, c) in count {
        println!("{name}: {} of {} identical, the others up to {} units of the 64-bit significand away, {} differ after rounding to double", c.0 - c.1, c.0, c.2, c.3);
    }
}
