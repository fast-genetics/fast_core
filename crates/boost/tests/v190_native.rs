// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_boost::v190::native` against the keys of tests/fixtures/beta_pdf_<processor>.tsv (made
//! by validation/boost/make_key_v190.sh; <processor> is the vendor with the family and model).
//!
//! * On x86-64, on a processor that has a key: every line of that key exactly, every bit and
//!   every message, with no list of known differences.
//! * On x86-64, on a processor without a key: said on standard error, and every line of every
//!   key held within 16 units in the last place of the density of `fast_boost::v190` (and the
//!   same message where it throws), which finds a wrong wiring but not the last bit.
//! * On other targets: every line gives the bits of `fast_boost::v190`.
//!
//! `FAST_CORE_PROCESSOR=<processor>` takes that name for this processor (to run the second
//! case on a processor that has a key).
use fast_boost::v190::{self, native};
use std::path::{Path, PathBuf};

fn f(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn show(r: &Result<f64, String>) -> String { match r { Ok(v) => format!("{:016x}", v.to_bits()), Err(m) => format!("E\t{m}") } }

/// The processor as the keys name it, as Linux's /proc/cpuinfo gives its parts: the vendor
/// (`amd`, `intel`, or cpuid's vendor string in lower case) with the family and the model, as
/// `amd_f25m1`; None off x86-64.
fn processor() -> Option<String> {
    if let Ok(p) = std::env::var("FAST_CORE_PROCESSOR") { return Some(p); }
    #[cfg(target_arch = "x86_64")]
    {
        #[allow(unused_unsafe)]
        // SAFETY: cpuid leaves 0 and 1 exist on every x86-64 processor.
        let (l0, l1) = unsafe { (std::arch::x86_64::__cpuid(0), std::arch::x86_64::__cpuid(1)) };
        let mut v = Vec::with_capacity(12);
        for r in [l0.ebx, l0.edx, l0.ecx] { v.extend_from_slice(&r.to_le_bytes()); }
        let vendor = match std::str::from_utf8(&v).unwrap_or("unknown") {
            "AuthenticAMD" => "amd".to_string(),
            "GenuineIntel" => "intel".to_string(),
            other => other.to_lowercase(),
        };
        let eax = l1.eax;
        let mut family = (eax >> 8) & 0xf;
        if family == 0xf { family += (eax >> 20) & 0xff; }
        let mut model = (eax >> 4) & 0xf;
        if family >= 6 { model += ((eax >> 16) & 0xf) << 4; }
        Some(format!("{vendor}_f{family}m{model}"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    { None }
}

fn keys() -> Vec<(String, PathBuf)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("beta_pdf_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), dir.join(&name)))
    }).collect();
    files.sort();
    files
}

/// Each line of a key: its number, its fields, the density of `native` (through
/// BetaDistribution, checked against beta_pdf) and that of `v190`.
fn each(path: &Path, mut on: impl FnMut(usize, &str, &[&str], Result<f64, String>, Result<f64, String>)) -> usize {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    for (i, line) in text.lines().enumerate() {
        let v: Vec<&str> = line.splitn(5, '\t').collect();
        assert_eq!(v[0], "beta_pdf", "{line}");
        let (a, b, x) = (f(v[1]), f(v[2]), f(v[3]));
        let got = native::beta_pdf(a, b, x);
        let d = native::BetaDistribution::new(a, b).and_then(|d| d.pdf(x));
        assert_eq!(show(&d), show(&got), "{line}");
        on(i + 1, line, &v, got, v190::beta_pdf(a, b, x));
    }
    text.lines().count()
}

#[test]
fn native_beta_pdf() {
    let files = keys();
    assert!(!files.is_empty(), "no key");
    let me = processor();
    let mut bad = Vec::new();
    if let Some((cpu, path)) = me.as_ref().and_then(|p| files.iter().find(|(c, _)| c == p)) {
        let mut other = 0;
        let n = each(path, |i, line, v, got, released| {
            if show(&got) != v[4] { bad.push(format!("{i}\t{line}\tnative {}", show(&got))); }
            if show(&got) != show(&released) { other += 1; }
        });
        assert!(n > 6000, "{cpu}: the key is not whole");
        eprintln!("{cpu} (this processor): {n} lines, {} of them other than the key; {other} differ from fast_boost::v190", bad.len());
    } else if cfg!(target_arch = "x86_64") {
        eprintln!("no key for this processor ({}): native held within 16 units in the last place of fast_boost::v190", me.as_deref().unwrap_or("?"));
        for (cpu, path) in &files {
            let mut other = 0;
            let n = each(path, |i, line, _, got, released| {
                if show(&got) == show(&released) { return; }
                other += 1;
                let near = match (&got, &released) {
                    (Ok(g), Ok(r)) => g.is_finite() && r.is_finite() && *g != 0.0 && g.signum() == r.signum() && (g.to_bits() as i64 - r.to_bits() as i64).abs() <= 16,
                    _ => false,
                };
                if !near { bad.push(format!("{cpu} line {i}\t{line}\tnative {}\tv190 {}", show(&got), show(&released))); }
            });
            eprintln!("  the arguments of {cpu}: {n} lines, {other} differ from fast_boost::v190");
        }
    } else {
        for (cpu, path) in &files {
            each(path, |i, line, _, got, released| {
                if show(&got) != show(&released) { bad.push(format!("{cpu} line {i}\t{line}\tnative {}\tv190 {}", show(&got), show(&released))); }
            });
        }
    }
    assert!(bad.is_empty(), "{} lines: {:#?}", bad.len(), &bad[..bad.len().min(12)]);
}

#[test]
fn native_cauchy_is_v190() {
    for &(x, l, s) in &[(0.3, 0.0, 1.0), (-2.5, 1.0, 0.5), (1e300, 0.0, 1.0)] {
        for c in [false, true] {
            assert_eq!(show(&native::cauchy_cdf(x, l, s, c)), show(&v190::cauchy_cdf(x, l, s, c)));
        }
    }
}
