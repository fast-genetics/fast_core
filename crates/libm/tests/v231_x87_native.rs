// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_libm::v231::x87::native` against the keys of tests/v231_x87_<processor>.tsv (made by
//! validation/libm/gen_v231_x87.c with glibc 2.31; <processor> is the vendor with cpuid's family
//! and model, as `processor()` gives it).
//!
//! * On x86-64, on a processor that has a key: every line of that key exactly, with no list of
//!   known differences (the instructions are this processor's).
//! * On x86-64, on a processor without a key: said on standard error, and every line of every
//!   key held within 4 units of the 64-bit significand of the correctly rounded module (and
//!   identical where the result is not a finite non-zero value), which finds a wrong wiring of
//!   the instructions (an argument in the wrong register, 53-bit precision) but not the last bit.
//! * On other targets: every line gives the bits of the correctly rounded module.
//!
//! `FAST_CORE_PROCESSOR=<processor>` takes that name for this processor (to run the second
//! case on a processor that has a key).
use fast_base::f80::F80;
use fast_libm::v231::x87::{self, native};
use std::path::{Path, PathBuf};

fn h(m: &str, e: &str) -> F80 { F80::from_x87(u64::from_str_radix(m, 16).unwrap(), u16::from_str_radix(e, 16).unwrap()) }
fn ord(x: F80) -> i128 { let (m, se) = x.to_x87(); ((se & 0x7fff) as i128) * (1i128 << 63) + (m & 0x7fff_ffff_ffff_ffff) as i128 }
fn finite(v: F80) -> bool { !v.is_nan() && v.to_x87().1 & 0x7fff != 0x7fff && !v.is_zero() }
fn hex(v: F80) -> String { let (m, se) = v.to_x87(); format!("{m:016x}\t{se:04x}") }

/// A line of a key through the native functions (`native`) or the correctly rounded ones.
fn eval(f: &[&str], on_processor: bool) -> F80 {
    let (x, y) = (h(f[1], f[2]), h(f[3], f[4]));
    match (f[0], on_processor) {
        ("f2xm1", true) => native::f2xm1(x),
        ("fyl2x", true) => native::fyl2x(x, y),
        ("fyl2xp1", true) => native::fyl2xp1(x, y),
        ("expl", true) => native::expl(x),
        ("expm1l", true) => native::expm1l(x),
        ("logl", true) => native::logl(x),
        ("log1pl", true) => native::log1pl(x),
        ("powl", true) => native::powl(x, y),
        ("f2xm1", false) => x87::f2xm1(x),
        ("fyl2x", false) => x87::fyl2x(x, y),
        ("fyl2xp1", false) => x87::fyl2xp1(x, y),
        ("expl", false) => x87::expl(x),
        ("expm1l", false) => x87::expm1l(x),
        ("logl", false) => x87::logl(x),
        ("log1pl", false) => x87::log1pl(x),
        ("powl", false) => x87::powl(x, y),
        (name, _) => panic!("{name}"),
    }
}

fn keys() -> Vec<(String, PathBuf)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("v231_x87_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), dir.join(&name)))
    }).collect();
    files.sort();
    files
}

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

fn lines(path: &Path) -> String { std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())) }

#[test]
fn native_long_double() {
    let files = keys();
    assert!(!files.is_empty(), "no key");
    let me = processor();
    let mut bad = Vec::new();
    if let Some((cpu, path)) = me.as_ref().and_then(|p| files.iter().find(|(c, _)| c == p)) {
        let text = lines(path);
        let (mut n, mut rounded) = (0, 0);
        for (i, line) in text.lines().enumerate() {
            let f: Vec<&str> = line.split('\t').collect();
            assert_eq!(f.len(), 7, "{line}");
            n += 1;
            let got = eval(&f, true);
            if got.to_x87() != h(f[5], f[6]).to_x87() { bad.push(format!("{}\t{line}\tnative {}", i + 1, hex(got))); }
            if got.to_x87() != eval(&f, false).to_x87() { rounded += 1; }
        }
        eprintln!("{cpu} (this processor): {n} lines, {} of them other than the key; {rounded} differ from the correctly rounded module", bad.len());
    } else if cfg!(target_arch = "x86_64") {
        eprintln!("no key for this processor ({}): native held within 4 units of the 64-bit significand of the correctly rounded module", me.as_deref().unwrap_or("?"));
        for (cpu, path) in &files {
            let (mut n, mut other) = (0, 0);
            for (i, line) in lines(path).lines().enumerate() {
                let f: Vec<&str> = line.split('\t').collect();
                let (got, rounded) = (eval(&f, true), eval(&f, false));
                n += 1;
                if got.to_x87() == rounded.to_x87() { continue; }
                other += 1;
                let near = finite(got) && finite(rounded) && got.to_x87().1 >> 15 == rounded.to_x87().1 >> 15 && (ord(got) - ord(rounded)).abs() <= 4;
                if !near { bad.push(format!("{cpu} line {}\t{line}\tnative {}\tcorrectly rounded {}", i + 1, hex(got), hex(rounded))); }
            }
            eprintln!("  the arguments of {cpu}: {n} lines, {other} differ from the correctly rounded module");
        }
    } else {
        for (cpu, path) in &files {
            for (i, line) in lines(path).lines().enumerate() {
                let f: Vec<&str> = line.split('\t').collect();
                let (got, rounded) = (eval(&f, true), eval(&f, false));
                if got.to_x87() != rounded.to_x87() { bad.push(format!("{cpu} line {}\t{line}\tnative {}\tcorrectly rounded {}", i + 1, hex(got), hex(rounded))); }
            }
        }
    }
    assert!(bad.is_empty(), "{} lines: {:#?}", bad.len(), &bad[..bad.len().min(12)]);
}

#[test]
fn processor_name() {
    let p = processor();
    if cfg!(target_arch = "x86_64") {
        let p = p.expect("a name on x86-64");
        let (vendor, rest) = p.split_once("_f").expect("vendor_f<family>m<model>");
        let (family, model) = rest.split_once('m').expect("vendor_f<family>m<model>");
        assert!(!vendor.is_empty() && family.parse::<u32>().is_ok() && model.parse::<u32>().is_ok(), "{p}");
        eprintln!("this processor: {p}");
    } else {
        assert!(p.is_none());
    }
}
