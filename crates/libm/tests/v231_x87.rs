// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_libm::v231::x87` against glibc 2.31 on x86-64: `expl`, `expm1l`, `logl`, `log1pl`,
//! `powl` and the x87 instructions `f2xm1`, `fyl2x`, `fyl2xp1` under them, as each kind of
//! processor computes them (tests/v231_x87_<processor>.tsv, made by
//! validation/libm/gen_v231_x87.c in the image of SAIGE 1.5.3; <processor> is the vendor with
//! the cpuid family and model).
//!
//! The instructions are modelled as correctly rounded, which the processors are not always,
//! so not every line is identical. Every line where the original's result is a zero, an
//! infinity or a NaN must be identical, and every other line identical or close: one unit of
//! the 64-bit significand for an instruction, four for a function (`tolerance`); the number of
//! lines that are not identical may not exceed what was measured when the key was made
//! (`MEASURED`).
//! `FAST_LIBM_X87_KEY=<file>` compares a larger key made by the same program and prints the
//! counts, also after rounding to double.
use fast_base::f80::F80;
use fast_libm::v231::x87;

/// (processor, function, lines of the bundled key that are close but not identical), as
/// measured when the key was made. AMD processors of the families 23 (model 49) and 25 (models
/// 1 and 17) gave the same file, byte for byte.
const MEASURED: &[(&str, &str, usize)] = &[
    ("amd_f25m1", "expl", 2), ("amd_f25m1", "expm1l", 12), ("amd_f25m1", "f2xm1", 27), ("amd_f25m1", "fyl2x", 34),
    ("amd_f25m1", "fyl2xp1", 41), ("amd_f25m1", "log1pl", 34), ("amd_f25m1", "logl", 42), ("amd_f25m1", "powl", 5),
];

fn h(m: &str, e: &str) -> F80 { F80::from_x87(u64::from_str_radix(m, 16).unwrap(), u16::from_str_radix(e, 16).unwrap()) }

/// The place of a finite value among the values of its sign: neighbours differ by one, also
/// across a power of two.
fn ord(x: F80) -> i128 { let (m, se) = x.to_x87(); ((se & 0x7fff) as i128) * (1i128 << 63) + (m & 0x7fff_ffff_ffff_ffff) as i128 }

#[derive(Default, Debug)]
struct Count {
    n: usize,
    differ: usize,
    /// lines a few units of the 64-bit significand away (at most `TOLERANCE`)
    neighbour: usize,
    /// the largest such distance
    most: i128,
    double: usize,
    /// lines that differ otherwise: another class of value (zero, infinity, NaN, sign) or farther
    far: Vec<String>,
}

/// How far a result may be from the processor's, in units of the 64-bit significand: one for
/// an instruction; for a function, a unit of an instruction's result can become several of the
/// function's (expm1l scales 2^f - 1 by 2^i and adds 2^i - 1, powl multiplies by y).
fn tolerance(name: &str) -> i128 { match name { "f2xm1" | "fyl2x" | "fyl2xp1" => 1, _ => 4 } }

fn compare(path: &std::path::Path) -> std::collections::BTreeMap<String, Count> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut count: std::collections::BTreeMap<String, Count> = Default::default();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 7, "{line}");
        let (x, y, want) = (h(f[1], f[2]), h(f[3], f[4]), h(f[5], f[6]));
        let got = match f[0] {
            "f2xm1" => x87::f2xm1(x),
            "fyl2x" => x87::fyl2x(x, y),
            "fyl2xp1" => x87::fyl2xp1(x, y),
            "expl" => x87::expl(x),
            "expm1l" => x87::expm1l(x),
            "logl" => x87::logl(x),
            "log1pl" => x87::log1pl(x),
            "powl" => x87::powl(x, y),
            name => panic!("{name}"),
        };
        let c = count.entry(f[0].to_string()).or_default();
        c.n += 1;
        if got.to_x87() == want.to_x87() { continue; }
        c.differ += 1;
        let (gs, ws) = (got.to_x87().1 >> 15, want.to_x87().1 >> 15);
        let finite = |v: F80| !v.is_nan() && v.to_x87().1 & 0x7fff != 0x7fff && !v.is_zero();
        let d = (ord(got) - ord(want)).abs();
        if finite(got) && finite(want) && gs == ws && d <= tolerance(f[0]) {
            c.neighbour += 1;
            c.most = c.most.max(d);
        } else if c.far.len() < 12 {
            c.far.push(format!("{line}: port {:016x} {:04x}", got.to_x87().0, got.to_x87().1));
        }
        if got.to_f64().to_bits() != want.to_f64().to_bits() && !(got.is_nan() && want.is_nan()) { c.double += 1; }
    }
    count
}

#[test]
fn glibc_2_31_long_double() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| {
        let name = e.unwrap().file_name().into_string().unwrap();
        name.strip_prefix("v231_x87_").and_then(|r| r.strip_suffix(".tsv")).map(|cpu| (cpu.to_string(), dir.join(&name)))
    }).collect();
    files.sort();
    assert!(!files.is_empty(), "no key");
    let mut failed = Vec::new();
    for (cpu, path) in &files {
        let count = compare(path);
        assert_eq!(count.len(), 8, "{cpu}: the key is not whole");
        for (name, c) in &count {
            eprintln!("{cpu} {name}: {} of {} identical, {} up to {} units of the 64-bit significand away, {} differ after rounding to double", c.n - c.differ, c.n, c.neighbour, c.most, c.double);
            failed.extend(c.far.iter().map(|w| format!("{cpu} {name}: {w}")));
            let allowed = MEASURED.iter().find(|m| m.0 == cpu && m.1 == name).map(|m| m.2).unwrap_or(0);
            if c.neighbour > allowed { failed.push(format!("{cpu} {name}: {} neighbours, {allowed} measured", c.neighbour)); }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// A larger key, by hand: FAST_LIBM_X87_KEY=<file> cargo test --release --test v231_x87 -- --nocapture
#[test]
fn larger_key() {
    let Ok(path) = std::env::var("FAST_LIBM_X87_KEY") else { return };
    for (name, c) in compare(std::path::Path::new(&path)) {
        println!("{name}: {} of {} identical, {} up to {} units away, {} differ after rounding to double", c.n - c.differ, c.n, c.neighbour, c.most, c.double);
        for w in c.far { println!("  {name} other: {w}"); }
    }
}
