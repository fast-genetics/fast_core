// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What the tests of fast_gsl share: the keys (tests/fixtures/v26_*.txt, made by
//! validation/gsl/make_key.sh inside the pinned GEMMA binary) and the seeded input generator
//! of validation/gsl/key.h, repeated here.
//!
//! A line of a key names the routine and its arguments, gives the seed its inputs are made
//! from and then either every word of the output or, after `h:`, a 64-bit hash of them.
//! With `FAST_GSL_KEY=<directory>` the full keys of that directory are read instead, which
//! names the first word that differs.
#![allow(dead_code)]
use std::collections::HashMap;

pub struct Gen(pub u64);
impl Gen {
    pub fn seeded(no: u64) -> Gen { Gen(0x1234567u64.wrapping_add(7919u64.wrapping_mul(no))) }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// A random sign, 52 random bits and a binary exponent from -8 to 8.
    pub fn rd(&mut self) -> f64 {
        let u = self.next();
        let e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
        f64::from_bits((u & 0x800F_FFFF_FFFF_FFFF) | (e << 52))
    }
    /// Uniform in [0, 1) with 53 bits.
    pub fn ru(&mut self) -> f64 { (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0) }
    /// A random mantissa, a binary exponent drawn from lo..=hi and, with `sign`, a random sign.
    pub fn rde(&mut self, lo: i32, hi: i32, sign: bool) -> f64 {
        let (u, v) = (self.next(), self.next());
        let e = lo + (v % (hi - lo + 1) as u64) as i32;
        let m = u & 0x000F_FFFF_FFFF_FFFF;
        let s = if sign { u & 0x8000_0000_0000_0000 } else { 0 };
        if e < -1022 { return f64::from_bits(s | ((m | 0x0010_0000_0000_0000) >> (-1022 - e))); }
        f64::from_bits(s | m | (((e + 1023) as u64) << 52))
    }
    /// `rd()` times 2^-(base + k), k drawn from 0..span after the value.
    pub fn scaled(&mut self, base: i32, span: u64) -> f64 { let a = self.rd(); let k = (self.next() % span) as i32; a * p2(-k - base) }
    /// v or -v.
    pub fn pm(&mut self, v: f64) -> f64 { if self.next() & 1 != 0 { v } else { -v } }
    /// An integer from lo to hi.
    pub fn ri(&mut self, lo: i64, hi: i64) -> f64 { (lo + (self.next() % (hi - lo + 1) as u64) as i64) as f64 }
    /// c with its bits moved by -8..8.
    pub fn near(&mut self, c: f64) -> f64 { f64::from_bits(c.to_bits().wrapping_add(self.next() % 17).wrapping_sub(8)) }
    pub fn rany(&mut self) -> f64 { f64::from_bits(self.next()) }
    pub fn dv(&mut self, n: usize) -> Vec<f64> { (0..n).map(|_| self.rd()).collect() }
}

/// 2^k.
pub fn p2(k: i32) -> f64 { f64::from_bits(((k + 1023) as u64) << 52) }

pub fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

fn key(part: &str) -> String {
    if let Ok(dir) = std::env::var("FAST_GSL_KEY") {
        let p = std::path::Path::new(&dir).join(format!("v26_{part}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v26_{part}.txt"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

thread_local! {
    /// What a test says about each of its inputs (see `note`), for the message of a case that differs.
    static NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}
/// Describe the next input of the running case: when a full key is compared, the message
/// about a word that differs names the input it belongs to.
pub fn note(f: impl FnOnce() -> String) {
    if std::env::var_os("FAST_GSL_KEY").is_some() { NOTES.with(|n| n.borrow_mut().push(f())); }
}
/// The bits of doubles, for `note`.
pub fn hx(x: &[f64]) -> String { x.iter().map(|v| format!("{:016x} ({v:e})", v.to_bits())).collect::<Vec<_>>().join(", ") }

pub struct Case<'a> { pub p: HashMap<&'a str, &'a str>, pub line: &'a str }
impl Case<'_> {
    pub fn u(&self, k: &str) -> usize { self.p.get(k).unwrap_or_else(|| panic!("no {k} in: {}", &self.line[..self.line.len().min(120)])).parse().unwrap() }
    pub fn s(&self, k: &str) -> &str { self.p[k] }
    pub fn gen(&self) -> Gen { Gen::seeded(self.p["seed"].parse().unwrap()) }
}

/// Run every case of the key of `part` through `f`, which returns the output words; at least
/// `min` cases. Returns the number of output words that were compared one by one or hashed.
pub fn replay(part: &str, min: usize, mut f: impl FnMut(&Case) -> Vec<u64>) -> usize {
    let text = key(part);
    let (mut n, mut bad, mut words) = (0usize, 0usize, 0usize);
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (head, out) = line.split_once('|').expect("a key line has a bar");
        let mut it = head.split_whitespace();
        let routine = it.next().unwrap();
        let mut p: HashMap<&str, &str> = it.map(|kv| kv.split_once('=').unwrap()).collect();
        p.insert("routine", routine);
        let case = Case { p, line };
        NOTES.with(|n| n.borrow_mut().clear());
        let got = f(&case);
        let notes = NOTES.with(|n| n.borrow().clone());
        n += 1;
        words += got.len();
        let out = out.trim();
        let ok = if let Some(h) = out.strip_prefix("h:") {
            let same = hash_ok(h, &got);
            if !same && bad < 6 { eprintln!("{}: the hash of {} words differs", head.trim(), got.len()); }
            same
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            if want.len() != got.len() { if bad < 6 { eprintln!("{}: {} words, the key has {}", head.trim(), got.len(), want.len()); } false }
            else if let Some(i) = (0..want.len()).find(|&i| differ(want[i], got[i])) {
                if bad < 6 {
                    eprintln!("{}: word {i} of {} is {:016x}, the library gives {:016x} ({} words differ)", head.trim(), want.len(), got[i], want[i], (0..want.len()).filter(|&i| differ(want[i], got[i])).count());
                    if !notes.is_empty() && want.len() % notes.len() == 0 {
                        let per = want.len() / notes.len();
                        let mut shown = 0;
                        for j in 0..notes.len() {
                            if (0..per).any(|w| differ(want[j * per + w], got[j * per + w])) && shown < 8 {
                                shown += 1;
                                eprintln!("    input {j}: {}\n      got  {}\n      want {}", notes[j], (0..per).map(|w| format!("{:016x}", got[j * per + w])).collect::<Vec<_>>().join(" "), (0..per).map(|w| format!("{:016x}", want[j * per + w])).collect::<Vec<_>>().join(" "));
                            }
                        }
                    }
                }
                false
            } else { true }
        };
        if !ok { bad += 1; }
    }
    assert!(n >= min, "{part}: only {n} cases in the key");
    assert!(bad == 0, "{part}: {bad} of {n} cases differ");
    words
}

/// Whether two words of a case that the key holds whole differ. On x86-64: any bit. Elsewhere
/// two NaNs that differ in their sign only are taken as the same (see [`fnv_nan`]).
fn differ(want: u64, got: u64) -> bool {
    if cfg!(target_arch = "x86_64") { return want != got; }
    let nan = |w: u64| f64::from_bits(w).is_nan();
    want != got && !(nan(want) && nan(got) && (want ^ got) == 1 << 63)
}

/// The hash of the words with the sign of every NaN cleared: what a key line holds after `n:`
/// when its output has a NaN. The sign of a NaN that an invalid operation makes (0 / 0,
/// Inf - Inf) is the processor's, negative on x86-64 and positive on arm64; the original ran on
/// x86-64, where every bit is compared.
fn fnv_nan(words: &[u64]) -> u64 {
    let c: Vec<u64> = words.iter().map(|&w| if f64::from_bits(w).is_nan() { w & !(1 << 63) } else { w }).collect();
    fnv(&c)
}
/// Whether the hashes of a key line (`h:<every bit>` and, with a NaN, ` n:<NaNs without their sign>`) are
/// those of the words.
fn hash_ok(h: &str, got: &[u64]) -> bool {
    let (raw, canon) = match h.split_once(" n:") { Some((r, c)) => (r, Some(c)), None => (h, None) };
    let hex = |t: &str| u64::from_str_radix(t.trim(), 16).unwrap();
    if cfg!(target_arch = "x86_64") { return hex(raw) == fnv(got); }
    match canon { Some(c) => hex(c) == fnv_nan(got), None => hex(raw) == fnv(got) }
}

pub fn dw(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }
