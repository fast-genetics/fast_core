// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What the tests on the key of validation/skat/make_key.R share (crates/skat/tests/key.rs and,
//! by `#[path]`, the tests of the routines under it in fast_rstats, fast_r_openblas and
//! fast_openblas): the generator of the script's inputs, and the reading and comparing of a
//! key file. The including test sets `PREFIX`, what the names of its fixtures begin with.
#![allow(dead_code)]
use std::collections::HashMap;

fn is_na(x: f64) -> bool { x.is_nan() && (x.to_bits() & 0xFFFF_FFFF) == 1954 }

// ---- the generator of the script
pub const M: u64 = 67108859;
pub fn rnd(seed: u64, n: usize) -> Vec<f64> {
    (1..=n as u64).map(|i| {
        let v = (i * 7919 + seed * 104729) % M;
        let w = (v * v + 12345) % M;
        ((w * 48271 + i) % M) as f64
    }).collect()
}
pub fn pow2(e: i32) -> f64 { f64::from_bits(((e + 1023) as u64) << 52) }
pub fn rmod(x: f64, m: f64) -> f64 { x - (x / m).floor() * m }

pub fn unif(p: usize, seed: u64) -> Vec<f64> {
    let u: Vec<f64> = rnd(seed, p * p).iter().map(|w| w / M as f64 - 0.5).collect();
    let mut s = vec![0.0f64; p * p];
    for j in 0..p { for i in 0..p { s[i + j * p] = if i >= j { u[i + j * p] } else { u[j + i * p] }; } }
    s
}

/// The matrix of a case, by columns.
pub fn make_phi(kind: &str, p: usize, seed: u64) -> Vec<f64> {
    let mut phi = vec![0.0f64; p * p];
    match kind {
        "gram" | "lowrank" | "negdef" | "indef" => {
            let m = if kind == "lowrank" { (p / 3).max(1) } else { p + 5 };
            let a: Vec<f64> = rnd(seed, m * p).iter().map(|w| rmod(*w, 7.0) - 3.0).collect();
            for j in 0..p { for i in 0..p {
                let mut s = 0.0;
                for r in 0..m { s += a[r + i * m] * a[r + j * m]; }
                phi[i + j * p] = s / m as f64;
            } }
            if kind == "negdef" { for v in phi.iter_mut() { *v = -*v; } }
            if kind == "indef" { for i in 0..p { phi[i + i * p] -= 2.0; } }
        }
        "rare" => {
            let n = 200usize;
            let mut g = vec![0.0f64; n * p];
            let w = rnd(seed, 3 * p);
            for j in 0..p {
                let r1 = rmod(w[3 * j], 12.0) as usize;
                let r2 = rmod(w[3 * j + 1], n as f64) as usize;
                let k = rmod(w[3 * j + 2], 3.0);
                g[r1 + j * n] += 1.0;
                if k == 1.0 { g[r2 + j * n] += 1.0; }
                if k == 2.0 { g[r1 + j * n] += 1.0; }
            }
            let cs: Vec<f64> = (0..p).map(|j| g[j * n..(j + 1) * n].iter().sum()).collect();
            let wt: Vec<f64> = (0..p).map(|i| 1.0 / (1.0 + (i % 7) as f64)).collect();
            for j in 0..p { for i in 0..p {
                let mut s = 0.0;
                for r in 0..n { s += g[r + i * n] * g[r + j * n]; }
                phi[i + j * p] = (n as f64 * s - cs[i] * cs[j]) / n as f64 * (wt[i] * wt[j]);
            } }
        }
        "dup" => { let v = (rmod(rnd(seed, 1)[0], 5.0) + 1.0) / 4.0; for x in phi.iter_mut() { *x = v; } }
        "rank1" => {
            let v: Vec<f64> = rnd(seed, p).iter().map(|w| rmod(*w, 5.0) - 2.0).collect();
            for j in 0..p { for i in 0..p { phi[i + j * p] = (0.0 + v[i] * v[j]) / 8.0; /* outer() is a matrix product: no -0 */ } }
        }
        "diag" => { let d = rnd(seed, p); for i in 0..p { phi[i + i * p] = rmod(d[i], 4.0) / 2.0; } }
        "zero" => {}
        "unif" => phi = unif(p, seed),
        "graded" => {
            phi = unif(p, seed);
            for j in 0..p { for i in 0..p { phi[i + j * p] *= pow2(-(((i + j + 2) % 60) as i32)); } }
        }
        "ident1" => { for j in 0..p { for i in 0..p { phi[i + j * p] = if i == j { 2.0 } else { 1.0 }; } } }
        "cluster" => {
            phi = unif(p, seed);
            for j in 0..p { for i in 0..p { phi[i + j * p] = (if i == j { ((i + 1) % 3) as f64 } else { 0.0 }) + phi[i + j * p] * pow2(-33); } }
        }
        k => panic!("kind {k}"),
    }
    phi
}

pub fn make_score(phi: &[f64], p: usize, seed: u64, sc: f64, same: bool) -> Vec<f64> {
    rnd(seed + 17, p).iter().enumerate().map(|(i, w)| {
        let mut z = (w / M as f64 - 0.5) * 2.0 * sc;
        if same { z = z.abs(); }
        z * phi[i + i * p].abs().sqrt()
    }).collect()
}

pub fn lamgen(kind: u64, r: usize, seed: u64) -> Vec<f64> {
    let u: Vec<f64> = rnd(seed, r).iter().map(|w| w / M as f64).collect();
    (0..r).map(|k| {
        let i = k + 1;
        match kind {
            0 => u[k],
            1 => u[k] * u[k],
            2 => pow2(-((k % 900) as i32)),
            3 => u[k] - 0.3,
            4 => if k == 0 { 1000.0 } else { u[k] },
            5 => 1.0,
            6 => u[k] * pow2(-300),
            7 => u[k] * ((i % 3) as f64 - 1.0),
            8 => u[k] * u[k] / i as f64,
            9 => u[k] * pow2(300),
            _ => panic!(),
        }
    }).collect()
}

// ---- reading and comparing
/// A key file: `<FAST_SKAT_KEY>/<name>.txt`, or the one the crate under test holds.
pub fn key(name: &str) -> String {
    let path = match std::env::var("FAST_SKAT_KEY") {
        Ok(dir) => format!("{dir}/{name}.txt"),
        Err(_) => format!("{}/tests/fixtures/{}{name}.txt", env!("CARGO_MANIFEST_DIR"), super::PREFIX),
    };
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}
pub struct Case<'a> { p: HashMap<&'a str, &'a str> }
impl Case<'_> {
    pub fn s(&self, k: &str) -> &str { self.p.get(k).unwrap_or_else(|| panic!("no {k}")) }
    pub fn u(&self, k: &str) -> u64 { self.s(k).parse().unwrap() }
    pub fn i(&self, k: &str) -> i32 { self.s(k).parse().unwrap() }
    pub fn f(&self, k: &str) -> f64 { self.s(k).parse().unwrap() }
    pub fn b(&self, k: &str) -> f64 { hex(self.s(k)) }
}
pub fn hex(s: &str) -> f64 {
    match s { "NaN" => f64::NAN, "NA" => f64::from_bits(0x7FF0_0000_0000_07A2), _ => f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
}
pub fn same(tok: &str, got: f64) -> bool {
    match tok { "NaN" => got.is_nan() && !is_na(got), "NA" => is_na(got), _ => !got.is_nan() && u64::from_str_radix(tok, 16).map(|b| b == got.to_bits()).unwrap_or(false) }
}
pub fn hash(x: &[f64]) -> String {
    const M1: u64 = 2147483647;
    const M2: u64 = 2147483629;
    let (mut h1, mut h2, mut w1, mut w2) = (0u64, 0u64, 1u64, 1u64);
    for &v in x {
        let b = if is_na(v) { 1.0f64.to_bits() } else if v.is_nan() { 0 } else { v.to_bits() };
        for sh in [48, 32, 16, 0] {
            let ch = (b >> sh) & 0xffff;
            h1 += (ch * w1) % M1;
            h2 += ((ch + 1) * w2) % M2;
            w1 = (w1 * 65599) % M1;
            w2 = (w2 * 65537) % M2;
        }
    }
    format!("h:{:08x}{:08x}", h1 % M1, h2 % M2)
}
/// The words of a line after the bar, compared one result at a time.
pub struct Want<'a> { t: Vec<&'a str>, at: usize, ok: bool }
impl<'a> Want<'a> {
    pub fn new(body: &'a str) -> Self { Want { t: body.split_whitespace().collect(), at: 0, ok: true } }
    pub fn next(&mut self) -> &'a str { let s = self.t.get(self.at).copied().unwrap_or("<end>"); self.at += 1; s }
    pub fn num(&mut self, got: f64) { let t = self.next(); if !same(t, got) { self.ok = false; } }
    pub fn nums(&mut self, got: &[f64]) { for &g in got { self.num(g); } }
    pub fn tok(&mut self, got: &str) { if self.next() != got { self.ok = false; } }
    /// What the script's `words()` wrote for a vector of this length.
    pub fn vec(&mut self, got: &[f64]) {
        if got.is_empty() { return self.tok("-"); }
        if self.t.get(self.at).is_some_and(|s| s.starts_with("h:")) { let h = hash(got); self.tok(&h) } else { self.nums(got) }
    }
    /// An R error: the rest of the line is "E" and the message.
    pub fn err(&mut self, msg: &str) { let rest = self.t[self.at.min(self.t.len())..].join(" "); self.at = self.t.len(); if rest != format!("E {msg}") { self.ok = false; } }
    pub fn done(mut self) -> bool { if self.at != self.t.len() { self.ok = false; } self.ok }
}
/// Runs `f` on every line of a key file; `f` returns whether the line is reproduced.
pub fn replay(name: &str, min: usize, mut f: impl FnMut(&Case, Want) -> bool) {
    let text = key(name);
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let (head, body) = line.split_once('|').expect("a bar");
        let p: HashMap<&str, &str> = head.split_whitespace().skip(1).map(|kv| kv.split_once('=').unwrap()).collect();
        n += 1;
        if !f(&Case { p }, Want::new(body)) {
            bad += 1;
            if bad <= 8 { eprintln!("differs: {}", &line[..line.len().min(330)]); }
        }
    }
    eprintln!("{name}: {} of {n} identical", n - bad);
    assert!(n >= min, "{name}: only {n} lines");
    assert_eq!(bad, 0, "{name}: {bad} of {n} lines differ");
}

