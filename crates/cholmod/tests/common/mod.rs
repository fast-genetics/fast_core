// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What the test on the key of validation/cholmod/make_key.R and the example that measures
//! share: the generator of the script's inputs and its matrices, and the reading and
//! comparing of a key file.
#![allow(dead_code)]
use fast_cholmod::matrix176::parse_real;
use std::collections::HashMap;

// ---- the generator of the script
pub const M: u64 = 67108859;
pub fn rnd(seed: u64, n: usize) -> Vec<u64> {
    (1..=n as u64).map(|i| {
        let v = (i * 7919 + seed * 104729) % M;
        let w = (v * v + 12345) % M;
        (w * 48271 + i) % M
    }).collect()
}
pub fn pow2(e: i32) -> f64 { f64::from_bits(((e + 1023) as u64) << 52) }

/// The triplets of the lower triangle of a case (`gen` of the script), rows >= columns.
pub fn gen(kind: &str, n: usize, seed: u64, dens: u64, bmax: u64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (mut i, mut j, mut x) = (Vec::new(), Vec::new(), Vec::new());
    let d = rnd(seed + 2, n);
    let mut dx: Vec<f64> = d.iter().map(|&d| 1.0 + ((d % 2001) as f64 - 1000.0) * pow2(-16)).collect();
    match kind {
        "fam" | "hub" | "dense" | "negd" => {
            let sizes: Vec<usize> = if kind == "dense" { vec![n] } else {
                let w = rnd(seed, n);
                let (mut out, mut tot) = (Vec::new(), 0usize);
                for &v in &w {
                    let s = (v % bmax + 1) as usize;
                    if tot + s >= n { out.push(n - tot); break; }
                    out.push(s);
                    tot += s;
                }
                out
            };
            let np: usize = sizes.iter().map(|&s| s * (s - 1) / 2).sum();
            let u = rnd(seed + 1, np);
            let (mut start, mut k) = (0usize, 0usize);
            for &s in &sizes {
                for b in 1..s { for a in 0..b {
                    let v = u[k];
                    k += 1;
                    if v % 1000 < dens {
                        let kin = [0.5, 0.25, 0.125][((v / 1000) % 3) as usize];
                        i.push(start + b);
                        j.push(start + a);
                        x.push(kin + (((v / 3000) % 2001) as f64 - 1000.0) * pow2(-17));
                    }
                } }
                start += s;
            }
            if kind == "hub" && n > 1 { for k in 1..n { i.push(k); j.push(0); x.push(0.0625); } }
            if kind == "negd" { for k in (0..n).step_by(3) { dx[k] = -dx[k]; } }
        }
        "rand" => {
            let m = n * dens as usize / 1000;
            let (a, b) = (rnd(seed + 1, m), rnd(seed + 5, m));
            for k in 0..m {
                let (a, b) = ((a[k] % n as u64) as usize, (b[k] % n as u64) as usize);
                if a != b { i.push(a.max(b)); j.push(a.min(b)); x.push(0.125); }
            }
        }
        "grid" => {
            let k = (n as f64).sqrt().floor() as usize;
            let v02 = -parse_real(b"0.2").unwrap();
            for v in 0..n { if (v + 1) % k != 0 && v + 1 < n { i.push(v + 1); j.push(v); x.push(v02); } }
            for v in 0..n { if v + k < n { i.push(v + k); j.push(v); x.push(v02); } }
            dx = vec![1.0; n];
        }
        "twin" => {
            if n >= 2 { for v in (0..=n - 2).step_by(2) { i.push(v + 1); j.push(v); x.push(1.0); } }
            dx = vec![1.0; n];
        }
        "zerod" => { for k in 0..n { if (d[k] / 2001) % 4 == 0 { dx[k] = 0.0; } } }
        k => panic!("kind {k}"),
    }
    for k in 0..n { i.push(k); j.push(k); x.push(dx[k]); }
    (i, j, x)
}

/// A stable order of the keys.
pub fn order(key: &[u64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..key.len()).collect();
    o.sort_by_key(|&k| key[k]);
    o
}
/// The order of the samples (`index` of the script), counted from 0.
pub fn index(ord: u64, n: usize, seed: u64) -> Vec<usize> {
    let p = order(&rnd(seed + 3, n));
    let m = n - n / 5;
    match ord {
        0 => (0..n).collect(),
        1 => p,
        2 => { let mut q = p[..m].to_vec(); q.sort(); q }
        3 => p[..m].to_vec(),
        4 => (0..n).rev().collect(),
        _ => panic!(),
    }
}
pub fn weights(seed: u64, m: usize) -> Vec<f64> { rnd(seed + 4, m).iter().map(|&r| ((r % 1000) as f64 + 1.0) / 4000.0).collect() }
/// Column `c` (from 1) of the right-hand side.
pub fn rhs(kind: u64, n: usize, seed: u64, c: u64) -> Vec<f64> {
    let r = rnd(seed + 6 + c, n);
    let mut g = vec![0.0f64; n];
    if kind >= 1000 {
        for k in 0..n { g[k] = r[k] as f64 / M as f64 - 0.5; }
    } else if kind == 0 {
        g[(r[0] % n as u64) as usize] = 1.0;
    } else {
        let mut cnt: Vec<f64> = r.iter().map(|&r| ((r % 1000 < kind) as u64 + ((r / 1000) % 1000 < kind) as u64) as f64).collect();
        let mut s: f64 = cnt.iter().sum();
        if s == 0.0 { cnt[0] = 1.0; s = 1.0; }
        let q = s.sqrt();
        for k in 0..n { g[k] = cnt[k] / q; }
    }
    g
}

// ---- reading and comparing
/// A key file: `<FAST_CHOLMOD_KEY>/<name>.txt`, or the one the crate holds.
pub fn key(name: &str) -> String {
    let path = match std::env::var("FAST_CHOLMOD_KEY") {
        Ok(dir) => format!("{dir}/{name}.txt"),
        Err(_) => format!("{}/tests/fixtures/{name}.txt", env!("CARGO_MANIFEST_DIR")),
    };
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
}
pub struct Case<'a> { p: HashMap<&'a str, &'a str> }
impl Case<'_> {
    pub fn s(&self, k: &str) -> &str { self.p.get(k).unwrap_or_else(|| panic!("no {k}")) }
    pub fn has(&self, k: &str) -> bool { self.p.contains_key(k) }
    pub fn u(&self, k: &str) -> u64 { self.s(k).parse().unwrap() }
    pub fn n(&self, k: &str) -> usize { self.s(k).parse().unwrap() }
    pub fn b(&self, k: &str) -> f64 { f64::from_bits(u64::from_str_radix(self.s(k), 16).unwrap()) }
}
pub fn hash(x: &[f64]) -> String {
    const M1: u64 = 2147483647;
    const M2: u64 = 2147483629;
    let (mut h1, mut h2, mut w1, mut w2) = (0u64, 0u64, 1u64, 1u64);
    for &v in x {
        let b = if v.is_nan() { 0 } else { v.to_bits() };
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
/// Where the last line that differed did so.
static WHERE: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());
pub struct Want<'a> { t: Vec<&'a str>, at: usize, pub ok: bool, pub stage: &'static str }
impl<'a> Want<'a> {
    pub fn new(body: &'a str) -> Self { Want { t: body.split_whitespace().collect(), at: 0, ok: true, stage: "" } }
    pub fn peek(&self) -> &'a str { self.t.get(self.at).copied().unwrap_or("<end>") }
    pub fn next(&mut self) -> &'a str { let s = self.peek(); self.at += 1; s }
    fn bad(&mut self, key: &str, got: &str) {
        if self.ok { *WHERE.lock().unwrap() = format!("{} (word {}): the key has {key}, got {got}", self.stage, self.at); }
        self.ok = false;
    }
    pub fn tok(&mut self, got: &str) { let t = self.next(); if t != got { self.bad(t, got); } }
    /// What the script's `words()` wrote for a vector of this length.
    pub fn vec(&mut self, got: &[f64]) {
        if got.is_empty() { return self.tok("-"); }
        if self.peek().starts_with("h:") { let h = hash(got); self.tok(&h) } else {
            for &g in got {
                let t = self.next();
                let same = match t { "NaN" => g.is_nan(), _ => !g.is_nan() && u64::from_str_radix(t, 16).map(|b| b == g.to_bits()).unwrap_or(false) };
                if !same { self.bad(t, &format!("{:016x}", g.to_bits())); }
            }
        }
    }
    pub fn ints(&mut self, got: &[usize]) { let v: Vec<f64> = got.iter().map(|&k| k as f64).collect(); self.vec(&v) }
    /// An R error: the rest of the line is "E" and the message.
    pub fn err(&mut self, msg: &str) { let rest = self.t[self.at.min(self.t.len())..].join(" "); self.at = self.t.len(); if rest != format!("E {msg}") { self.bad(&rest, msg); } }
    pub fn rest(&self) -> String { self.t[self.at.min(self.t.len())..].join(" ") }
    pub fn done(mut self) -> bool { if self.at != self.t.len() { self.ok = false; } self.ok }
}
/// Runs `f` on every line of a key file; `f` returns whether the line is reproduced, or
/// `None` where the crate refuses the case. Returns (identical, refused, lines).
pub fn replay(name: &str, min: usize, mut f: impl FnMut(&Case, Want) -> Option<bool>) -> (usize, usize, usize) {
    let text = key(name);
    let (mut n, mut bad, mut refused) = (0usize, 0usize, 0usize);
    for line in text.lines() {
        let (head, body) = line.split_once('|').expect("a bar");
        let p: HashMap<&str, &str> = head.split_whitespace().skip(1).map(|kv| kv.split_once('=').unwrap()).collect();
        n += 1;
        match f(&Case { p }, Want::new(body)) {
            Some(true) => {}
            Some(false) => {
                bad += 1;
                if bad <= 400 { eprintln!("differs: {}\n    in {}", &line[..line.len().min(150)], WHERE.lock().unwrap()); }
            }
            None => { refused += 1; eprintln!("refused: {}", head.trim()); }
        }
    }
    eprintln!("{name}: {} of {n} identical, {refused} refused", n - bad - refused);
    assert!(n >= min, "{name}: only {n} lines");
    assert_eq!(bad, 0, "{name}: {bad} of {n} lines differ");
    (n - bad - refused, refused, n)
}
