// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v0334::lapack against OpenBLAS 0.3.34 itself, every bit
//! (tests/fixtures/v0334_sym_*.txt, made by validation/openblas/make_key_v0334_lapack.sh with
//! the generators of the key of v039; the lines of `dgemvx` are every third one of that key).
//! The keys of `dsymv`, `dsyr2`, `dsyr`, `dger`, `dsyrk`, `dswap`, `dlarfg` and `dsterf` made
//! the same way are, line for line, the keys of v039 that tests/v039*.rs replay.
//! `FAST_OPENBLAS_KEY=<directory>` reads full keys.
use fast_openblas::v0334::lapack as ob;
use std::collections::HashMap;

struct Gen(u64);
impl Gen {
    fn seeded(no: u64) -> Gen { Gen(0x1234567u64.wrapping_add(7919u64.wrapping_mul(no))) }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn rd(&mut self) -> f64 {
        let u = self.next();
        let e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
        f64::from_bits((u & 0x800F_FFFF_FFFF_FFFF) | (e << 52))
    }
    fn rf(&mut self) -> f32 {
        let u = self.next();
        let e = 127 + ((u >> 40) & 0xff) as u32 % 13 - 6;
        f32::from_bits((((u >> 63) as u32) << 31) | (e << 23) | (u & 0x7F_FFFF) as u32)
    }
    fn dv(&mut self, n: usize) -> Vec<f64> { (0..n).map(|_| self.rd()).collect() }
    #[allow(dead_code)]
    fn fv(&mut self, n: usize) -> Vec<f32> { (0..n).map(|_| self.rf()).collect() }
}

fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

fn key(routine: &str) -> String {
    if let Ok(dir) = std::env::var("FAST_OPENBLAS_KEY") {
        let p = std::path::Path::new(&dir).join(format!("v0334_sym_{routine}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v0334_sym_{routine}.txt"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

struct Case<'a> { p: HashMap<&'a str, &'a str>, line: &'a str }
impl Case<'_> {
    fn u(&self, k: &str) -> usize { self.p.get(k).unwrap_or_else(|| panic!("no {k} in: {}", &self.line[..self.line.len().min(120)])).parse().unwrap() }
    fn c(&self, k: &str) -> char { self.p[k].chars().next().unwrap() }
    fn gen(&self) -> Gen { Gen::seeded(self.p["seed"].parse().unwrap()) }
}

/// Run every case of a key through `f`, which returns the output words; at least `min` cases.
fn replay(routine: &str, min: usize, mut f: impl FnMut(&Case) -> Vec<u64>) {
    let text = key(routine);
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (head, out) = line.split_once('|').expect("a key line has a bar");
        let mut it = head.split_whitespace();
        assert_eq!(it.next(), Some(routine));
        let p: HashMap<&str, &str> = it.map(|kv| kv.split_once('=').unwrap()).collect();
        let case = Case { p, line };
        let got = f(&case);
        // the portable path (what a processor without AVX2 and FMA runs) must give the same words
        let plain = fast_openblas::with_portable_path(|| f(&case));
        assert!(plain == got, "{}: the portable path gives other bits", head.trim());
        n += 1;
        let out = out.trim();
        let ok = if let Some(h) = out.strip_prefix("h:") {
            let same = u64::from_str_radix(h, 16).unwrap() == fnv(&got);
            if !same && bad < 12 { eprintln!("{}: the hash differs", head.trim()); }
            same
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            if want.len() != got.len() { eprintln!("{}: {} words, the key has {}", head.trim(), got.len(), want.len()); false }
            else if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
                if bad < 6 { eprintln!("{}: word {i} of {} is {:016x}, the library gives {:016x} ({} words differ)", head.trim(), want.len(), got[i], want[i], (0..want.len()).filter(|&i| want[i] != got[i]).count()); }
                false
            } else { true }
        };
        if !ok { bad += 1; }
    }
    assert!(n >= min, "{routine}: only {n} cases in the key");
    assert!(bad == 0, "{routine}: {bad} of {n} cases differ");
}

fn dw(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }
#[allow(dead_code)]
fn fw(x: &[f32]) -> Vec<u64> { x.iter().map(|v| v.to_bits() as u64).collect() }

#[test]
fn dsyr2k() {
    replay("dsyr2k", 400, |c| {
        let (n, k, ldc, v) = (c.u("n"), c.u("k"), c.u("ldc"), c.u("variant"));
        let tr = c.c("trans") as u8;
        let (ar, ac) = if tr == b'T' { (k, n) } else { (n, k) };
        let mut g = c.gen();
        let (a, b, mut cc) = (g.dv(ar * ac), g.dv(ar * ac), g.dv(ldc * n));
        let (al, be) = match v { 0 => (-1.0, 1.0), 1 => (g.rd(), 0.0), _ => { let al = g.rd(); (al, g.rd()) } };
        ob::dsyr2k_lower(tr, n, k, al, &a, ar, &b, ar, be, &mut cc, ldc);
        dw(&cc)
    });
}

#[test]
fn dgemv_with_steps() {
    replay("dgemvx", 700, |c| {
        let (m, n, lda, incx, incy, v) = (c.u("m"), c.u("n"), c.u("lda"), c.u("incx"), c.u("incy"), c.u("variant"));
        let tr = c.c("trans") as u8;
        let (lx, ly) = if tr == b'T' { (m, n) } else { (n, m) };
        let mut g = c.gen();
        let (a, x, mut y) = (g.dv(lda * n), g.dv(lx * incx), g.dv(ly * incy));
        let (al, be) = if v == 0 { (-1.0, 1.0) } else { let al = g.rd(); (al, g.rd()) };
        ob::dgemv_inc(tr, m, n, al, &a, lda, &x, incx, be, &mut y, incy);
        dw(&y)
    });
}

#[test]
fn dsytrd() {
    replay("dsytrd", 80, |c| {
        let (n, lda, lwork) = (c.u("n"), c.u("lda"), c.u("lwork"));
        let mut g = c.gen();
        let (mut a, mut d, mut e, mut tau) = (g.dv(lda * n), g.dv(n), g.dv(n), g.dv(n));
        ob::dsytrd_lower(n, &mut a, lda, &mut d, &mut e, &mut tau, lwork);
        let mut out = dw(&a);
        out.extend(dw(&d)); out.extend(dw(&e[..n - 1])); out.extend(dw(&tau[..n - 1]));
        out
    });
}
