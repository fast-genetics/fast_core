// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v039::syev against LAPACK 3.9.0 as the pinned GEMMA binary holds it, every
//! bit (tests/fixtures/v039_dsyev.txt, v039_dlartg.txt, v039_dlaev2.txt, v039_dlasr.txt,
//! v039_dsteqr.txt, v039_dorgtr.txt, made
//! by validation/openblas/make_key_v039_syev.sh).
//!
//! A line of a key names the routine and its arguments, gives the seed its inputs are made
//! from (the generators of validation/openblas/gen_v039_syev.c are repeated here) and then
//! either every word of the output or, after `h:`, a 64-bit hash of them. With
//! `FAST_OPENBLAS_KEY=<directory>` the full keys of that directory are read instead, which
//! names the first word that differs.
use fast_openblas::v039::{dense, syev};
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
    fn ru(&mut self) -> f64 { (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0) }
    fn dv(&mut self, n: usize) -> Vec<f64> { (0..n).map(|_| self.rd()).collect() }
}

fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

fn key(routine: &str) -> String {
    if let Ok(dir) = std::env::var("FAST_OPENBLAS_KEY") {
        let p = std::path::Path::new(&dir).join(format!("v039_{routine}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v039_{routine}.txt"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

struct Case<'a> { p: HashMap<&'a str, &'a str>, line: &'a str }
impl Case<'_> {
    fn u(&self, k: &str) -> usize { self.p.get(k).unwrap_or_else(|| panic!("no {k} in: {}", &self.line[..self.line.len().min(120)])).parse().unwrap() }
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
        // every bit on x86-64, but for the dsyev cases with a NaN below the diagonal (kind 7):
        // there the reduction meets the NaN in the kernels, and the signs of the NaNs that
        // come out are not those of the original (see the module's text in src/v039/syev.rs)
        let strict = cfg!(target_arch = "x86_64") && !(routine == "dsyev" && case.p.get("kind") == Some(&"7"));
        let got = f(&case);
        n += 1;
        let out = out.trim();
        let ok = if let Some(h) = out.strip_prefix("h:") {
            let same = hash_ok(h, &got, strict);
            if !same && bad < 6 { eprintln!("{}: the hash of {} words differs", head.trim(), got.len()); }
            same
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            if want.len() != got.len() {
                if bad < 6 { eprintln!("{}: {} words, the key has {}", head.trim(), got.len(), want.len()); }
                false
            } else if let Some(i) = (0..want.len()).find(|&i| differ(want[i], got[i], strict)) {
                if bad < 6 { eprintln!("{}: word {i} of {} is {:016x}, the original gives {:016x} ({} words differ)", head.trim(), want.len(), got[i], want[i], (0..want.len()).filter(|&i| differ(want[i], got[i], strict)).count()); }
                false
            } else { true }
        };
        if !ok { bad += 1; }
    }
    assert!(n >= min, "{routine}: only {n} cases in the key");
    assert!(bad == 0, "{routine}: {bad} of {n} cases differ");
}

/// Whether two words of a case that the key holds whole differ. Where `strict` (on x86-64):
/// any bit. Elsewhere two NaNs that differ in their sign only are taken as the same (see
/// [`fnv_nan`]).
fn differ(want: u64, got: u64, strict: bool) -> bool {
    if strict { return want != got; }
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
/// Whether the hashes of a key line (`h:<every bit>` and, with a NaN, ` n:<NaNs without their
/// sign>`) are those of the words.
fn hash_ok(h: &str, got: &[u64], strict: bool) -> bool {
    let (raw, canon) = match h.split_once(" n:") { Some((r, c)) => (r, Some(c)), None => (h, None) };
    let hex = |t: &str| u64::from_str_radix(t.trim(), 16).unwrap();
    if strict { return hex(raw) == fnv(got); }
    match canon { Some(c) => hex(c) == fnv_nan(got), None => hex(raw) == fnv(got) }
}

fn dw(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }
fn pw2(k: i32) -> f64 { let mut x = 1.0f64; let mut k = k; while k > 0 { x *= 2.0; k -= 1; } while k < 0 { x *= 0.5; k += 1; } x }
/// The NaN of the inputs: the one an invalid operation makes on x86-64.
const NANV: f64 = f64::from_bits(0xfff8000000000000);

#[test]
fn dlartg() {
    const EX: [i32; 8] = [0, 400, 478, 484, 490, 500, 900, 1000];
    replay("dlartg", 500, |c| {
        let v = c.u("variant");
        let mut g = c.gen();
        let (mut f, mut gg) = (g.rd(), g.rd());
        if (1..=8).contains(&v) {
            let (ef, eg) = (EX[(g.next() % 8) as usize], EX[(g.next() % 8) as usize]);
            f *= pw2(if v & 1 != 0 { ef } else { -ef });
            gg *= pw2(if v & 2 != 0 { eg } else { -eg });
            if v > 4 { gg = f * (1.0 + g.ru()); }
        }
        if v == 9 { gg = 0.0; }
        if v == 10 { f = 0.0; }
        if v == 11 { gg = NANV; }
        if v == 12 { f = NANV; }
        let (cs, sn, r) = syev::dlartg(f, gg);
        dw(&[cs, sn, r])
    });
}

fn rnan(g: &mut Gen) -> f64 { f64::from_bits(if g.next() & 1 != 0 { 0xfff8000000000000 } else { 0x7ff8000000000000 }) }

#[test]
fn dlaev2() {
    replay("dlaev2", 390, |cs| {
        let v = cs.u("variant");
        let mut g = cs.gen();
        let (mut a, mut b, mut c) = (g.rd(), g.rd(), g.rd());
        if v == 1 { c = a; }
        if v == 2 { b = 0.0; }
        if v == 3 { c = -a; }
        if v == 4 { b *= pw2(200); }
        if v == 5 { b *= pw2(-200); }
        if v >= 6 {
            let m = v - 5;
            if m & 1 != 0 { a = rnan(&mut g); }
            if m & 2 != 0 { b = rnan(&mut g); }
            if m & 4 != 0 { c = rnan(&mut g); }
        }
        let r = syev::dlaev2(a, b, c);
        if v < 6 {
            // for numbers it is the routine of `stemr`
            let q = fast_openblas::v039::stemr::dlaev2(a, b, c);
            assert_eq!(dw(&[r.0, r.1, r.2, r.3]), dw(&[q.0, q.1, q.2, q.3]));
        }
        dw(&[r.0, r.1, r.2, r.3])
    });
}

#[test]
fn dlasr() {
    replay("dlasr", 120, |cs| {
        let (m, n, lda, dir, v) = (cs.u("m"), cs.u("n"), cs.u("lda"), cs.u("direct"), cs.u("variant"));
        let mut g = cs.gen();
        let (mut a, mut c, mut s) = (g.dv(lda * n), g.dv(n), g.dv(n));
        if v == 1 { for j in (0..n).step_by(3) { c[j] = 1.0; s[j] = 0.0; } }
        if v == 2 {
            for x in a.iter_mut() { if g.next() % 10 == 0 { *x = rnan(&mut g); } }
            for j in 0..n {
                if g.next() % 10 == 0 { c[j] = rnan(&mut g); }
                if g.next() % 10 == 0 { s[j] = rnan(&mut g); }
            }
        }
        syev::dlasr_right_variable(dir == 0, m, n, &c, &s, &mut a, lda);
        dw(&a)
    });
}

/// The tridiagonal matrix of a `dsteqr` case (`tri` of the generator).
fn tri(g: &mut Gen, kind: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut d, mut e) = (vec![0.0; n], vec![0.0; n]);
    for i in 0..n { d[i] = g.rd(); e[i] = g.rd(); }
    for i in 0..n {
        if kind == 1 { d[i] *= pw2(-500); e[i] *= pw2(-500); }
        if kind == 2 { d[i] *= pw2(600); e[i] *= pw2(600); }
        if kind == 3 && i % 5 == 4 { e[i] = 0.0; }
        if kind == 4 { d[i] = 2.0; e[i] = -1.0; }
        if kind == 5 { d[i] *= pw2(-((i % 200) as i32)); e[i] *= pw2(-((i % 200) as i32)); }
    }
    if kind == 6 { d[n / 2] = rnan(g); }
    if kind == 7 { e[n / 3] = rnan(g); }
    (d, e)
}

#[test]
fn dsteqr() {
    replay("dsteqr", 170, |c| {
        let (n, ldz, kind) = (c.u("n"), c.u("ldz"), c.u("kind"));
        let mut g = c.gen();
        let (mut d, mut e) = tri(&mut g, kind, n);
        let mut z = g.dv(ldz * n);
        let info = syev::dsteqr_v(n, &mut d, &mut e, &mut z, ldz);
        assert_eq!(info, c.u("info") as i32);
        let mut out = dw(&d);
        out.extend(dw(&e[..n - 1]));
        out.extend(dw(&z));
        out
    });
}

#[test]
fn dorgtr() {
    replay("dorgtr", 80, |c| {
        let (n, lda, lwork) = (c.u("n"), c.u("lda"), c.u("lwork"));
        let mut g = c.gen();
        let (mut a, mut d, mut e, mut tau) = (g.dv(lda * n), g.dv(n), g.dv(n), g.dv(n));
        dense::dsytrd_lower(n, &mut a, lda, &mut d, &mut e, &mut tau, 32 * n);
        syev::dorgtr_lower(n, &mut a, lda, &tau, lwork);
        dw(&a)
    });
}

/// The symmetric matrix of a `dsyev` case (`symm` of the generator, which describes the kinds).
fn symm(g: &mut Gen, n: usize, lda: usize, kind: usize) -> Vec<f64> {
    let mut a = g.dv(lda * n);
    if kind == 1 || kind == 11 {
        let p = (n / 3).max(1);
        let b = g.dv(n * p);
        let sc = pw2(-1040);
        for i in 0..n {
            for j in 0..=i {
                let mut v = 0.0;
                for l in 0..p { v += b[i * p + l] * b[j * p + l]; }
                v /= p as f64;
                if kind == 11 { v *= sc; }
                a[i + j * lda] = v;
                a[j + i * lda] = v;
            }
        }
        return a;
    }
    if kind == 2 {
        let p = 2 * n + 1;
        let mut b: Vec<f64> = (0..n * p).map(|_| (g.next() % 3) as f64).collect();
        for l in 0..p {
            let mut s = 0.0;
            for i in 0..n { s += b[i * p + l]; }
            s /= n as f64;
            for i in 0..n { b[i * p + l] -= s; }
        }
        for i in 0..n {
            for j in 0..=i {
                let mut v = 0.0;
                for l in 0..p { v += b[i * p + l] * b[j * p + l]; }
                v /= p as f64;
                a[i + j * lda] = v;
                a[j + i * lda] = v;
            }
        }
        return a;
    }
    if kind == 9 {
        let u: Vec<f64> = (0..n).map(|_| ((g.next() % 5) as i64 - 2) as f64).collect();
        for i in 0..n {
            for j in 0..=i {
                let mut v = u[i] * u[j];
                if i == j { v += 3.0; }
                a[i + j * lda] = v;
                a[j + i * lda] = v;
            }
        }
        return a;
    }
    for i in 0..n {
        for j in 0..=i {
            let mut v = g.rd();
            if kind == 10 && j < n / 2 && i >= n / 2 { v = 0.0; }
            if kind == 3 { v *= pw2(-600); }
            if kind == 4 { v *= pw2(600); }
            if (kind == 5 || kind == 6 || kind == 8) && i != j { v = 0.0; }
            if kind == 6 && i == j { v = 1.0; }
            if kind == 8 { v = 0.0; }
            a[i + j * lda] = v;
            a[j + i * lda] = v;
        }
    }
    if kind == 7 {
        let (i, j) = (n / 2, n / 3);
        a[i + j * lda] = NANV;
        a[j + i * lda] = NANV;
    }
    if kind == 12 { a[0] = NANV; }
    a
}

#[test]
fn dsyev() {
    let mut gemma = 0;
    replay("dsyev", 410, |c| {
        let (n, lda, kind, lwork) = (c.u("n"), c.u("lda"), c.u("kind"), c.u("lwork"));
        if lwork == 3 * n { gemma += 1; }
        let mut g = c.gen();
        let mut a = symm(&mut g, n, lda, kind);
        let mut w = vec![0.0; n];
        let info = syev::dsyev_lower(n, &mut a, lda, &mut w, lwork);
        assert_eq!(info, c.u("info") as i32, "{}", &c.line[..c.line.len().min(100)]);
        let mut out = dw(&w);
        out.extend(dw(&a));
        out
    });
    assert!(gemma >= 340, "only {gemma} cases with the workspace GEMMA gives");
}

#[test]
fn a_workspace_that_is_too_short_is_refused() {
    let mut a = vec![2.0, 1.0, 1.0, 2.0];
    let mut w = vec![0.0; 2];
    assert_eq!(syev::dsyev_lower(2, &mut a, 2, &mut w, 4), -8);
    assert_eq!(a, [2.0, 1.0, 1.0, 2.0]);
    assert_eq!(syev::dsyev_lwork(100), 3400);
}
