// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v0334 against OpenBLAS 0.3.34 itself, every bit
//! (tests/fixtures/v0334_*.txt, made by validation/openblas/make_key_v0334.sh).
//!
//! A line of a key names the routine and its arguments, gives the seed its inputs are made
//! from (the generator of validation/openblas/gen_v0334.c is repeated here) and then either
//! every word of the output or, after `h:`, a 64-bit hash of them (the committed keys of the
//! large routines). With `FAST_OPENBLAS_KEY=<directory>` the full keys of that directory are
//! read instead, which names the first word that differs.
use fast_openblas::v0334 as ob;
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
        let p = std::path::Path::new(&dir).join(format!("v0334_{routine}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v0334_{routine}.txt"));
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
            u64::from_str_radix(h, 16).unwrap() == fnv(&got)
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
fn ddot() {
    replay("ddot", 150, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (x, y) = (g.dv(n * ix), g.dv(n * iy));
        dw(&[ob::ddot(n, &x, ix, &y, iy)])
    });
}

#[test]
fn sdot() {
    replay("sdot", 40, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        if ix != 1 || iy != 1 { return c.line.split_once('|').unwrap().1.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect(); }
        let mut g = c.gen();
        let (x, y) = (g.fv(n), g.fv(n));
        fw(&[ob::sdot(&x, &y)])
    });
}

#[test]
fn daxpy() {
    replay("daxpy", 150, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (x, mut y) = (g.dv(n * ix), g.dv(n * iy));
        let al = g.rd();
        ob::daxpy(n, al, &x, ix, &mut y, iy);
        dw(&y)
    });
}

#[test]
fn dscal() {
    replay("dscal", 150, |c| {
        let (n, ix, z) = (c.u("n"), c.u("incx"), c.u("zero"));
        let mut g = c.gen();
        let mut x = g.dv(n * ix);
        let al = if z == 1 { 0.0 } else { g.rd() };
        if z == 1 && n > 2 { x[1] = -x[1]; }
        ob::dscal(n, al, &mut x, ix);
        dw(&x)
    });
}

#[test]
fn dnrm2() {
    replay("dnrm2", 90, |c| {
        let (n, ix) = (c.u("n"), c.u("incx"));
        let mut g = c.gen();
        let x = g.dv(n * ix);
        dw(&[ob::dnrm2(n, &x, ix)])
    });
}

#[test]
fn dgemv() {
    replay("dgemv", 3000, |c| {
        let (m, n, lda, v) = (c.u("m"), c.u("n"), c.u("lda"), c.u("variant"));
        let t = c.c("trans") as u8;
        let (lx, ly) = if t == b'T' { (m, n) } else { (n, m) };
        let mut g = c.gen();
        let (a, x, mut y) = (g.dv(lda * n), g.dv(lx), g.dv(ly));
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let al = g.rd(); (al, g.rd()) } };
        ob::dgemv(t, m, n, al, &a, lda, &x, be, &mut y);
        dw(&y)
    });
}

#[test]
fn sgemv() {
    replay("sgemv", 3000, |c| {
        let (m, n, lda, v) = (c.u("m"), c.u("n"), c.u("lda"), c.u("variant"));
        let t = c.c("trans") as u8;
        let (lx, ly) = if t == b'T' { (m, n) } else { (n, m) };
        let mut g = c.gen();
        let (a, x, mut y) = (g.fv(lda * n), g.fv(lx), g.fv(ly));
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let al = g.rf(); (al, g.rf()) } };
        ob::sgemv(t, m, n, al, &a, lda, &x, be, &mut y);
        fw(&y)
    });
}

#[test]
fn dgemv_last_rows_transposed() {
    replay("dgemvtail", 2500, |c| {
        let (m, n, lda) = (c.u("m"), c.u("n"), c.u("lda"));
        let mut g = c.gen();
        let (a, x, mut y) = (g.dv(lda * n), g.dv(m), g.dv(n));
        let al = g.rd();
        let be = g.rd();
        ob::dgemv(b'T', m, n, al, &a, lda, &x, be, &mut y);
        dw(&y)
    });
}

#[test]
fn dgemm() {
    replay("dgemm", 3000, |c| {
        let (m, n, k, v) = (c.u("m"), c.u("n"), c.u("k"), c.u("variant"));
        let (ta, tb) = (c.c("ta") as u8, c.c("tb") as u8);
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
        let mut g = c.gen();
        let (a, b, mut cc) = (g.dv(ar * ac), g.dv(br * bc), g.dv(m * n));
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let al = g.rd(); (al, g.rd()) } };
        ob::dgemm(ta, tb, m, n, k, al, &a, ar, &b, br, be, &mut cc, m);
        dw(&cc)
    });
}

#[test]
fn sgemm() {
    replay("sgemm", 3000, |c| {
        let (m, n, k, v) = (c.u("m"), c.u("n"), c.u("k"), c.u("variant"));
        let (ta, tb) = (c.c("ta") as u8, c.c("tb") as u8);
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
        let mut g = c.gen();
        let (a, b, mut cc) = (g.fv(ar * ac), g.fv(br * bc), g.fv(m * n));
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let al = g.rf(); (al, g.rf()) } };
        ob::sgemm(ta, tb, m, n, k, al, &a, ar, &b, br, be, &mut cc, m);
        fw(&cc)
    });
}

/// The triangular matrix of the key: random entries, the diagonal pushed away from zero, and
/// for a unit diagonal the rest scaled down.
fn tri(g: &mut Gen, n: usize, unit: bool) -> Vec<f64> {
    let mut a = g.dv(n * n);
    tri_fix(&mut a, n, unit);
    a
}
fn tri_fix(a: &mut [f64], n: usize, unit: bool) {
    for i in 0..n { let d = a[i + i * n]; a[i + i * n] = (if d < 0.0 { -1.0 } else { 1.0 }) * (4.0 + d.abs()); }
    if unit { for (i, v) in a.iter_mut().enumerate() { if i % (n + 1) != 0 { *v /= 64.0 * n as f64; } } }
}

#[test]
fn dtrsv() {
    replay("dtrsv", 240, |c| {
        let n = c.u("n");
        let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
        let mut g = c.gen();
        let mut a = g.dv(n * n);
        let mut x = g.dv(n);
        tri_fix(&mut a, n, di == b'U');
        ob::dtrsv(ul, tr, di, n, &a, n, &mut x);
        dw(&x)
    });
}

#[test]
fn dtrsm() {
    replay("dtrsm", 800, |c| {
        let (m, n) = (c.u("m"), c.u("n"));
        let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
        let mut g = c.gen();
        let mut a = g.dv(m * m);
        let mut b = g.dv(m * n);
        tri_fix(&mut a, m, di == b'U');
        ob::dtrsm_left(ul, tr, di, m, n, 1.0, &a, m, &mut b, m);
        dw(&b)
    });
}

#[test]
fn dgesv() {
    replay("dgesv", 60, |c| {
        let (n, nrhs, ident) = (c.u("n"), c.u("nrhs"), c.u("identity"));
        let mut g = c.gen();
        let mut a = g.dv(n * n);
        let mut b = g.dv(n * nrhs);
        if ident == 1 { for v in b.iter_mut() { *v = 0.0; } for i in 0..n { b[i + i * n] = 1.0; } }
        let mut ipiv = vec![0i32; n];
        let info = ob::dgesv(n, nrhs, &mut a, n, &mut ipiv, &mut b, n);
        assert_eq!(info, c.u("info"));
        let mut w = dw(&a);
        w.extend(dw(&b));
        w.extend(ipiv.iter().map(|&p| p as u64));
        w
    });
}

#[test]
fn spotrf_and_spotri_small() {
    replay("spotrf", 40, |c| {
        let (n, inv) = (c.u("n"), c.u("inverse"));
        let ul = c.c("uplo") as u8;
        let stored: Vec<u64> = c.line.split_once('|').unwrap().1.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
        if n > 32 || ul != b'L' { return stored; }
        let mut g = c.gen();
        let gm = g.dv(n * n);
        // the matrix of the key: G'G / n (G scaled by 1/256) plus the identity, in double, rounded to float
        let mut a = vec![0.0f32; n * n];
        for i in 0..n { for j in 0..n {
            let mut v = 0.0f64;
            for k in 0..n { v += gm[k + i * n] / 256.0 * (gm[k + j * n] / 256.0); }
            a[i + j * n] = (v / n as f64 + if i == j { 1.0 } else { 0.0 }) as f32;
        } }
        let mut info = ob::spotrf_lower_small(n, &mut a, n);
        if inv == 1 && info == 0 { info = ob::spotri_lower_small(n, &mut a, n); }
        assert_eq!(info, c.u("info"));
        // the routine leaves the upper triangle as it was: compare the lower triangle only
        let mut w = fw(&a);
        for j in 0..n { for i in 0..j { w[i + j * n] = stored[i + j * n]; } }
        w
    });
}
