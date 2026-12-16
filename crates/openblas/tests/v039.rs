// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v039 against OpenBLAS 0.3.9 as the pinned GEMMA binary holds it, every bit
//! (tests/fixtures/v039_*.txt, made by validation/openblas/make_key_v039.sh).
//!
//! A line of a key names the routine and its arguments, gives the seed its inputs are made
//! from (the generator of validation/pinned_gemma/inj.h is repeated here) and then either
//! every word of the output or, after `h:`, a 64-bit hash of them (the committed keys of the
//! large routines). With `FAST_OPENBLAS_KEY=<directory>` the full keys of that directory are
//! read instead, which names the first word that differs.
use fast_openblas::v039 as ob;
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
        let p = std::path::Path::new(&dir).join(format!("v039_{routine}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v039_{routine}.txt"));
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

#[allow(dead_code)]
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
fn dgemm_large() {
    replay("dgemmbig", 30, |c| {
        let (m, n, k, v) = (c.u("m"), c.u("n"), c.u("k"), c.u("variant"));
        let (ta, tb) = (c.c("ta") as u8, c.c("tb") as u8);
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
        let mut g = c.gen();
        let (a, b, mut cc) = (g.dv(ar * ac), g.dv(br * bc), g.dv(m * n));
        let (al, be) = match v { 0 => (1.0, 0.0), _ => { let al = g.rd(); (al, g.rd()) } };
        ob::dgemm(ta, tb, m, n, k, al, &a, ar, &b, br, be, &mut cc, m);
        dw(&cc)
    });
}

#[test]
fn dsymv() {
    replay("dsymv", 150, |c| {
        let (n, lda, v) = (c.u("n"), c.u("lda"), c.u("variant"));
        let mut g = c.gen();
        let (a, x, mut y) = (g.dv(lda * n), g.dv(n), g.dv(n));
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let al = g.rd(); (if v == 3 { 0.0 } else { al }, g.rd()) } };
        ob::dsymv_lower(n, al, &a, lda, &x, be, &mut y);
        dw(&y)
    });
}

#[test]
fn dsyr2() {
    replay("dsyr2", 80, |c| {
        let (n, lda, v) = (c.u("n"), c.u("lda"), c.u("variant"));
        let mut g = c.gen();
        let (mut a, x, y) = (g.dv(lda * n), g.dv(n), g.dv(n));
        let al = if v == 0 { -1.0 } else { g.rd() };
        ob::dsyr2_lower(n, al, &x, &y, &mut a, lda);
        dw(&a)
    });
}

#[test]
fn dger() {
    replay("dger", 200, |c| {
        let (m, n, lda, v) = (c.u("m"), c.u("n"), c.u("lda"), c.u("variant"));
        let mut g = c.gen();
        let (mut a, x, y) = (g.dv(lda * n), g.dv(m), g.dv(n));
        let al = if v == 0 { -1.0 } else { g.rd() };
        ob::dger(m, n, al, &x, &y, &mut a, lda);
        dw(&a)
    });
}

#[test]
fn dtrmm() {
    replay("dtrmm", 1500, |c| {
        let (m, n, v) = (c.u("m"), c.u("n"), c.u("variant"));
        let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
        let mut g = c.gen();
        let (a, mut b) = (g.dv(n * n), g.dv(m * n));
        let al = match v { 0 => 1.0, 1 => -1.0, _ => g.rd() };
        ob::dtrmm_right(ul, tr, di, m, n, al, &a, n, &mut b, m);
        dw(&b)
    });
}

#[test]
fn dtrmv() {
    replay("dtrmv", 250, |c| {
        let n = c.u("n");
        let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
        let mut g = c.gen();
        let (a, mut x) = (g.dv(n * n), g.dv(n));
        ob::dtrmv(ul, tr, di, n, &a, n, &mut x);
        dw(&x)
    });
}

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
    replay("dgemvx", 2000, |c| {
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

// ---------------------------------------------------------------------------------------------
// the dense LAPACK routines behind dsyevr (validation/openblas/gen_v039_dense.c)
use fast_openblas::v039::dense;

#[test]
fn dlarfg() {
    replay("dlarfg", 40, |c| {
        let (n, v) = (c.u("n"), c.u("variant"));
        let mut g = c.gen();
        let mut x = g.dv(n + 1);
        if v == 1 { for t in x[..n].iter_mut() { *t *= f64::from_bits(0x0170000000000000); } }
        if v == 2 { for t in x[1..n].iter_mut() { *t = 0.0; } }
        if v == 3 { x[0] = -x[0].abs(); }
        let (head, tail) = x.split_at_mut(1);
        let tau = dense::dlarfg(n, &mut head[0], &mut tail[..n - 1]);
        x[n] = tau;
        dw(&x)
    });
}

#[test]
fn dsytrd() {
    replay("dsytrd", 80, |c| {
        let (n, lda, lwork) = (c.u("n"), c.u("lda"), c.u("lwork"));
        let mut g = c.gen();
        let (mut a, mut d, mut e, mut tau) = (g.dv(lda * n), g.dv(n), g.dv(n), g.dv(n));
        dense::dsytrd_lower(n, &mut a, lda, &mut d, &mut e, &mut tau, lwork);
        let mut out = dw(&a);
        out.extend(dw(&d)); out.extend(dw(&e[..n - 1])); out.extend(dw(&tau[..n - 1]));
        out
    });
}

#[test]
fn dormtr() {
    replay("dormtr", 100, |c| {
        let (n, nc, lwork) = (c.u("n"), c.u("nc"), c.u("lwork"));
        let mut g = c.gen();
        let (mut a, mut d, mut e, mut tau) = (g.dv(n * n), g.dv(n), g.dv(n), g.dv(n));
        let mut cc = g.dv(n * nc);
        dense::dsytrd_lower(n, &mut a, n, &mut d, &mut e, &mut tau, 32 * n);
        dense::dormtr_left_lower_notrans(n, nc, &a, n, &tau, &mut cc, n, lwork);
        dw(&cc)
    });
}

/// The symmetric matrix of a `dsyevr` case (`symm` of validation/openblas/gen_v039_dense.c).
fn symm(g: &mut Gen, n: usize, lda: usize, kind: usize) -> Vec<f64> {
    let mut a = g.dv(lda * n);
    if kind == 1 {
        let k = n + 3;
        let b = g.dv(n * k);
        for i in 0..n {
            for j in 0..=i {
                let mut v = 0.0;
                for l in 0..k { v += b[i * k + l] * b[j * k + l]; }
                v /= k as f64;
                a[i + j * lda] = v;
                a[j + i * lda] = v;
            }
        }
        return a;
    }
    if kind == 2 {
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
    let p2 = |k: i64| f64::from_bits(((1023 + k) as u64) << 52);
    for i in 0..n {
        for j in 0..=i {
            let mut v = g.rd();
            if kind == 3 && j < n / 2 && i >= n / 2 { v = 0.0; }
            if kind == 4 { v *= p2(-600); }
            if kind == 5 { v *= p2(600); }
            if kind == 6 && (i != j || n % 2 == 1) { v = 0.0; }
            a[i + j * lda] = v;
            a[j + i * lda] = v;
        }
    }
    a
}

#[test]
fn dsyevr() {
    replay("dsyevr", 270, |c| {
        let (n, lda, kind, lwork) = (c.u("n"), c.u("lda"), c.u("kind"), c.u("lwork"));
        assert_eq!(lwork, ob::syevr::dsyevr_lwork(n));
        let mut g = c.gen();
        let mut a = symm(&mut g, n, lda, kind);
        let (mut w, mut z, mut isuppz) = (vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
        let info = ob::syevr::dsyevr_lower(n, &mut a, lda, 1.0e-7, &mut w, &mut z, n, &mut isuppz, lwork);
        assert_eq!(info, c.u("info") as i32);
        let mut out = dw(&w);
        out.extend(isuppz.iter().map(|&v| (v as f64).to_bits()));
        out.extend(dw(&z));
        out
    });
}

/// The successor of `dsyevr_lower` against the key of the released routine (the matrices of
/// that key hold numbers only).
#[test]
fn dsyevr_v2() {
    replay("dsyevr", 270, |c| {
        let (n, lda, kind, lwork) = (c.u("n"), c.u("lda"), c.u("kind"), c.u("lwork"));
        let mut g = c.gen();
        let mut a = symm(&mut g, n, lda, kind);
        let (mut w, mut z, mut isuppz) = (vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
        let r = ob::syevr::dsyevr_lower_v2(n, &mut a, lda, 1.0e-7, &mut w, &mut z, n, &mut isuppz, lwork).expect("a matrix of numbers");
        assert_eq!((r.info, r.m), (c.u("info") as i32, n));
        let mut out = dw(&w);
        out.extend(isuppz.iter().map(|&v| (v as f64).to_bits()));
        out.extend(dw(&z));
        out
    });
}
