// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The dense routines of fast_openblas::v0334::lapack that Armadillo calls in SAIGE 1.5.3,
//! against OpenBLAS 0.3.34 itself, every bit (tests/fixtures/v0334_<routine>.txt, made by
//! validation/openblas/make_key_v0334_dense.sh in the image of SAIGE 1.5.3 with the Haswell
//! kernels on one thread; the generator of its inputs, gen_v0334_dense.c, is repeated here).
//!
//! A line of a key holds every output word, or a hash of them (`h:`) and, when the output
//! holds a NaN, a second hash with the sign of every NaN cleared (`n:`). Every bit is compared,
//! except the sign of a NaN: these routines give a NaN where the library does, with its
//! payload, but not always with its sign (see the module documentation of
//! `fast_openblas::v0334::lapack`); the number of lines that differ in that sign alone is
//! printed. Any other difference fails, in a NaN (its payload, a NaN for a number) or not.
//! The routines added since (`dgesdd_s_small`, and `arma156::pinv` against Armadillo 15.6
//! itself, `v0334_arma156_pinv.txt` by `make_key_arma156_pinv.sh`) are compared in every bit,
//! the sign of NaNs too. `FAST_OPENBLAS_KEY=<directory>` reads full keys (`MODE=full`), which
//! name the first word that differs.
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
    fn dv(&mut self, n: usize) -> Vec<f64> { (0..n).map(|_| self.rd()).collect() }
}

fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

fn fnv_nan(words: &[u64]) -> u64 {
    let c: Vec<u64> = words.iter().map(|&w| if f64::from_bits(w).is_nan() { w & !(1 << 63) } else { w }).collect();
    fnv(&c)
}

/// The hash of a line against the words: the one without the sign of NaNs where there is one.
fn hash_ok(h: &str, got: &[u64]) -> (bool, bool) {
    let (raw, canon) = match h.split_once(" n:") { Some((r, c)) => (r, Some(c)), None => (h, None) };
    let hex = |t: &str| u64::from_str_radix(t.trim(), 16).unwrap();
    let exact = hex(raw) == fnv(got);
    (exact, exact || canon.is_some_and(|c| hex(c) == fnv_nan(got)))
}

/// Two words are the same, or two NaNs that differ in their sign only.
fn same(want: u64, got: u64) -> bool {
    let nan = |w: u64| f64::from_bits(w).is_nan();
    want == got || (nan(want) && nan(got) && (want ^ got) == 1 << 63)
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
    fn gen(&self) -> Gen { Gen::seeded(self.p["seed"].parse().unwrap()) }
}

/// Run every case of a key through `f`, which returns the output words; at least `min` cases.
/// The sign of a NaN may differ (the routines of 0.21.0, see the module documentation).
fn replay(routine: &str, min: usize, f: impl FnMut(&Case) -> Vec<u64>) { replay_with(routine, min, true, f) }

/// [`replay`] with every bit compared, the sign of NaNs too (every routine added after 0.21.0).
fn replay_exact(routine: &str, min: usize, f: impl FnMut(&Case) -> Vec<u64>) { replay_with(routine, min, false, f) }

fn replay_with(routine: &str, min: usize, nan_sign: bool, mut f: impl FnMut(&Case) -> Vec<u64>) {
    let eq = |want: u64, got: u64| if nan_sign { same(want, got) } else { want == got };
    let text = key(routine);
    let (mut n, mut bad, mut sign, mut paths) = (0usize, 0usize, 0usize, 0usize);
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (head, out) = line.split_once('|').expect("a key line has a bar");
        let mut it = head.split_whitespace();
        assert_eq!(it.next(), Some(routine));
        let p: HashMap<&str, &str> = it.map(|kv| kv.split_once('=').unwrap()).collect();
        let case = Case { p, line };
        let got = f(&case);
        // the portable path (what a processor without AVX2 and FMA runs) must give the same words
        let plain = fast_openblas::with_portable_path(|| f(&case));
        if plain.len() != got.len() || (0..got.len()).any(|i| !eq(got[i], plain[i])) {
            paths += 1;
            if paths < 6 { eprintln!("{}: the portable path gives other bits", head.trim()); }
        }
        n += 1;
        let out = out.trim();
        let (exact, ok) = if let Some(h) = out.strip_prefix("h:") {
            let (exact, ok) = hash_ok(h, &got);
            let ok = ok && (nan_sign || exact);
            if !ok && bad < 12 { eprintln!("{}: the hash differs", head.trim()); }
            (exact, ok)
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            if want.len() != got.len() { eprintln!("{}: {} words, the key has {}", head.trim(), got.len(), want.len()); (false, false) }
            else if let Some(i) = (0..want.len()).find(|&i| !eq(want[i], got[i])) {
                if bad < 12 { eprintln!("{}: word {i} of {} is {:016x}, the library gives {:016x} ({} words differ)", head.trim(), want.len(), got[i], want[i], (0..want.len()).filter(|&i| !eq(want[i], got[i])).count()); }
                (false, false)
            } else { (want == got, true) }
        };
        if !ok { bad += 1; } else if !exact { sign += 1; }
    }
    if nan_sign {
        eprintln!("{routine}: {n} cases, {bad} differ, {sign} more in the sign of a NaN only; {paths} where the two paths differ");
    } else {
        eprintln!("{routine}: {n} cases, {bad} differ; {paths} where the two paths differ");
    }
    assert!(n >= min, "{routine}: only {n} cases in the key");
    assert!(bad == 0 && paths == 0, "{routine}: {bad} of {n} cases differ, {paths} between the paths");
}

fn dw(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }

const QNAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

/// 2^e, for a normal power.
fn p2(e: i32) -> f64 { f64::from_bits(((1023 + e) as u64) << 52) }

/// The m x n matrix of a case, by kind (`matrix` of gen_v0334_dense.c).
fn matrix(g: &mut Gen, m: usize, n: usize, lda: usize, kind: usize) -> Vec<f64> {
    let mut a = g.dv(lda * n);
    let mn = (m * n) as u64;
    match kind {
        1 => for i in 0..m {
            let w = a[i].abs() * p2(-9);
            a[i] = w;
            for j in 1..n { a[i + j * lda] = w * (g.next() % 3) as f64; }
        },
        2 => { let j0 = (g.next() % n as u64) as usize; for i in 0..m { a[i + j0 * lda] = 0.0; } }
        3 => if n >= 2 { for i in 0..m { a[i + lda] = 3.0 * a[i]; } },
        4 => if n >= 3 { for i in 0..m { a[i + (n - 1) * lda] = a[i] + a[i + lda]; } } else if n == 2 { for i in 0..m { a[i + lda] = a[i] * 0.5; } },
        5..=7 => {
            let s = match kind { 5 => p2(-1000), 6 => p2(1000), _ => p2(1015) };
            for j in 0..n { for i in 0..m { a[i + j * lda] *= s; } }
        }
        8 => for j in 0..n { for i in (m + 1) / 2..m { a[i + j * lda] = 0.0; } },
        9 => { let p = (g.next() % mn) as usize; a[p % m + (p / m) * lda] = QNAN; }
        10 => {
            let p = (g.next() % mn) as usize; a[p % m + (p / m) * lda] = f64::INFINITY;
            let q = (g.next() % mn) as usize; a[q % m + (q / m) * lda] = f64::NEG_INFINITY;
        }
        11 => for j in 0..n { for i in 0..m { if i != j { a[i + j * lda] = 0.0; } } },
        12 => for j in 0..n { for i in 0..m { a[i + j * lda] = ((g.next() % 5) as i64 - 2) as f64; } },
        _ => {}
    }
    a
}

#[test]
fn qr() {
    replay("qr", 2500, |c| {
        let (m, n, lda, kind) = (c.u("m"), c.u("n"), c.u("lda"), c.u("kind"));
        let mut g = c.gen();
        let mut a = matrix(&mut g, m, n, lda, kind);
        let k = m.min(n);
        let mut tau = vec![0.0f64; k];
        ob::dgeqrf(m, n, &mut a, lda, &mut tau);
        let mut out = dw(&a);
        out.extend(dw(&tau));
        ob::dorgqr(m, k, k, &mut a, lda, &tau);
        for j in 0..k { out.extend(dw(&a[j * lda..j * lda + m])); }
        out
    });
}

#[test]
fn syrk() {
    replay("syrk", 2000, |c| {
        let (ul, tr) = (c.p["uplo"].as_bytes()[0], c.p["trans"].as_bytes()[0]);
        let (n, k, lda, ldc, kind, v) = (c.u("n"), c.u("k"), c.u("lda"), c.u("ldc"), c.u("kind"), c.u("variant"));
        let mut g = c.gen();
        let (ar, ac) = if tr == b'T' { (k, n) } else { (n, k) };
        let a = matrix(&mut g, ar, ac, lda, kind);
        let mut cm = g.dv(ldc * n);
        let (al, be) = match v { 0 => (1.0, 0.0), 1 => (-1.0, 1.0), _ => { let x = g.rd(); (x, g.rd()) } };
        ob::dsyrk(ul, tr, n, k, al, &a, lda, be, &mut cm, ldc);
        dw(&cm)
    });
}

/// The symmetric matrix of a case of dpotrf (`sym` of gen_v0334_dense.c).
fn sym(g: &mut Gen, n: usize, lda: usize, kind: usize) -> Vec<f64> {
    let mut a = g.dv(lda * n);
    match kind {
        5 => { for j in 0..n { for i in j..n { let v = g.rd(); a[i + j * lda] = v; a[j + i * lda] = v; } } return a; }
        6 => { for j in 0..n { for i in 0..n { a[i + j * lda] = if i == j { g.rd().abs() } else { 0.0 }; } } return a; }
        7 => { for j in 0..n { for i in 0..n { a[i + j * lda] = 0.0; } } return a; }
        _ => {}
    }
    let k = if kind == 2 { 50 } else { n };
    let mut b = g.dv(k * n);
    if kind == 1 && n >= 2 { for i in 0..k { b[i + (n - 1) * k] = b[i]; } }
    if kind == 2 { for j in 1..n { for i in 0..k { b[i + j * k] = b[i] + b[i + j * k] * p2(-26); } } }
    if kind == 3 || kind == 4 { let s = if kind == 3 { p2(-500) } else { p2(14) }; for v in b.iter_mut() { *v *= s; } }
    for j in 0..n {
        for i in 0..n {
            let mut s = 0.0f64;
            for l in 0..k { s += b[l + i * k] * b[l + j * k]; }
            a[i + j * lda] = s;
        }
    }
    if kind == 8 {
        let i = (g.next() % n as u64) as usize;
        let j = (g.next() % n as u64) as usize;
        a[i + j * lda] = QNAN;
        a[j + i * lda] = QNAN;
    }
    a
}

#[test]
fn potrf() {
    replay("potrf", 850, |c| {
        let (n, lda, kind) = (c.u("n"), c.u("lda"), c.u("kind"));
        let mut g = c.gen();
        if c.p["call"] == "potri" {
            let mut a = g.dv(lda * n);
            if kind == 1 { let i = (g.next() % n as u64) as usize; a[i + i * lda] = 0.0; }
            if kind == 2 { for j in 0..n { for i in j..n { a[i + j * lda] *= p2(-1000); } } }
            if kind == 3 {
                let j = (g.next() % n as u64) as usize;
                let i = j + (g.next() % (n - j) as u64) as usize;
                a[i + j * lda] = QNAN;
            }
            assert_eq!(ob::dpotri_lower_small(n, &mut a, lda), c.u("info"), "{}", c.line);
            return dw(&a);
        }
        let mut a = sym(&mut g, n, lda, kind);
        let info = ob::dpotrf_lower_small(n, &mut a, lda);
        assert_eq!(info, c.u("info"), "{}", &c.line[..c.line.find('|').unwrap()]);
        let mut out = dw(&a);
        if info == 0 {
            assert_eq!(ob::dpotri_lower_small(n, &mut a, lda), c.u("info2"));
            out.extend(dw(&a));
        }
        out
    });
}

/// The n x n matrix of a case of dgesdd (`svd_matrix` of gen_v0334_dense.c).
fn svd_matrix(g: &mut Gen, n: usize, lda: usize, kind: usize) -> Vec<f64> {
    if kind <= 12 { return matrix(g, n, n, lda, kind); }
    if kind <= 21 { return sym(g, n, lda, kind - 13); }
    let mut a = g.dv(lda * n);
    match kind {
        22 | 23 => {
            let e = if kind == 22 { 3 } else { -3 };
            for j in 0..n { for i in 0..n { a[i + j * lda] *= p2(e * (i + j) as i32); } }
        }
        24 => {
            let r = (n / 2).max(1);
            let b = g.dv(n * r);
            let c = g.dv(r * n);
            for j in 0..n {
                for i in 0..n {
                    let mut s = 0.0f64;
                    for l in 0..r { s += b[i + l * n] * c[l + j * r]; }
                    a[i + j * lda] = s;
                }
            }
        }
        25 => {
            for j in 0..n { for i in 0..n { a[i + j * lda] = 0.0; } }
            for i in 0..n { a[i + ((i + 1) % n) * lda] = if g.next() & 1 == 1 { -1.0 } else { 1.0 }; }
        }
        26 => for j in 0..n { for i in 0..n { if i != j && i + 1 != j { a[i + j * lda] = 0.0; } } },
        27 => for j in 0..n {
            a[n - 1 + j * lda] = 0.0;
            if n >= 3 { a[1 + j * lda] = a[j * lda]; }
        },
        _ => {}
    }
    a
}

#[test]
fn svd() {
    replay_exact("svd", 1300, |c| {
        let (n, lda, ld, kind) = (c.u("n"), c.u("lda"), c.u("ld"), c.u("kind"));
        let want: i32 = c.p["info"].parse().unwrap();
        let mut g = c.gen();
        let mut a = svd_matrix(&mut g, n, lda, kind);
        let mut s = g.dv(n);
        let mut u = g.dv(ld * n);
        let mut vt = g.dv(ld * n);
        let info = ob::dgesdd_s_small(n, &mut a, lda, &mut s, &mut u, ld, &mut vt, ld);
        assert_eq!(info, want, "{}", &c.line[..c.line.find('|').unwrap()]);
        let mut out = dw(&a);
        out.extend(dw(&s));
        out.extend(dw(&u));
        out.extend(dw(&vt));
        out
    });
}

#[test]
#[should_panic(expected = "n = 26 is above 25")]
fn svd_refuses_above_25() {
    let n = 26;
    let mut g = Gen::seeded(1);
    let mut a = g.dv(n * n);
    let (mut s, mut u, mut vt) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; n * n]);
    ob::dgesdd_s_small(n, &mut a, n, &mut s, &mut u, n, &mut vt, n);
}

#[test]
#[should_panic(expected = "an infinity in A")]
fn svd_refuses_an_infinity() {
    let n = 3;
    let mut a = Gen::seeded(3).dv(n * n);
    a[4] = f64::INFINITY;
    let (mut s, mut u, mut vt) = (vec![0.0; n], vec![0.0; n * n], vec![0.0; n * n]);
    ob::dgesdd_s_small(n, &mut a, n, &mut s, &mut u, n, &mut vt, n);
}

/// The q x q matrix of a case of pinv (`pinv_matrix` of gen_arma156_pinv.cpp).
fn pinv_matrix(g: &mut Gen, q: usize, kind: usize) -> Vec<f64> {
    let mut a = g.dv(q * q);
    let diag = |a: &mut Vec<f64>| for j in 0..q { for i in 0..q { if i != j { a[i + j * q] = 0.0; } } };
    let gram = |a: &mut Vec<f64>, k: usize, p: &[f64]| for j in 0..q {
        for i in 0..q {
            let mut s = 0.0f64;
            for l in 0..k { s += p[i + l * q] * p[j + l * q]; }
            a[i + j * q] = s;
        }
    };
    let qq = q as u64;
    match kind {
        1 | 2 | 3 | 14 => {
            let k = match kind { 3 => (q / 2).max(1), 14 => q, _ => 60 };
            let mut p = g.dv(q * k);
            if kind == 2 { for l in 0..k { p[q - 1 + l * q] = p[l * q]; } }
            if kind == 14 { for l in 0..k { for i in 0..q { p[i + l * q] *= p2(-8 * l as i32); } } }
            gram(&mut a, k, &p);
        }
        4 => { diag(&mut a); for i in 0..q { a[i + i * q] = if i % 3 == 2 { 0.0 } else { a[i + i * q].abs() }; } }
        5 => { diag(&mut a); if q >= 2 { a[q * q - 1] = a[0] * p2(-60); } }
        6 => a.iter_mut().for_each(|v| *v = 0.0),
        7 | 8 => {
            let i = (g.next() % qq) as usize;
            let j = if q > 1 { (i + 1 + (g.next() % (qq - 1)) as usize) % q } else { i };
            a[i + j * q] = if kind == 7 { QNAN } else { f64::INFINITY };
        }
        9 => { diag(&mut a); let i = (g.next() % qq) as usize; a[i + i * q] = QNAN; }
        10 => {
            diag(&mut a);
            let i = (g.next() % qq) as usize;
            a[i + i * q] = f64::NEG_INFINITY;
            if q > 1 { let k = (i + 1) % q; a[k + k * q] = f64::INFINITY; }
        }
        11 => a.iter_mut().for_each(|v| *v *= p2(-1000)),
        12 => a.iter_mut().for_each(|v| *v *= p2(1000)),
        13 => {
            let mut b = g.dv(50 * q);
            for j in 1..q { for i in 0..50 { b[i + j * 50] = b[i] + b[i + j * 50] * p2(-26); } }
            for j in 0..q {
                for i in 0..q {
                    let mut s = 0.0f64;
                    for l in 0..50 { s += b[l + i * 50] * b[l + j * 50]; }
                    a[i + j * q] = s;
                }
            }
        }
        15 => for j in 0..q { for i in j..q { let v = g.rd(); a[i + j * q] = v; a[j + i * q] = v; } },
        _ => {}
    }
    a
}

#[test]
fn pinv() {
    use fast_openblas::v0334::arma156::{pinv, PinvError};
    replay_exact("arma156_pinv", 1150, |c| {
        let (q, kind) = (c.u("q"), c.u("kind"));
        let a = pinv_matrix(&mut c.gen(), q, kind);
        match pinv(q, &a) {
            Ok(p) => { assert_eq!(c.u("ok"), 1, "{}", c.line); dw(&p) }
            Err(e) => { assert_eq!((e, c.u("ok")), (PinvError::SvdFailed, 0), "{}", c.line); Vec::new() }
        }
    });
}

#[test]
fn pinv_refuses_above_25() {
    use fast_openblas::v0334::arma156::{pinv, PinvError};
    let q = 26;
    let mut a = Gen::seeded(2).dv(q * q);
    assert_eq!(pinv(q, &a), Err(PinvError::NotPorted));
    for j in 0..q { for i in 0..q { if i != j { a[i + j * q] = 0.0; } } }
    assert!(pinv(q, &a).is_ok());
}
