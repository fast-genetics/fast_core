// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v039::stemr against LAPACK 3.9.0 as the pinned GEMMA binary holds it,
//! every bit (tests/fixtures/v039_stemr_*.txt, made by
//! validation/openblas/make_key_v039_stemr.sh).
//!
//! A line of a key names the routine and its arguments, gives the seed its inputs are made
//! from (the generators of validation/openblas/gen_v039_stemr.c are repeated here) and then
//! either every word of the output or, after `h:`, a 64-bit hash of them. With
//! `FAST_OPENBLAS_KEY=<directory>` the full keys of that directory are read instead, which
//! names the first word that differs.
use fast_libm::Glibc;
use fast_openblas::v039::stemr as st;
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
}

fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for w in words { for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    h
}

fn key(file: &str) -> String {
    if let Ok(dir) = std::env::var("FAST_OPENBLAS_KEY") {
        let p = std::path::Path::new(&dir).join(format!("v039_stemr_{file}.txt"));
        if let Ok(s) = std::fs::read_to_string(&p) { return s; }
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(format!("v039_stemr_{file}.txt"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

struct Case<'a> { routine: &'a str, p: HashMap<&'a str, &'a str>, line: &'a str }
impl Case<'_> {
    fn u(&self, k: &str) -> usize { self.p.get(k).unwrap_or_else(|| panic!("no {k} in: {}", &self.line[..self.line.len().min(120)])).parse().unwrap() }
    fn i(&self, k: &str) -> i32 { self.u(k) as i32 }
    fn c(&self, k: &str) -> char { self.p[k].chars().next().unwrap() }
    fn gen(&self) -> Gen { Gen::seeded(self.p["seed"].parse().unwrap()) }
}

/// Run every case of a key file through `f`, which returns the output words; at least `min` cases.
fn replay(file: &str, min: usize, mut f: impl FnMut(&Case) -> Vec<u64>) {
    let text = key(file);
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (head, out) = line.split_once('|').expect("a key line has a bar");
        let mut it = head.split_whitespace();
        let routine = it.next().unwrap();
        let p: HashMap<&str, &str> = it.map(|kv| kv.split_once('=').unwrap()).collect();
        let case = Case { routine, p, line };
        let got = f(&case);
        n += 1;
        let out = out.trim();
        let ok = if let Some(h) = out.strip_prefix("h:") {
            let same = hash_ok(h, &got);
            if !same && bad < 6 { eprintln!("{}: the hash of {} words differs", head.trim(), got.len()); }
            same
        } else {
            let want: Vec<u64> = out.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
            if want.len() != got.len() {
                if bad < 6 { eprintln!("{}: {} words, the key has {} (first words {:x?} against {:x?})", head.trim(), got.len(), want.len(), &got[..got.len().min(3)], &want[..want.len().min(3)]); }
                false
            } else if let Some(i) = (0..want.len()).find(|&i| differ(want[i], got[i])) {
                if bad < 6 { eprintln!("{}: word {i} of {} is {:016x}, the original gives {:016x} ({} words differ)", head.trim(), want.len(), got[i], want[i], (0..want.len()).filter(|&i| differ(want[i], got[i])).count()); }
                false
            } else { true }
        };
        if !ok { bad += 1; }
    }
    assert!(n >= min, "{file}: only {n} cases in the key");
    assert!(bad == 0, "{file}: {bad} of {n} cases differ");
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

fn dw(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }
fn iw(x: &[i32]) -> Vec<u64> { x.iter().map(|&v| v as i64 as u64).collect() }
fn n1(x: i32) -> u64 { x as i64 as u64 }
fn pw2(k: i32) -> f64 { let mut x = 1.0f64; let mut k = k; while k > 0 { x *= 2.0; k -= 1; } while k < 0 { x *= 0.5; k += 1; } x }
const NAN: f64 = f64::from_bits(0x7ff8000000000000);
const EPS: f64 = 2.220446049250313e-16;

/// Householder reduction to tridiagonal form, as `tridiag` of the generator.
fn tridiag(a: &mut [f64], n: usize, d: &mut [f64], e: &mut [f64]) {
    let mut v = vec![0.0f64; n];
    let mut p = vec![0.0f64; n];
    for k in 0..n.saturating_sub(1) {
        let mut s = 0.0;
        for i in k + 1..n { s += a[i * n + k] * a[i * n + k]; }
        let x0 = a[(k + 1) * n + k];
        let alpha = if x0 > 0.0 { -s.sqrt() } else { s.sqrt() };
        d[k] = a[k * n + k];
        e[k] = alpha;
        if s == 0.0 { continue; }
        for i in k + 1..n { v[i] = a[i * n + k]; }
        v[k + 1] = x0 - alpha;
        let mut beta = 0.0;
        for i in k + 1..n { beta += v[i] * v[i]; }
        if beta == 0.0 { continue; }
        let c = 2.0 / beta;
        for i in k + 1..n { let mut t = 0.0; for j in k + 1..n { t += a[i * n + j] * v[j]; } p[i] = c * t; }
        let mut kk = 0.0;
        for i in k + 1..n { kk += v[i] * p[i]; }
        kk /= beta;
        for i in k + 1..n { p[i] -= kk * v[i]; }
        for i in k + 1..n { for j in k + 1..n { a[i * n + j] = a[i * n + j] - v[i] * p[j] - p[i] * v[j]; } }
    }
    d[n - 1] = a[(n - 1) * n + (n - 1)];
    e[n - 1] = 0.0;
}

fn grm(g: &mut Gen, a: &mut [f64], n: usize, p: usize) {
    let mut x = vec![0.0f64; n * p];
    for j in 0..p {
        let f = 0.05 + 0.9 * g.ru();
        let mut s = 0.0;
        for i in 0..n {
            let g1 = if g.ru() < f { 1.0 } else { 0.0 };
            let g2 = if g.ru() < f { 1.0 } else { 0.0 };
            let gt = g1 + g2;
            x[i * p + j] = gt;
            s += gt;
        }
        let mean = s / n as f64;
        for i in 0..n { x[i * p + j] -= mean; }
    }
    for i in 0..n { for k in 0..=i {
        let mut s = 0.0;
        for j in 0..p { s += x[i * p + j] * x[k * p + j]; }
        s /= p as f64;
        a[i * n + k] = s; a[k * n + i] = s;
    } }
}

fn lowrank(g: &mut Gen, a: &mut [f64], n: usize, r: usize, shift: f64) {
    let mut u = vec![0.0f64; n];
    a.fill(0.0);
    for i in 0..n { a[i * n + i] = shift; }
    let mut c = 100.0;
    for _ in 0..r {
        for i in 0..n { u[i] = g.ru() - 0.5; }
        for i in 0..n { for k in 0..=i { let s = a[i * n + k] + c * u[i] * u[k]; a[i * n + k] = s; a[k * n + i] = s; } }
        c *= 0.25;
    }
}

/// The tridiagonal matrix of a kind, as `tri` of the generator: `d` and `e` of `n` numbers.
fn tri(g: &mut Gen, kind: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    match kind {
        0 | 9 | 10 => {
            let sc = if kind == 9 { pw2(600) } else if kind == 10 { pw2(-600) } else { 1.0 };
            for i in 0..n { d[i] = g.rd() * sc; }
            for i in 0..n { e[i] = g.rd() * sc; }
        }
        1 => {
            for i in 0..n { d[i] = g.ru(); }
            for i in 0..n { e[i] = g.ru() * 0.25; }
        }
        2 | 3 => {
            let mut x = 1.0;
            for i in 0..n { d[i] = x; x *= 0.6; }
            for i in 0..n.saturating_sub(1) { e[i] = (d[i] * d[i + 1]).sqrt() * 0.3 * g.ru(); }
            if kind == 3 {
                for i in 0..n / 2 { d.swap(i, n - 1 - i); }
                for i in 0..(n - 1) / 2 { e.swap(i, n - 2 - i); }
            }
        }
        4 => for i in 0..n { d[i] = (i as f64 - 0.5 * (n - 1) as f64).abs(); e[i] = 1.0; },
        5 => {
            const G: [i32; 4] = [-10, -26, -40, -52];
            let glue = pw2(G[(g.next() % 4) as usize]);
            for i in 0..n { let r = i % 21; d[i] = (r as f64 - 10.0).abs(); e[i] = if r == 20 { glue } else { 1.0 }; }
        }
        6 => for i in 0..n { d[i] = 2.0; e[i] = 1.0; },
        7 => {
            const G: [i32; 4] = [-20, -30, -45, -60];
            let c = 1.0 + g.ru();
            let t = pw2(G[(g.next() % 4) as usize]);
            for i in 0..n { d[i] = c; e[i] = g.ru() * t; }
        }
        8 => {
            for i in 0..n { d[i] = g.rd(); }
            for i in 0..n { e[i] = g.rd(); if g.next() % 4 == 0 { e[i] = 0.0; } }
        }
        11..=14 => {
            let mut a = vec![0.0f64; n * n];
            match kind {
                11 => grm(g, &mut a, n, 3 * n),
                12 => grm(g, &mut a, n, n / 2 + 1),
                13 => lowrank(g, &mut a, n, 3, 1.0),
                _ => lowrank(g, &mut a, n, 4, 0.0),
            }
            tridiag(&mut a, n, &mut d, &mut e);
        }
        15 => {
            let rep = g.next() % 2 == 1;
            for i in 0..n { d[i] = if rep { (g.next() % 3) as f64 } else { g.rd() }; e[i] = 0.0; }
        }
        16 => for i in 0..n { d[i] = 1.0 + i as f64 * pw2(-50) * (g.next() % 8) as f64; e[i] = g.ru() * pw2(-17); },
        17 => for i in 0..n { d[i] = 1.0 + g.ru(); e[i] = 0.2 * g.ru(); },
        18 => for i in 0..n { d[i] = -(1.0 + g.ru()); e[i] = 0.2 * (g.ru() - 0.5); },
        19 => for i in 0..n { d[i] = (g.next() % 3) as f64; e[i] = (g.next() % 2) as f64; },
        20 => {}
        21 => for i in 0..n {
            let w = i % 3;
            d[i] = if w == 0 { 1.0 + pw2(-30) * g.ru() } else if w == 1 { pw2(-45) * g.ru() } else { 50.0 * g.ru() };
            e[i] = pw2(-12) * g.ru();
        },
        _ => for i in 0..n {
            let zero = i > n / 3 && i < n / 2;
            d[i] = if zero { 0.0 } else { 2.0 * pw2(-8) };
            e[i] = if zero { 0.0 } else { pw2(-8) };
        },
    }
    if n > 0 { e[n - 1] = 0.0; }
    (d, e)
}

#[test]
fn constants() {
    let (mut nlam, mut nlog) = (0, 0);
    for line in key("consts").lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let (head, out) = line.split_once('|').unwrap();
        let want = u64::from_str_radix(out.trim(), 16).unwrap();
        let f: Vec<&str> = head.split_whitespace().collect();
        match f[0] {
            "dlamch" => {
                nlam += 1;
                let got = match f[1] {
                    "c=E" => st::EPS_E, "c=P" => st::EPS, "c=S" | "c=U" => st::SAFMIN, "c=O" => f64::MAX,
                    "c=B" => 2.0, "c=N" => 53.0, "c=R" => 1.0, "c=M" => -1021.0, "c=L" => 1024.0,
                    o => panic!("{o}"),
                };
                assert_eq!(got.to_bits(), want, "{head}");
            }
            // ILAENV(10) and ILAENV(11): the arithmetic is IEEE, which dlasq2 is called with
            "ilaenv" => assert_eq!(want, 1, "{head}"),
            "log" => {
                nlog += 1;
                let x = match f[1] {
                    "kind=int" => f[2].strip_prefix("n=").unwrap().parse::<f64>().unwrap(),
                    _ => f64::from_bits(u64::from_str_radix(f[2].strip_prefix("x=").unwrap(), 16).unwrap()),
                };
                assert_eq!(x.glibc_ln().to_bits(), want, "{head}");
            }
            o => panic!("{o}"),
        }
    }
    assert!(nlam == 10 && nlog >= 2000);
    // LOG(TWO), which the compiler folded
    assert_eq!(std::f64::consts::LN_2.to_bits(), 2.0f64.glibc_ln().to_bits());
}

#[test]
fn dlasrt() {
    replay("dlasrt", 300, |c| {
        let (mut g, n, v) = (c.gen(), c.u("n"), c.u("variant"));
        let mut x: Vec<f64> = (0..n).map(|_| if v < 2 { g.rd() } else { (g.next() % 7) as i64 as f64 - 3.0 }).collect();
        st::dlasrt(c.c("id") as u8, n as i32, &mut x);
        dw(&x)
    });
}

#[test]
fn dlae2_and_dlaev2() {
    replay("dlae2", 1400, |c| {
        let (mut g, v) = (c.gen(), c.u("variant"));
        let (mut a, mut b, mut cc) = (g.rd(), g.rd(), g.rd());
        match v {
            1 => b = 0.0, 2 => cc = a, 3 => cc = -a, 4 => { a = 0.0; cc = 0.0; } 5 => b *= pw2(-60),
            6 => { a *= pw2(500); cc *= pw2(500); } 7 => { b *= pw2(-600); a *= pw2(-600); cc *= pw2(-600); }
            8 => { a = 0.0; b = 0.0; cc = 0.0; } 9 => { cc = a; b *= pw2(-30); } 10 => a = 0.0, 11 => cc = a + b + b, _ => {}
        }
        if c.routine == "dlae2" { let (r1, r2) = st::dlae2(a, b, cc); dw(&[r1, r2]) }
        else { let (r1, r2, cs, sn) = st::dlaev2(a, b, cc); dw(&[r1, r2, cs, sn]) }
    });
}

#[test]
fn dlapy2() {
    replay("dlapy2", 320, |c| {
        let (mut g, v) = (c.gen(), c.u("variant"));
        let (mut x, mut y) = (g.rd(), g.rd());
        match v { 1 => y = 0.0, 2 => x = 0.0, 3 => y = 1.0, 4 => x *= pw2(600), 5 => { x *= pw2(-700); y *= pw2(-700); } 6 => x = NAN, 7 => y = f64::INFINITY, _ => {} }
        dw(&[st::dlapy2(x, y)])
    });
}

#[test]
fn dlanst() {
    replay("dlanst", 200, |c| {
        let (mut g, n) = (c.gen(), c.u("n"));
        let (mut d, e) = tri(&mut g, c.u("kind"), n);
        if c.u("nan") == 1 && n > 2 { d[n / 2] = NAN; }
        dw(&[st::dlanst_m(n as i32, &d, &e)])
    });
}

#[test]
fn dlarnv() {
    replay("dlarnv", 400, |c| {
        let (mut g, n, v) = (c.gen(), c.u("n"), c.u("variant"));
        let mut is = [1i32, 1, 1, 1];
        if v == 2 { is = [(g.next() % 4096) as i32, (g.next() % 4096) as i32, (g.next() % 4096) as i32, (g.next() % 2048) as i32 * 2 + 1]; }
        let mut x = vec![0.0f64; n];
        st::dlarnv(c.i("idist"), &mut is, n as i32, &mut x);
        let mut o = iw(&is); o.extend(dw(&x)); o
    });
}

#[test]
fn dlasq2() {
    replay("dlasq2", 600, |c| {
        let (mut g, n, v) = (c.gen(), c.u("n"), c.u("variant"));
        let mut z = vec![0.0f64; 4 * n + 8];
        for i in 0..2 * n - 1 {
            let mut x = g.rd().abs();
            match v {
                1 => x = g.ru(),
                2 => if i % 2 == 1 { x *= pw2(-40) },
                3 => x = if i % 2 == 1 { x * pw2(-110) } else { 1.0 + g.ru() * pw2(-20) },
                4 => if i % 2 == 1 && g.next() % 5 == 0 { x = 0.0 },
                5 => if i % 2 == 1 { x = 0.0 },
                6 => x = x * pw2(-300) * (if (i / 2) % 7 == 3 { pw2(-200) } else { 1.0 }),
                7 => if i % 2 == 0 && g.next() % 6 == 0 { x = 0.0 },
                8 => x = (g.next() % 3) as f64,
                _ => {}
            }
            z[i] = x;
        }
        let info = st::dlasq2(n as i32, &mut z, true);
        let mut o = vec![n1(info)];
        if info == 0 { o.extend(dw(&z[..n])); if n > 2 { o.extend(dw(&z[2 * n..2 * n + 5])); } } else { o.extend(dw(&z[..2 * n])); }
        o
    });
}

/// The state after dlarre, as `Rep` of the generator.
struct Rep { n: usize, info: i32, nsplit: i32, m: i32, vl: f64, vu: f64, pivmin: f64, d: Vec<f64>, e: Vec<f64>, e2: Vec<f64>, w: Vec<f64>, werr: Vec<f64>, wgap: Vec<f64>, gers: Vec<f64>, isplit: Vec<i32>, iblock: Vec<i32>, indexw: Vec<i32> }
fn rep_make(g: &mut Gen, kind: usize, n: usize, neg: bool) -> Rep {
    let (d, e) = tri(g, kind, n);
    let mut q = Rep { n, info: 0, nsplit: 0, m: 0, vl: 0.0, vu: 0.0, pivmin: 0.0, d, e, e2: vec![0.0; n], w: vec![0.0; n], werr: vec![0.0; n], wgap: vec![0.0; n], gers: vec![0.0; 2 * n], isplit: vec![0; n], iblock: vec![0; n], indexw: vec![0; n] };
    for i in 0..n - 1 { q.e2[i] = q.e[i] * q.e[i]; }
    let mut work = vec![0.0f64; 12 * n];
    q.info = st::dlarre_all(n as i32, &mut q.vl, &mut q.vu, &mut q.d, &mut q.e, &mut q.e2, if neg { -EPS } else { EPS }, &mut q.nsplit, &mut q.isplit, &mut q.m, &mut q.w, &mut q.werr, &mut q.wgap, &mut q.iblock, &mut q.indexw, &mut q.gers, &mut q.pivmin, &mut work);
    q
}

#[test]
fn dlarre() {
    replay("dlarre", 1000, |c| {
        let mut g = c.gen();
        let q = rep_make(&mut g, c.u("kind"), c.u("n"), c.u("neg") == 1);
        let (n, m) = (q.n, q.m as usize);
        let mut o = vec![n1(q.info)];
        if q.info == 0 {
            o.extend([n1(q.nsplit), n1(q.m), q.vl.to_bits(), q.vu.to_bits(), q.pivmin.to_bits()]);
            o.extend(iw(&q.isplit[..q.nsplit as usize])); o.extend(dw(&q.w[..m])); o.extend(dw(&q.werr[..m])); o.extend(dw(&q.wgap[..m]));
            o.extend(iw(&q.iblock[..m])); o.extend(iw(&q.indexw[..m])); o.extend(dw(&q.gers)); o.extend(dw(&q.d)); o.extend(dw(&q.e)); o.extend(dw(&q.e2[..n - 1]));
        }
        o
    });
}

#[test]
fn dlarrv() {
    replay("dlarrv", 700, |c| {
        let mut g = c.gen();
        let mut q = rep_make(&mut g, c.u("kind"), c.u("n"), c.u("neg") == 1);
        assert_eq!(q.info, 0);
        let (n, m) = (q.n, q.m as usize);
        let (mut rtol1, mut rtol2) = (EPS.sqrt(), EPS.sqrt() * 5.0e-3);
        let mut z = vec![0.0f64; n * n];
        let mut isuppz = vec![0i32; 2 * n];
        let info = st::dlarrv(n as i32, q.vl, q.vu, &mut q.d, &mut q.e, q.pivmin, &q.isplit, q.m, 1, q.m, 1.0e-3, &mut rtol1, &mut rtol2, &mut q.w, &mut q.werr, &mut q.wgap, &q.iblock, &q.indexw, &q.gers, &mut z, n as i32, &mut isuppz);
        let mut o = vec![n1(info)];
        if info == 0 { o.extend(dw(&q.w[..m])); o.extend(dw(&q.werr[..m])); o.extend(dw(&q.wgap[..m])); o.extend(iw(&isuppz[..2 * m])); o.extend(dw(&z[..n * m])); o.extend(dw(&q.d)); o.extend(dw(&q.e)); }
        o
    });
}

/// The first block of a representation with its LD, LLD and spectral diameter.
fn first_block(q: &Rep) -> (usize, Vec<f64>, Vec<f64>, f64) {
    let inn = q.isplit[0] as usize;
    let (mut ld, mut lld) = (vec![0.0f64; inn], vec![0.0f64; inn]);
    for i in 0..inn - 1 { ld[i] = q.d[i] * q.e[i]; lld[i] = ld[i] * q.e[i]; }
    let (mut gl, mut gu) = (q.gers[0], q.gers[1]);
    for i in 1..inn { if q.gers[2 * i] < gl { gl = q.gers[2 * i]; } if q.gers[2 * i + 1] > gu { gu = q.gers[2 * i + 1]; } }
    (inn, ld, lld, gu - gl)
}

#[test]
fn dlarrb() {
    replay("dlarrb", 800, |c| {
        let mut g = c.gen();
        let q = rep_make(&mut g, c.u("kind"), c.u("n"), c.u("neg") == 1);
        let (inn, _ld, lld, spdiam) = first_block(&q);
        let v = c.u("variant");
        let (mut ww, mut we, mut wg) = (q.w[..inn].to_vec(), q.werr[..inn].to_vec(), q.wgap[..inn].to_vec());
        if v == 1 { for i in 0..inn { we[i] = ww[i].abs() * pw2(-12) + pw2(-40) * spdiam; } }
        for x in we.iter_mut() { if *x == 0.0 { *x = q.pivmin; } }
        let rtol1 = [pw2(-26), pw2(-20), 0.0][v];
        let rtol2 = [pw2(-34), pw2(-30), pw2(-51)][v];
        let (ifirst, ilast) = if v == 2 { (1 + inn / 3, inn - inn / 4) } else { (1, inn) };
        let twist = if v == 1 { 1 + inn / 2 } else { inn };
        let mut work = vec![0.0f64; 2 * inn];
        let mut iwork = vec![0i32; 2 * inn];
        st::dlarrb(inn as i32, &q.d, &lld, ifirst as i32, ilast as i32, rtol1, rtol2, 0, &mut ww, &mut wg, &mut we, &mut work, &mut iwork, q.pivmin, spdiam, twist as i32);
        let mut o = dw(&ww); o.extend(dw(&we)); o.extend(dw(&wg)); o
    });
}

#[test]
fn dlarrf() {
    replay("dlarrf", 800, |c| {
        let mut g = c.gen();
        let q = rep_make(&mut g, c.u("kind"), c.u("n"), c.u("neg") == 1);
        let (inn, ld, _lld, spdiam) = first_block(&q);
        let v = c.u("variant");
        let clstrt = if v == 0 { 1 } else { 1 + inn / 3 };
        let clend = (if v == 0 { inn } else if v == 1 { clstrt + 1 } else { clstrt + inn / 4 + 1 }).min(inn);
        let (mut dplus, mut lplus, mut work, mut sigma) = (vec![0.0f64; inn], vec![0.0f64; inn], vec![0.0f64; 2 * inn], 0.0);
        let clgapl = if clstrt == 1 { spdiam * pw2(-10) } else { q.wgap[clstrt - 2] };
        let clgapr = q.wgap[clend - 1];
        let info = st::dlarrf(inn as i32, &q.d, &q.e, &ld, clstrt as i32, clend as i32, &q.w, &q.wgap, &q.werr, spdiam, clgapl, clgapr, q.pivmin, &mut sigma, &mut dplus, &mut lplus, &mut work);
        let mut o = vec![n1(info)];
        if info == 0 { o.push(sigma.to_bits()); o.extend(dw(&dplus)); o.extend(dw(&lplus[..inn - 1])); }
        o
    });
}

#[test]
fn dlar1v() {
    replay("dlar1v", 1100, |c| {
        let mut g = c.gen();
        let q = rep_make(&mut g, c.u("kind"), c.u("n"), c.u("neg") == 1);
        let (inn, ld, lld, spdiam) = first_block(&q);
        let v = c.u("variant");
        let mut r = if v == 2 { 1 + inn as i32 / 2 } else { 0 };
        let kk = [0, inn - 1, inn / 2, inn / 2][v];
        let mut lambda = q.w[kk];
        let gaptol = if v == 1 { q.wgap[kk] * pw2(-52) } else if v == 3 { pw2(-30) * spdiam } else { 0.0 };
        if v == 3 { lambda += q.werr[kk] * 3.0; }
        let (mut z, mut work, mut isz) = (vec![0.0f64; inn], vec![0.0f64; 4 * inn], [0i32; 2]);
        let t = st::dlar1v(inn as i32, 1, inn as i32, lambda, &q.d, &q.e, &ld, &lld, q.pivmin, gaptol, &mut z, v != 3, &mut r, &mut isz, &mut work);
        let mut o = vec![n1(t.negcnt), n1(r), n1(isz[0]), n1(isz[1]), t.ztz.to_bits(), t.mingma.to_bits(), t.nrminv.to_bits(), t.resid.to_bits(), t.rqcorr.to_bits()];
        o.extend(dw(&z)); o
    });
}

/// A matrix of the leaf cases with its Gerschgorin bounds and pivot threshold.
struct Leaf { n: usize, d: Vec<f64>, e: Vec<f64>, e2: Vec<f64>, gl: f64, gu: f64, pivmin: f64 }
fn leaf(g: &mut Gen, c: &Case) -> Leaf {
    let n = c.u("n");
    let (d, e) = tri(g, c.u("kind"), n);
    let mut e2 = vec![0.0f64; n];
    for i in 0..n - 1 { e2[i] = e[i] * e[i]; }
    let (mut gl, mut gu, mut emax, mut eold) = (d[0], d[0], 0.0f64, 0.0f64);
    for i in 0..n {
        let ea = e[i].abs();
        let t = ea + eold;
        if ea > emax { emax = ea; }
        if d[i] - t < gl { gl = d[i] - t; }
        if d[i] + t > gu { gu = d[i] + t; }
        eold = ea;
    }
    let pivmin = 2.2250738585072014e-308 * (if emax * emax > 1.0 { emax * emax } else { 1.0 });
    Leaf { n, d, e, e2, gl, gu, pivmin }
}

#[test]
fn dlarrk() {
    replay("dlarrk", 1000, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let v = c.u("variant");
        let iwv = [1, q.n, 1 + q.n / 2][v];
        let (w, werr, info) = st::dlarrk(q.n as i32, iwv as i32, q.gl, q.gu, &q.d, &q.e2, q.pivmin, if v == 2 { 4.0 * EPS } else { EPS.sqrt() });
        vec![n1(info), w.to_bits(), werr.to_bits()]
    });
}

#[test]
fn dlarrc() {
    replay("dlarrc", 700, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let v = c.u("variant") == 1;
        let vl = q.gl + (q.gu - q.gl) * (if v { 0.25 } else { 0.4 });
        let vu = q.gu - (q.gu - q.gl) * (if v { 0.25 } else { 0.1 });
        let (a, b, cc) = st::dlarrc_t(q.n as i32, vl, vu, &q.d, &q.e);
        vec![n1(a), n1(b), n1(cc)]
    });
}

#[test]
fn dlarra() {
    replay("dlarra", 1400, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let spl = [EPS, -EPS, pw2(-10), -pw2(-12)][c.u("variant")];
        let (mut ee, mut ee2, mut isplit, mut nsplit) = (q.e.clone(), q.e2.clone(), vec![0i32; q.n], 0);
        st::dlarra(q.n as i32, &q.d, &mut ee, &mut ee2, spl, q.gu - q.gl, &mut nsplit, &mut isplit);
        let mut o = vec![n1(nsplit)]; o.extend(iw(&isplit[..nsplit as usize])); o.extend(dw(&ee[..q.n - 1])); o.extend(dw(&ee2[..q.n - 1])); o
    });
}

#[test]
fn dlarrr() {
    replay("dlarrr", 350, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        vec![n1(st::dlarrr(q.n as i32, &q.d, &q.e))]
    });
}

#[test]
fn dlaneg() {
    replay("dlaneg", 2000, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let (n, v) = (q.n, c.u("variant"));
        let mut dd = q.d.clone();
        g = Gen(0x1234567u64.wrapping_add(7919u64.wrapping_mul(c.u("seed") as u64)).wrapping_add(1000003 * (v as u64 + 1)));
        let mut ll: Vec<f64> = (0..n).map(|i| q.d[i] * q.e[i] * q.e[i]).collect();
        let sigma = if v % 2 == 1 { q.gl + (q.gu - q.gl) * g.ru() } else { q.d[(g.next() % n as u64) as usize] };
        if v >= 2 { for i in 0..n { let u = g.next() % 23; if u == 0 { dd[i] = sigma; } if u == 1 && v >= 4 { ll[i] = 0.0; } if u == 2 && v == 5 { dd[i] = f64::INFINITY; } } }
        let r = if v == 0 { n } else if v == 1 { 1 } else { 1 + (g.next() % n as u64) as usize };
        vec![n1(st::dlaneg(n as i32, &dd, &ll, sigma, q.pivmin, r as i32))]
    });
}

#[test]
fn dlarrj() {
    replay("dlarrj", 700, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let (n, v) = (q.n, c.u("variant") == 1);
        let (mut ww, mut ee) = (q.d.clone(), q.e.clone());
        assert_eq!(st::dsterf(n, &mut ww, &mut ee), 0);
        let spdiam = q.gu - q.gl;
        let mut we: Vec<f64> = ww.iter().map(|w| w.abs() * pw2(-30) + spdiam * pw2(-44) + q.pivmin).collect();
        let (ifirst, ilast) = if v { (1 + n / 4, n - n / 5) } else { (1, n) };
        let offset = if v { ifirst - 1 } else { 0 };
        let (mut work, mut iwork) = (vec![0.0f64; 2 * n], vec![0i32; 2 * n]);
        st::dlarrj(n as i32, &q.d, &q.e2, ifirst as i32, ilast as i32, 4.0 * EPS, offset as i32, &mut ww[offset..], &mut we[offset..], &mut work, &mut iwork, q.pivmin, spdiam);
        let mut o = dw(&ww); o.extend(dw(&we)); o
    });
}

fn stemr_cases(file: &str, wantz: bool, min: usize) {
    let mut failed: Vec<String> = Vec::new();
    replay(file, min, |c| {
        let (mut g, n) = (c.gen(), c.u("n"));
        let (mut d, mut e) = tri(&mut g, c.u("kind"), n);
        let mut w = vec![0.0f64; n];
        let mut z = vec![0.0f64; if wantz { n * n } else { 1 }];
        let mut isuppz = vec![0i32; 2 * n + 2];
        let r = st::dstemr(wantz, n, &mut d, &mut e, &mut w, &mut z, n, &mut isuppz, c.u("tryrac") == 1);
        let m = r.m as usize;
        let mut o = vec![n1(r.info), n1(r.m), r.tryrac as u64];
        if r.info == 0 {
            o.extend(dw(&w[..m]));
            if wantz { o.extend(iw(&isuppz[..2 * m])); o.extend(dw(&z[..n * m])); }
            o.extend(dw(&d)); o.extend(dw(&e));
        } else { failed.push(c.line[..c.line.find('|').unwrap()].to_string()); }
        o
    });
    for f in failed { eprintln!("INFO is not 0: {f}"); }
}

#[test]
fn dstemr_with_vectors() { stemr_cases("dstemr_v", true, 2500); }

#[test]
fn dstemr_values_only() { stemr_cases("dstemr_n", false, 2500); }

#[test]
fn dsterf() {
    replay("dsterf", 1300, |c| {
        let (mut g, n) = (c.gen(), c.u("n"));
        let (mut d, mut e) = tri(&mut g, c.u("kind"), n);
        let info = st::dsterf(n, &mut d, &mut e);
        let mut o = vec![n1(info)]; o.extend(dw(&d)); o.extend(dw(&e[..n - 1])); o
    });
}

#[test]
fn idamax() {
    replay("idamax", 400, |c| {
        let (mut g, n, v) = (c.gen(), c.u("n"), c.u("variant"));
        let x: Vec<f64> = (0..n).map(|i| if v < 2 { g.rd() } else if v < 4 { (g.next() % 5) as i64 as f64 - 2.0 } else { (if i % 2 == 1 { -3.0 } else { 3.0 }) * (g.next() % 2) as f64 }).collect();
        vec![n1(st::idamax(n, &x))]
    });
}

#[test]
fn dlagtf_and_dlagts() {
    replay("dlagtf", 2000, |c| {
        let (mut g, n, v) = (c.gen(), c.u("n"), c.u("variant"));
        let (d, e) = tri(&mut g, c.u("kind"), n);
        let (mut aa, mut b) = (d.clone(), e.clone());
        let mut cc: Vec<f64> = (0..n).map(|i| if v == 3 { g.rd() } else { e[i] }).collect();
        let lambda = match v { 0 => d[(g.next() % n as u64) as usize], 1 => g.rd(), 2 => 0.0, _ => d[0] };
        let y0: Vec<f64> = (0..n).map(|_| g.rd()).collect();
        let (mut dd, mut inn) = (vec![0.0f64; n], vec![0i32; n]);
        st::dlagtf(n as i32, &mut aa, lambda, &mut b, &mut cc, 0.0, &mut dd, &mut inn);
        if c.routine == "dlagtf" {
            let mut o = dw(&aa); o.extend(dw(&b[..n - 1])); o.extend(dw(&cc[..n - 1])); o.extend(dw(&dd[..n.saturating_sub(2)])); o.extend(iw(&inn)); o
        } else {
            let job = [-1, 1, -2, 2][c.u("job")];
            let (mut y, mut t) = (y0, 0.0);
            let info = st::dlagts(job, n as i32, &aa, &b, &cc, &dd, &inn, &mut y, &mut t);
            let mut o = vec![n1(info), t.to_bits()];
            if info == 0 { o.extend(dw(&y)); }
            o
        }
    });
}

#[test]
fn dlaebz() {
    replay("dlaebz", 1500, |c| {
        let mut g = c.gen();
        let q = leaf(&mut g, c);
        let (n, v) = (q.n, c.u("variant"));
        let gl = q.gl - pw2(-40) * q.gl.abs() - q.pivmin;
        let gu = q.gu + pw2(-40) * q.gu.abs() + q.pivmin;
        let abstol = match v % 3 { 0 => 1.0e-7, 1 => 0.0, _ => pw2(-30) * (gu - gl) };
        let reltol = 2.0 * EPS;
        let mut mout = 0;
        if v != 5 {
            let nbmin = if v >= 3 { 1 } else { 0 };
            let (mut ab, mut cc, mut work, mut nab, mut iwork, mut idum) = (vec![0.0f64; 2 * n], vec![0.0f64; n], vec![0.0f64; n], vec![0i32; 2 * n], vec![0i32; n], [0i32; 1]);
            ab[0] = gl; ab[n] = gu;
            let info = st::dlaebz(1, 0, n as i32, n as i32, 1, nbmin, abstol, reltol, q.pivmin, &q.d, &q.e2, &mut idum, &mut ab, &mut cc, &mut mout, &mut nab, &mut work, &mut iwork);
            if c.u("ijob") == 1 { return vec![n1(info), n1(mout), n1(nab[0]), n1(nab[n])]; }
            let info = st::dlaebz(2, if v == 2 { 6 } else { 80 }, n as i32, n as i32, 1, nbmin, abstol, reltol, q.pivmin, &q.d, &q.e2, &mut idum, &mut ab, &mut cc, &mut mout, &mut nab, &mut work, &mut iwork);
            let mut o = vec![n1(info), n1(mout)];
            let mo = mout as usize;
            if info <= n as i32 { o.extend(dw(&ab[..mo])); o.extend(dw(&ab[n..n + mo])); o.extend(iw(&nab[..mo])); o.extend(iw(&nab[n..n + mo])); }
            o
        } else {
            let nbmin = (c.u("seed") % 2) as i32;
            let (mut nval, mut nab, mut iwork) = ([(n / 3) as i32, (n - 1 - n / 4) as i32], [-1, -1, n as i32 + 1, n as i32 + 1], [0i32; 2]);
            let (mut ab, mut cc, mut work) = ([gl, gl, gu, gu], [gl, gu], [0.0f64; 2]);
            let info = st::dlaebz(3, 70, n as i32, 2, 2, nbmin, abstol, reltol, q.pivmin, &q.d, &q.e2, &mut nval, &mut ab, &mut cc, &mut mout, &mut nab, &mut work, &mut iwork);
            let mut o = vec![n1(info), n1(mout)]; o.extend(dw(&ab)); o.extend(iw(&nab)); o.extend(iw(&nval)); o.extend(dw(&cc)); o
        }
    });
}

/// dstebz on the matrix of a case, as `k_stebz` of the generator.
#[allow(clippy::type_complexity)]
fn stebz_case(c: &Case) -> (usize, Vec<f64>, Vec<f64>, st::Stebz, Vec<f64>, Vec<i32>, Vec<i32>) {
    let (mut g, n, k, v) = (c.gen(), c.u("n"), c.u("kind"), c.u("variant"));
    let (d, e) = tri(&mut g, k, n);
    let abstol = match v { 0 => 1.0e-7 * (if k == 9 { pw2(600) } else if k == 10 { pw2(-600) } else { 1.0 }), 1 => 0.0, _ => pw2(-80) };
    let (mut w, mut iblock, mut isplit) = (vec![0.0f64; n], vec![0i32; n], vec![0i32; n]);
    let r = st::dstebz(n, abstol, &d, &e, &mut w, &mut iblock, &mut isplit);
    (n, d, e, r, w, iblock, isplit)
}

#[test]
fn dstebz() {
    replay("dstebz", 2000, |c| {
        let (_n, _d, _e, r, w, iblock, isplit) = stebz_case(c);
        let mut o = vec![n1(r.info), n1(r.m), n1(r.nsplit)];
        o.extend(dw(&w[..r.m as usize])); o.extend(iw(&iblock[..r.m as usize])); o.extend(iw(&isplit[..r.nsplit as usize])); o
    });
}

#[test]
fn dstein() {
    replay("dstein", 1900, |c| {
        let (n, d, e, r, w, iblock, isplit) = stebz_case(c);
        assert_eq!(r.info, 0);
        let m = r.m as usize;
        let (mut z, mut ifail) = (vec![0.0f64; n * m], vec![0i32; n]);
        let info = st::dstein(n, &d, &e, m, &w, &iblock, &isplit, &mut z, n, &mut ifail);
        let mut o = vec![n1(info)]; o.extend(iw(&ifail[..m])); o.extend(dw(&z)); o
    });
}
