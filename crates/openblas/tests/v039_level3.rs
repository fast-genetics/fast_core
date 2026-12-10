// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_openblas::v039::level3 against OpenBLAS 0.3.9 as the pinned GEMMA binary holds it,
//! every bit (tests/fixtures/v039_*.txt of these routines, made by
//! validation/openblas/make_key_v039.sh from validation/openblas/gen_v039_level3.c).
//!
//! The keys are read as in tests/v039.rs: a line names the routine and its arguments, gives
//! the seed its inputs are made from and then every word of the output or, after `h:`, a
//! 64-bit hash of them. With `FAST_OPENBLAS_KEY=<directory>` the full keys of that directory
//! are read instead, which names the first word that differs.
use fast_openblas::v039 as ob;
use fast_openblas::v039::level3 as l3;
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


/// The triangular matrix of the generator: the diagonal pushed away from zero, and with
/// `small` everything else divided by 64 n.
fn tri(a: &mut [f64], n: usize, lda: usize, small: bool) {
    for j in 0..n {
        for i in 0..n {
            let p = &mut a[i + j * lda];
            if i == j { let d = *p; *p = (if d < 0.0 { -1.0 } else { 1.0 }) * (4.0 + d.abs()); } else if small { *p /= 64.0 * n as f64; }
        }
    }
}

/// The inputs of a dtrsm or dtrmm case: (uplo, trans, diag, m, n, alpha, A, lda, B, ldb).
#[allow(clippy::type_complexity)]
fn tr3_case(c: &Case, right: bool, solve: bool) -> (u8, u8, u8, usize, usize, f64, Vec<f64>, usize, Vec<f64>, usize) {
    let (m, n, lda, ldb, v) = (c.u("m"), c.u("n"), c.u("lda"), c.u("ldb"), c.u("variant"));
    let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
    let na = if right { n } else { m };
    let mut g = c.gen();
    let (mut a, b) = (g.dv(lda * na), g.dv(ldb * n));
    let mut al = match v { 0 => 1.0, 1 => -1.0, _ => g.rd() };
    if c.u("zero") == 1 { al = 0.0; }
    if solve { tri(&mut a, na, lda, di == b'U' || na > 40); }
    (ul, tr, di, m, n, al, a, lda, b, ldb)
}

#[test]
fn dtrsm_right() {
    replay("dtrsmr", 3000, |c| {
        let (ul, tr, di, m, n, al, a, lda, mut b, ldb) = tr3_case(c, true, true);
        l3::dtrsm_right(ul, tr, di, m, n, al, &a, lda, &mut b, ldb);
        dw(&b)
    });
}

#[test]
fn dtrsm_left() {
    replay("dtrsml", 3000, |c| {
        let (ul, tr, di, m, n, al, a, lda, mut b, ldb) = tr3_case(c, false, true);
        ob::dtrsm_left(ul, tr, di, m, n, al, &a, lda, &mut b, ldb);
        dw(&b)
    });
}

#[test]
fn dtrmm_left() {
    replay("dtrmml", 3000, |c| {
        let (ul, tr, di, m, n, al, a, lda, mut b, ldb) = tr3_case(c, false, false);
        l3::dtrmm_left(ul, tr, di, m, n, al, &a, lda, &mut b, ldb);
        dw(&b)
    });
}

#[test]
fn dsyrk() {
    replay("dsyrk", 1500, |c| {
        let (n, k, lda, ldc, v) = (c.u("n"), c.u("k"), c.u("lda"), c.u("ldc"), c.u("variant"));
        let (ul, tr) = (c.c("uplo") as u8, c.c("trans") as u8);
        let ac = if tr == b'T' { n } else { k };
        let mut g = c.gen();
        let (a, mut cc) = (g.dv(lda * ac), g.dv(ldc * n));
        let mut al = match v { 0 => -1.0, 3 => 1.0, _ => g.rd() };
        let be = match v { 0 => 1.0, 1 => 0.0, _ => g.rd() };
        if c.u("zero") == 1 { al = 0.0; }
        l3::dsyrk(ul, tr, n, k, al, &a, lda, be, &mut cc, ldc);
        dw(&cc)
    });
}

/// What the calls of the kernel come to, as the documentation of `dsyrk` says: one fused
/// accumulator per element and chunk, except in the last column of an upper triangle of odd
/// order, down to its last whole four of rows.
#[test]
fn dsyrk_is_one_accumulator_per_element_but_for_one_column() {
    let mut g = Gen::seeded(4242);
    for (n, k) in [(1usize, 3usize), (5, 9), (33, 17), (65, 300), (100, 520), (523, 20), (1057, 9)] {
        for upper in [false, true] {
            let (a, c0) = (g.dv(n * k), g.dv(n * n));
            let (al, be) = (g.rd(), g.rd());
            let mut got = c0.clone();
            l3::dsyrk(if upper { b'U' } else { b'L' }, b'N', n, k, al, &a, n, be, &mut got, n);
            let mut want = c0;
            for j in 0..n {
                let (i0, i1) = if upper { (0, j + 1) } else { (j, n) };
                for i in i0..i1 { want[i + j * n] *= be; }
            }
            let mut ls = 0;
            while ls < k {
                let mut len = k - ls;
                if len >= 512 { len = 256; } else if len > 256 { len = (len + 1) / 2; }
                for j in 0..n {
                    let (i0, i1) = if upper { (0, j + 1) } else { (j, n) };
                    for i in i0..i1 {
                        let t = |l: usize| (a[i + (ls + l) * n], a[j + (ls + l) * n]);
                        let total = if upper && n % 2 == 1 && j == n - 1 && i < (n & !3) {
                            let mut acc = [0.0f64; 4];
                            for l in 0..len & !7 { let (p, q) = t(l); acc[l & 3] = p.mul_add(q, acc[l & 3]); }
                            for l in len & !7..len { let (p, q) = t(l); acc[0] = p.mul_add(q, acc[0]); }
                            (acc[0] + acc[1]) + (acc[2] + acc[3])
                        } else {
                            let mut acc = 0.0f64;
                            for l in 0..len { let (p, q) = t(l); acc = p.mul_add(q, acc); }
                            acc
                        };
                        want[i + j * n] += al * total;
                    }
                }
                ls += len;
            }
            assert_eq!(dw(&got), dw(&want), "n = {n}, k = {k}, upper = {upper}");
        }
    }
}

#[test]
fn dsyr() {
    replay("dsyr", 200, |c| {
        let (n, ix, lda, v) = (c.u("n"), c.u("incx"), c.u("lda"), c.u("variant"));
        let mut g = c.gen();
        let (mut a, mut x) = (g.dv(lda * n), g.dv(n * ix));
        let al = match v { 0 => -1.0, 1 => 1.0, _ => g.rd() };
        if n > 2 && v == 1 { x[0] = 0.0; x[(n - 1) * ix] = -0.0; }
        l3::dsyr(c.c("uplo") as u8, n, al, &x, ix, &mut a, lda);
        dw(&a)
    });
}

#[test]
fn dsyr2_both_triangles_with_steps() {
    replay("dsyr2x", 300, |c| {
        let (n, ix, iy, lda, v) = (c.u("n"), c.u("incx"), c.u("incy"), c.u("lda"), c.u("variant"));
        let mut g = c.gen();
        let (mut a, x, y) = (g.dv(lda * n), g.dv(n * ix), g.dv(n * iy));
        let al = match v { 0 => -1.0, 1 => 1.0, _ => g.rd() };
        l3::dsyr2(c.c("uplo") as u8, n, al, &x, ix, &y, iy, &mut a, lda);
        dw(&a)
    });
}

/// With the lower triangle and steps of 1, `dsyr2` is the parent module's `dsyr2_lower`.
#[test]
fn dsyr2_lower_is_the_same_function() {
    let mut g = Gen::seeded(99);
    for n in [1usize, 5, 16, 17, 40] {
        let (a, x, y) = (g.dv(n * n), g.dv(n), g.dv(n));
        let al = g.rd();
        let (mut p, mut q) = (a.clone(), a);
        ob::dsyr2_lower(n, al, &x, &y, &mut p, n);
        l3::dsyr2(b'L', n, al, &x, 1, &y, 1, &mut q, n);
        assert_eq!(dw(&p), dw(&q));
    }
}

#[test]
fn dtrsv() {
    replay("dtrsv", 600, |c| {
        let (n, lda, ix) = (c.u("n"), c.u("lda"), c.u("incx"));
        let (ul, tr, di) = (c.c("uplo") as u8, c.c("trans") as u8, c.c("diag") as u8);
        let mut g = c.gen();
        let (mut a, mut x) = (g.dv(lda * n), g.dv(n * ix));
        tri(&mut a, n, lda, di == b'U' || n > 40);
        l3::dtrsv(ul, tr, di, n, &a, lda, &mut x, ix);
        dw(&x)
    });
}

#[test]
fn ddot_with_steps() {
    replay("ddotx", 250, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (x, y) = (g.dv(n * ix), g.dv(n * iy));
        dw(&[ob::ddot(n, &x, ix, &y, iy)])
    });
}

#[test]
fn daxpy_with_steps() {
    replay("daxpyx", 250, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (x, mut y) = (g.dv(n * ix), g.dv(n * iy));
        let al = g.rd();
        ob::daxpy(n, al, &x, ix, &mut y, iy);
        dw(&y)
    });
}

#[test]
fn dscal_with_steps() {
    replay("dscalx", 600, |c| {
        let (n, ix, z) = (c.u("n"), c.u("incx"), c.u("zero"));
        let mut g = c.gen();
        let mut x = g.dv(n * ix);
        let al = match z { 1 => 0.0, 2 => 1.0, _ => g.rd() };
        if z == 1 && n > 2 { x[ix] = f64::NAN; x[2 * ix] = f64::NEG_INFINITY; x[0] = -x[0]; }
        ob::dscal(n, al, &mut x, ix);
        dw(&x)
    });
}

#[test]
fn dswap() {
    replay("dswap", 300, |c| {
        let (n, ix, iy) = (c.u("n"), c.u("incx"), c.u("incy"));
        let mut g = c.gen();
        let (mut x, mut y) = (g.dv(n * ix), g.dv(n * iy));
        l3::dswap(n, &mut x, ix, &mut y, iy);
        x.extend(y);
        dw(&x)
    });
}

#[test]
fn idamax() {
    replay("idamax", 1500, |c| {
        let (n, ix, kind, off) = (c.u("n"), c.u("incx"), c.u("kind"), c.u("off"));
        let mut g = c.gen();
        let x0 = g.dv(n * ix + 1);
        let x = &mut x0[off..].to_vec();
        let (p, q, r) = ((g.next() % n as u64) as usize, (g.next() % n as u64) as usize, (g.next() % n as u64) as usize);
        match kind {
            1 => { let big = 4096.0 * (1.0 + g.ru()); x[p * ix] = big; x[q * ix] = -big; x[r * ix] = big; }
            2 => for i in 0..n { x[i * ix] = if g.next() & 1 == 1 { 0.0 } else { -0.0 }; },
            3 => for i in 0..n { x[i * ix] = if g.next() & 1 == 1 { 1.5 } else { -1.5 }; },
            4 => for i in 0..n { let v = (g.next() % 5) as f64; x[i * ix] = if g.next() & 1 == 1 { v } else { -v }; },
            5 => { for i in 0..n { x[i * ix] = if g.next() & 1 == 1 { 0.0 } else { -0.0 }; } x[p * ix] = -f64::from_bits(0x4000); }
            _ => {}
        }
        vec![l3::idamax(n, x, ix) as u64]
    });
}

#[test]
fn idamax_of_nothing() {
    assert_eq!(l3::idamax(0, &[], 1), 0);
    assert_eq!(l3::idamax(3, &[1.0, 2.0, 3.0], 0), 0);
}
