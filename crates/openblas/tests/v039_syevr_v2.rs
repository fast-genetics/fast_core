// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_openblas::v039::syevr::dsyevr_lower_v2`, the successor of `dsyevr_lower` for a matrix
//! of any doubles, NaNs and infinities too.
//!
//! * Against LAPACK 3.9.0 over OpenBLAS 0.3.9 as the pinned GEMMA binary holds it, on
//!   matrices with NaNs and infinities, every bit, the sign and the payload of every NaN
//!   too (tests/fixtures/v039_dsyevr_nan.txt, made by
//!   validation/openblas/make_key_v039_syevr_nan.sh). A line names the matrix (the
//!   generator of validation/openblas/gen_v039_syevr_nan.c is repeated here) and gives
//!   `INFO`, `M` and every word of `W`, `ISUPPZ` and `Z`, or says that the library had not
//!   returned within its time limit: for those, and for no other, the routine must return
//!   its error. Off x86-64 a NaN is compared with a NaN whatever its sign and payload
//!   (which of two NaNs an operation keeps, and the sign of one it makes, are the
//!   processor's there); everything else is compared as on x86-64.
//! * Against the released `dsyevr_lower`, of this crate and of release 0.23.0 (a dependency
//!   of the tests at its tag), on fresh random matrices of numbers, every bit; and the
//!   routines of `stemr` that 0.27.0 rewrote to carry the switch (`dstemr`, `dlar1v`, `dstein`,
//!   `dlagts`, and through `dstemr` `dlarrv`, `dlarrb`, `dlarrj`) against those of release 0.23.0 on fresh
//!   random inputs, every bit. `FAST_OPENBLAS_SEED` repeats a run.
//! * Against the key of the released routine (tests/fixtures/v039_dsyevr.txt): in
//!   tests/v039.rs, `dsyevr_v2`.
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
}

const PNAN: u64 = 0x7ff8000000000000;
const NNAN: u64 = 0xfff8000000000000;
const PINF: u64 = 0x7ff0000000000000;
const NINF: u64 = 0xfff0000000000000;

/// The matrix of a case (`matrix` of validation/openblas/gen_v039_syevr_nan.c).
fn matrix(g: &mut Gen, n: usize, kind: usize, pos: i64) -> Vec<f64> {
    let b = f64::from_bits;
    let mut a = vec![0.0f64; n * n];
    for i in 0..n { for j in 0..=i { let v = g.rd(); a[i + j * n] = v; a[j + i * n] = v; } }
    let rnan = |g: &mut Gen| { let u = g.next(); b(PNAN | (u & 0x8000000000000000) | if u & 1 != 0 { (u >> 8) & 0x7ffffffffffff } else { 0 }) };
    let rinf = |g: &mut Gen| b(if g.next() & 1 != 0 { NINF } else { PINF });
    if kind >= 22 {
        let pnan = |g: &mut Gen| b(PNAN | (g.next() & 0x8007ffffffffffff));
        let set = |a: &mut Vec<f64>, i: usize, j: usize, v: f64| { a[i + j * n] = v; a[j + i * n] = v; };
        for i in 0..n {
            for j in 0..i {
                let keep = match kind {
                    25 | 26 => i == j + 1 && j % 2 == 0,
                    27 => i == j + 1,
                    28 => i / 3 == j / 3,
                    29 | 31 => true,
                    _ => false,
                };
                if !keep { set(&mut a, i, j, 0.0); }
            }
        }
        let pos = pos as usize;
        match kind {
            22 => set(&mut a, pos, pos, b(PNAN)),
            23 => set(&mut a, pos + 1, pos, b(PNAN)),
            24 => { set(&mut a, pos + 1, pos, b(PNAN)); set(&mut a, pos, pos, b(NINF)); }
            25 => { let (blk, e) = (pos / 3, pos % 3); set(&mut a, 2 * blk + (e > 0) as usize, 2 * blk + (e == 2) as usize, b(PNAN)); }
            26 => { let blk = pos / 2; for (i, j) in [(2 * blk, 2 * blk), (2 * blk + 1, 2 * blk), (2 * blk + 1, 2 * blk + 1)] { let v = pnan(g); set(&mut a, i, j, v); } }
            27 => if pos < n { set(&mut a, pos, pos, b(PNAN)) } else { set(&mut a, pos - n + 1, pos - n, b(PNAN)) },
            28 => {
                let u = g.next();
                let blk = (u % (n / 3) as u64) as usize;
                let (mut i, mut j) = (3 * blk + ((u >> 8) % 3) as usize, 3 * blk + ((u >> 16) % 3) as usize);
                if j > i { std::mem::swap(&mut i, &mut j); }
                set(&mut a, i, j, b(PNAN));
            }
            29 => for j in 0..n { for i in j..n {
                let u = g.next() % 16;
                if u < 8 { set(&mut a, i, j, 0.0) } else if u < 10 { let v = pnan(g); set(&mut a, i, j, v) } else if u == 10 { let v = rinf(g); set(&mut a, i, j, v) }
            } },
            30 => for (i, j) in [(pos, pos), (pos + 1, pos), (pos + 1, pos + 1)] { let v = pnan(g); set(&mut a, i, j, v); },
            31 => {
                let u = g.next();
                let i1 = (u % n as u64) as usize;
                let j1 = ((u >> 8) % (i1 as u64 + 1)) as usize;
                set(&mut a, i1, j1, b(if (u >> 20) & 1 != 0 { PNAN } else { NNAN }));
                let u = g.next();
                let i2 = (u % n as u64) as usize;
                let j2 = ((u >> 8) % (i2 as u64 + 1)) as usize;
                if i2 != i1 || j2 != j1 { let v = rinf(g); set(&mut a, i2, j2, v); }
            }
            _ => panic!("kind {kind}"),
        }
        return a;
    }
    let mut p = 0i64;
    for j in 0..n {
        for i in j..n {
            let mut v = a[i + j * n];
            let here = p == pos;
            match kind {
                0 => v = b(PNAN),
                1 => v = b(NNAN),
                2 => v = b(PNAN | (g.next() & 0x8007ffffffffffff)),
                3 => if here { v = b(PNAN) },
                4 => if here { v = b(NNAN | (g.next() & 0x7ffffffffffff)) },
                5 => if here { v = b(PINF) },
                6 => if here { v = b(NINF) },
                7 => v = b(PINF),
                8 => v = b(NINF),
                9 => v = rinf(g),
                10 => { let u = g.next() & 3; if u == 0 { v = rnan(g) } else if u == 1 { v = rinf(g) } }
                11 => if g.next() % 6 == 0 { v = rnan(g) },
                12 => if g.next() % 6 == 0 { v = rinf(g) },
                13 => if i == j { v = b(PNAN) },
                14 => if i != j { v = b(PNAN) },
                15 => if i == j { v = b(PINF) },
                16 => if i != j { v = b(PINF) },
                17 => v = if here { b(PNAN) } else { 0.0 },
                18 => v = if here { b(PINF) } else { 0.0 },
                19 => if here { v = b(0x7ff0000000000000 | (g.next() & 0x8007ffffffffffff) | 1) },
                20 => v = if here { b(NNAN) } else { 0.0 },
                21 => v = if here { b(NINF) } else { 0.0 },
                _ => panic!("kind {kind}"),
            }
            a[i + j * n] = v;
            a[j + i * n] = v;
            p += 1;
        }
    }
    a
}


fn nan_key() -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v039_dsyevr_nan.txt");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

/// A word as it is compared: itself on x86-64, and elsewhere one word for every NaN.
fn cmp(w: u64) -> u64 {
    if cfg!(target_arch = "x86_64") || !f64::from_bits(w).is_nan() { w } else { PNAN }
}

#[test]
fn the_key_with_nans_and_infinities() {
    let text = nan_key();
    let head = text.lines().next().unwrap();
    assert!(head.starts_with("# OpenBLAS core Haswell, one thread;"), "{head}");
    let (mut cases, mut no_end, mut short, mut bad) = (0usize, 0usize, 0usize, 0usize);
    let mut orders = std::collections::BTreeSet::new();
    for line in text.lines().filter(|l| l.starts_with("dsyevr_nan")) {
        let (head, res) = line.split_once(" :").unwrap();
        let p: HashMap<&str, &str> = head.split_whitespace().skip(1).map(|kv| kv.split_once('=').unwrap()).collect();
        let (n, kind, pos): (usize, usize, i64) = (p["n"].parse().unwrap(), p["kind"].parse().unwrap(), p["pos"].parse().unwrap());
        let mut g = Gen::seeded(p["seed"].parse().unwrap());
        let mut a = matrix(&mut g, n, kind, pos);
        let (mut w, mut z, mut isuppz) = (vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
        let r = ob::syevr::dsyevr_lower_v2(n, &mut a, n, 1.0e-7, &mut w, &mut z, n, &mut isuppz, ob::syevr::dsyevr_lwork(n));
        cases += 1;
        orders.insert(n);
        let mut say = |what: String| { bad += 1; if bad <= 8 { eprintln!("{head}: {what}"); } };
        if res.contains("unfinished") {
            assert!(res.contains("the time limit"), "{line}");
            no_end += 1;
            if let Ok(r) = r { say(format!("returns {r:?}, the library does not return")); }
            continue;
        }
        let Ok(r) = r else { say("the error, where the library returns".into()); continue };
        let (st, words) = res.split_once('|').unwrap();
        let mut st = st.split_whitespace();
        let info: i32 = st.next().unwrap().strip_prefix("info=").unwrap().parse().unwrap();
        let m: usize = st.next().unwrap().strip_prefix("m=").unwrap().parse().unwrap();
        if m < n { short += 1; }
        let want: Vec<u64> = words.split_whitespace().map(|w| u64::from_str_radix(w, 16).unwrap()).collect();
        let mut got: Vec<u64> = w.iter().map(|v| v.to_bits()).collect();
        got.extend(isuppz.iter().map(|&v| (v as f64).to_bits()));
        got.extend(z.iter().map(|v| v.to_bits()));
        assert_eq!(want.len(), got.len(), "{head}");
        if (r.info, r.m) != (info, m) { say(format!("info {} m {}, the library gives {info} and {m}", r.info, r.m)); continue; }
        if let Some(i) = (0..want.len()).find(|&i| cmp(want[i]) != cmp(got[i])) {
            say(format!("word {i} of {} is {:016x}, the library gives {:016x} ({} words differ)", want.len(), got[i], want[i], (0..want.len()).filter(|&i| cmp(want[i]) != cmp(got[i])).count()));
        }
    }
    assert!(head.contains(&format!("; {cases} cases,")), "{cases} cases read, the head says: {head}");
    assert!(cases >= 1000 && no_end >= 300 && short >= 1, "{cases} cases, {no_end} without an end, {short} with fewer eigenvalues");
    assert!((1..=8).all(|n| orders.contains(&n)) && orders.iter().any(|&n| n > 8));
    assert!(bad == 0, "{bad} of {cases} cases differ");
    eprintln!("{cases} cases: {} returned and compared, {no_end} that the library does not finish and the routine refuses, {short} with M < N", cases - no_end);
}

/// The case of GEMMA that the successor was made for: the 2 x 2 matrix of NaNs with a clear
/// sign bit has the eigenvalues (-NaN, NaN) in the library, (NaN, NaN) in `dsyevr_lower`.
#[test]
fn the_two_by_two_matrix_of_nans() {
    let run = |v2: bool| {
        let mut a = vec![f64::from_bits(PNAN); 4];
        let (mut w, mut z, mut isuppz) = (vec![0.0; 2], vec![0.0; 4], vec![0i32; 4]);
        if v2 {
            let r = ob::syevr::dsyevr_lower_v2(2, &mut a, 2, 1.0e-7, &mut w, &mut z, 2, &mut isuppz, ob::syevr::dsyevr_lwork(2)).unwrap();
            assert_eq!((r.info, r.m), (0, 2));
        } else {
            assert_eq!(ob::syevr::dsyevr_lower(2, &mut a, 2, 1.0e-7, &mut w, &mut z, 2, &mut isuppz, ob::syevr::dsyevr_lwork(2)), 0);
        }
        [w[0].to_bits(), w[1].to_bits()]
    };
    if cfg!(target_arch = "x86_64") {
        assert_eq!(run(true), [NNAN, PNAN]);
        assert_eq!(run(false), [PNAN, PNAN]);
    } else {
        assert!(run(true).iter().all(|&w| f64::from_bits(w).is_nan()));
    }
}

/// A matrix on which the original has no end gives the error, at any order: here one NaN
/// in a matrix of numbers (in the key, 141 of the 145 matrices with one
/// NaN are of this kind).
#[test]
fn no_end_is_an_error() {
    for n in [3usize, 4, 8, 20, 64, 150] {
        let mut g = Gen::seeded(n as u64);
        let mut a = matrix(&mut g, n, 3, (n * (n + 1) / 2 - n) as i64);
        assert!(a.iter().any(|v| v.is_nan()));
        let (mut w, mut z, mut isuppz) = (vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
        let r = ob::syevr::dsyevr_lower_v2(n, &mut a, n, 1.0e-7, &mut w, &mut z, n, &mut isuppz, ob::syevr::dsyevr_lwork(n));
        assert_eq!(r, Err(ob::syevr::NeverReturns), "n = {n}");
    }
}

fn seed() -> u64 {
    // fresh inputs on every run; FAST_OPENBLAS_SEED repeats one
    let s = std::env::var("FAST_OPENBLAS_SEED").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    eprintln!("FAST_OPENBLAS_SEED={s}");
    s
}

fn bits(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }

impl Gen {
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    fn unit(&mut self) -> f64 { (self.next() >> 11) as f64 * (1.0 / 9007199254740992.0) - 0.5 }
}

/// A symmetric matrix of numbers of order `n`, of one of twelve forms.
fn finite(g: &mut Gen, n: usize, form: usize) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    let set = |a: &mut Vec<f64>, i: usize, j: usize, v: f64| { a[i + j * n] = v; a[j + i * n] = v; };
    match form {
        // doubles of exponents -8 to 8; the same times 2^-600 or 2^600 (the routine scales)
        0 | 1 | 2 => {
            let f = [1.0, f64::from_bits((1023 - 600) << 52), f64::from_bits((1023 + 600) << 52)][form];
            for i in 0..n { for j in 0..=i { let v = g.rd() * f; set(&mut a, i, j, v); } }
        }
        // uniform numbers
        3 => for i in 0..n { for j in 0..=i { let v = g.unit(); set(&mut a, i, j, v); } },
        // a diagonal matrix; one with equal elements
        4 => for i in 0..n { let v = g.rd(); set(&mut a, i, i, v); },
        5 => { let v = g.rd(); for i in 0..n { set(&mut a, i, i, v); } }
        // a tridiagonal matrix; one with zeros on the subdiagonal now and then
        6 | 7 => for i in 0..n {
            let v = g.unit(); set(&mut a, i, i, v);
            if i > 0 && !(form == 7 && g.below(3) == 0) { let v = g.unit(); set(&mut a, i, i - 1, v); }
        },
        // blocks
        8 => { let b = 1 + g.below(5); for i in 0..n { for j in 0..=i { if i / b == j / b { let v = g.unit(); set(&mut a, i, j, v); } } } }
        // the identity and a matrix of rank one or two (eigenvalues that repeat)
        9 => {
            let u: Vec<f64> = (0..n).map(|_| g.unit()).collect();
            let v: Vec<f64> = (0..n).map(|_| if g.below(2) == 0 { 0.0 } else { g.unit() }).collect();
            for i in 0..n { for j in 0..=i { let x = u[i] * u[j] + v[i] * v[j] + if i == j { 1.0 } else { 0.0 }; set(&mut a, i, j, x); } }
        }
        // small whole numbers, many of them 0; clusters: a diagonal of few values and a tiny symmetric part
        10 => for i in 0..n { for j in 0..=i { let v = if g.below(3) == 0 { 0.0 } else { g.below(7) as f64 - 3.0 }; set(&mut a, i, j, v); } },
        _ => {
            let eps = [1.0e-3, 1.0e-9, 1.0e-14][g.below(3)];
            for i in 0..n { for j in 0..=i { let v = g.unit() * eps + if i == j { (1 + g.below(3)) as f64 } else { 0.0 }; set(&mut a, i, j, v); } }
        }
    }
    a
}

#[test]
fn as_the_released_routine_on_fresh_matrices_of_numbers() {
    let mut g = Gen(seed());
    let mut count = 0usize;
    for round in 0..1400 {
        let n = if round % 100 == 99 { 60 + g.below(60) } else { 1 + g.below(if round % 4 == 0 { 40 } else { 12 }) };
        let form = round % 12;
        let a0 = finite(&mut g, n, form);
        // GEMMA's tolerance; 0, with which dstemr is asked for high relative accuracy
        let abstol = if round % 3 == 2 { 0.0 } else { 1.0e-7 };
        let lwork = ob::syevr::dsyevr_lwork(n);
        let run = |which: usize| {
            let mut a = a0.clone();
            let (mut w, mut z, mut isuppz) = (vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
            let info = match which {
                0 => released::v039::syevr::dsyevr_lower(n, &mut a, n, abstol, &mut w, &mut z, n, &mut isuppz, lwork),
                1 => ob::syevr::dsyevr_lower(n, &mut a, n, abstol, &mut w, &mut z, n, &mut isuppz, lwork),
                _ => {
                    let r = ob::syevr::dsyevr_lower_v2(n, &mut a, n, abstol, &mut w, &mut z, n, &mut isuppz, lwork).expect("a matrix of numbers");
                    assert_eq!(r.m, n);
                    r.info
                }
            };
            (info, bits(&w), bits(&z), isuppz, bits(&a))
        };
        let old = run(0);
        assert!(old.1.iter().chain(&old.2).all(|&w| f64::from_bits(w).is_finite()), "round {round}: n {n} form {form}");
        assert!(old == run(1), "round {round}: n {n} form {form} abstol {abstol}: dsyevr_lower is not the routine of release 0.23.0");
        assert!(old == run(2), "round {round}: n {n} form {form} abstol {abstol}: dsyevr_lower_v2 is not dsyevr_lower");
        count += 1;
    }
    eprintln!("{count} matrices");
}

#[test]
fn dstemr_as_released_on_fresh_tridiagonal_matrices() {
    let mut g = Gen(seed() ^ 0x5555);
    for round in 0..3000 {
        let n = if round % 100 == 99 { 60 + g.below(90) } else { 1 + g.below(if round % 4 == 0 { 50 } else { 10 }) };
        let form = round % 6;
        let d0: Vec<f64> = (0..n).map(|i| match form {
            0 => g.rd(),
            1 => g.unit(),
            2 => (1 + g.below(3)) as f64 + g.unit() * 1.0e-10,
            3 => 2.0,
            4 => i as f64,
            _ => g.unit() * f64::from_bits((1023 - 400) << 52),
        }).collect();
        let e0: Vec<f64> = (0..n).map(|_| match form {
            0 => g.rd(),
            1 => if g.below(4) == 0 { 0.0 } else { g.unit() },
            2 => g.unit() * 1.0e-6,
            3 => 1.0,
            4 => g.unit() * 1.0e-3,
            _ => g.unit() * f64::from_bits((1023 - 400) << 52),
        }).collect();
        for (wantz, tryrac) in [(true, false), (true, true), (false, true)] {
            let (mut d, mut e, mut w, mut z, mut isuppz) = (d0.clone(), e0.clone(), vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
            let r = released::v039::stemr::dstemr(wantz, n, &mut d, &mut e, &mut w, &mut z, n, &mut isuppz, tryrac);
            let old = ((r.m, r.tryrac, r.info), bits(&d), bits(&e), bits(&w), bits(&z), isuppz);
            let (mut d, mut e, mut w, mut z, mut isuppz) = (d0.clone(), e0.clone(), vec![0.0; n], vec![0.0; n * n], vec![0i32; 2 * n]);
            let r = ob::stemr::dstemr(wantz, n, &mut d, &mut e, &mut w, &mut z, n, &mut isuppz, tryrac);
            let new = ((r.m, r.tryrac, r.info), bits(&d), bits(&e), bits(&w), bits(&z), isuppz);
            assert!(old == new, "round {round}: n {n} form {form} wantz {wantz} tryrac {tryrac}");
        }
    }
}

#[test]
fn dlar1v_as_released_on_fresh_inputs() {
    let mut g = Gen(seed() ^ 0xaaaa);
    for round in 0..20000 {
        let n = 1 + g.below(12);
        // one round in four has zeros, infinities and NaNs among the numbers
        let special = round % 4 == 3;
        let v = |g: &mut Gen| -> f64 {
            if special && g.below(8) == 0 { [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN][g.below(6)] } else { g.rd() }
        };
        let d: Vec<f64> = (0..n).map(|_| v(&mut g)).collect();
        let l: Vec<f64> = (0..n).map(|_| v(&mut g)).collect();
        let ld: Vec<f64> = (0..n).map(|i| if special { v(&mut g) } else { l[i] * d[i] }).collect();
        let lld: Vec<f64> = (0..n).map(|i| if special { v(&mut g) } else { ld[i] * l[i] }).collect();
        let lambda = v(&mut g);
        let b1 = 1 + g.below(n) as i32;
        let bn = b1 + g.below(n + 1 - b1 as usize) as i32;
        let r0 = if g.below(2) == 0 { 0 } else { b1 + g.below((bn - b1 + 1) as usize) as i32 };
        let (pivmin, gaptol, wantnc) = (f64::MIN_POSITIVE, [0.0, 1.0e-3][g.below(2)], g.below(2) == 0);
        let (mut z, mut r, mut isuppz, mut work) = (vec![0.0; n], r0, [0i32; 2], vec![0.0; 4 * n]);
        let o = released::v039::stemr::dlar1v(n as i32, b1, bn, lambda, &d, &l, &ld, &lld, pivmin, gaptol, &mut z, wantnc, &mut r, &mut isuppz, &mut work);
        let old = (o.negcnt, [o.ztz, o.mingma, o.nrminv, o.resid, o.rqcorr].map(f64::to_bits), bits(&z), r, isuppz, bits(&work));
        let (mut z, mut r, mut isuppz, mut work) = (vec![0.0; n], r0, [0i32; 2], vec![0.0; 4 * n]);
        let o = ob::stemr::dlar1v(n as i32, b1, bn, lambda, &d, &l, &ld, &lld, pivmin, gaptol, &mut z, wantnc, &mut r, &mut isuppz, &mut work);
        let new = (o.negcnt, [o.ztz, o.mingma, o.nrminv, o.resid, o.rqcorr].map(f64::to_bits), bits(&z), r, isuppz, bits(&work));
        if special && !cfg!(target_arch = "x86_64") { continue; }
        assert!(old == new, "round {round}: n {n} b1 {b1} bn {bn} r {r0} special {special}");
    }
}


#[test]
fn dstein_as_released_on_fresh_tridiagonal_matrices() {
    let mut g = Gen(seed() ^ 0x3333);
    for round in 0..2000 {
        let n = 1 + g.below(if round % 10 == 0 { 60 } else { 12 });
        let form = round % 4;
        let d: Vec<f64> = (0..n).map(|_| match form { 0 => g.rd(), 1 => g.unit(), 2 => 1.0 + g.unit() * 1.0e-9, _ => 2.0 }).collect();
        let e: Vec<f64> = (0..n).map(|_| match form { 0 => g.rd(), 1 => if g.below(4) == 0 { 0.0 } else { g.unit() }, 2 => g.unit() * 1.0e-9, _ => 1.0 }).collect();
        let (mut w, mut iblock, mut isplit) = (vec![0.0; n], vec![0i32; n], vec![0i32; n]);
        let b = ob::stemr::dstebz(n, 1.0e-7, &d, &e, &mut w, &mut iblock, &mut isplit);
        let m = b.m as usize;
        let (mut z, mut ifail) = (vec![0.0; n * n], vec![0i32; n]);
        let info = released::v039::stemr::dstein(n, &d, &e, m, &w, &iblock, &isplit, &mut z, n, &mut ifail);
        let old = (info, bits(&z), ifail);
        let (mut z, mut ifail) = (vec![0.0; n * n], vec![0i32; n]);
        let info = ob::stemr::dstein(n, &d, &e, m, &w, &iblock, &isplit, &mut z, n, &mut ifail);
        assert!(old == (info, bits(&z), ifail), "round {round}: n {n} form {form}");
        // dlagts, which dstein calls, with every job
        let (a, bb, c, dd, y0): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = ((0..n).map(|_| g.rd()).collect(), (0..n).map(|_| g.rd()).collect(), (0..n).map(|_| g.rd()).collect(), (0..n).map(|_| g.rd()).collect(), (0..n).map(|_| g.rd()).collect());
        let in_: Vec<i32> = (0..n).map(|_| g.below(2) as i32).collect();
        for job in [-2, -1, 1, 2] {
            let tol0 = [0.0, 1.0e-10][g.below(2)];
            let (mut y, mut tol) = (y0.clone(), tol0);
            let info = released::v039::stemr::dlagts(job, n as i32, &a, &bb, &c, &dd, &in_, &mut y, &mut tol);
            let old = (info, bits(&y), tol.to_bits());
            let (mut y, mut tol) = (y0.clone(), tol0);
            let info = ob::stemr::dlagts(job, n as i32, &a, &bb, &c, &dd, &in_, &mut y, &mut tol);
            assert!(old == (info, bits(&y), tol.to_bits()), "round {round}: dlagts job {job} n {n}");
        }
    }
}
