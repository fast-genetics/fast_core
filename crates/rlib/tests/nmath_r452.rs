// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_rlib::nmath::r452` against R 4.5.2 on glibc 2.31, bit for bit. The fixtures
//! `fixtures/r452_<function>.tsv` are made by validation/nmath_r452/make_key.R (and `expl` by
//! gen_expl.c beside it) in the image of SAIGE 1.5.3: on each line the arguments (doubles as
//! their 64 bits in hexadecimal, logicals as T or F) and the result. NA must be NA and NaN
//! must be NaN. `FAST_R452_FIXTURES=<directory>` runs a larger set made by the same scripts.
use fast_base::f80::F80;
use fast_base::is_na;
use fast_rlib::nmath::r452::*;
use std::path::PathBuf;

fn dir() -> PathBuf {
    match std::env::var("FAST_R452_FIXTURES") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
    }
}

#[derive(Clone, Copy)]
struct A<'a>(&'a str);
impl A<'_> {
    fn f(self) -> f64 { f64::from_bits(u64::from_str_radix(self.0, 16).expect("a double as 16 hexadecimal digits")) }
    fn b(self) -> bool { match self.0 { "T" => true, "F" => false, o => panic!("not a logical: {o}") } }
}

fn same(expected: f64, got: f64) -> bool {
    if expected.is_nan() { got.is_nan() && is_na(expected) == is_na(got) } else { expected.to_bits() == got.to_bits() }
}

/// Runs `f` on the arguments of every line and compares with the last column; up to `allowed`
/// lines may differ (0 everywhere but where the result rests on the processor's `f2xm1`).
fn check(name: &str, allowed: usize, f: impl Fn(&[A]) -> f64) {
    let path = dir().join(format!("r452_{name}.tsv"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let cells: Vec<A> = line.split('\t').map(A).collect();
        let (args, exp) = cells.split_at(cells.len() - 1);
        let exp = exp[0].f();
        let got = f(args);
        n += 1;
        if !same(exp, got) {
            bad += 1;
            if bad <= 8 {
                let shown: Vec<String> = args.iter().map(|a| if a.0.len() == 16 { format!("{:e}", a.f()) } else { a.0.to_string() }).collect();
                eprintln!("{name}({}): R {:e} [{:016x}], port {:e} [{:016x}]", shown.join(", "), exp, exp.to_bits(), got, got.to_bits());
            }
        }
    }
    eprintln!("{name}: {} of {n} identical", n - bad);
    assert!(n > 0, "{name}: empty fixture");
    assert!(bad <= allowed, "{name}: {bad} of {n} values differ from R");
}

#[test] fn pchisq_() { check("pchisq", 0, |a| pchisq(a[0].f(), a[1].f(), a[2].b(), a[3].b())); }
#[test] fn dchisq_() { check("dchisq", 0, |a| dchisq(a[0].f(), a[1].f(), a[2].b())); }
#[test] fn qchisq_() { check("qchisq", 0, |a| qchisq(a[0].f(), a[1].f(), a[2].b(), a[3].b())); }
#[test] fn pnchisq_() { check("pnchisq", 0, |a| pnchisq(a[0].f(), a[1].f(), a[2].f(), a[3].b())); }
#[test] fn qnchisq_() { check("qnchisq", 0, |a| qnchisq(a[0].f(), a[1].f(), a[2].f(), a[3].b())); }
#[test] fn pcauchy_() { check("pcauchy", 0, |a| pcauchy(a[0].f(), a[1].f(), a[2].f(), a[3].b(), a[4].b())); }
#[test] fn pnorm_() { check("pnorm", 0, |a| pnorm(a[0].f(), 0., 1., a[1].b(), a[2].b())); }
#[test] fn dpois_raw_through_dgamma() { check("dpois", 0, |a| dgamma(a[1].f(), a[0].f() + 1., 1., false)); }
// 0.19.0 (validation/nmath_r452/make_key_dbeta.R)
#[test] fn dbeta_() { check("dbeta", 0, |a| dbeta(a[0].f(), a[1].f(), a[2].f(), a[3].b())); }
#[test] fn lbeta_() { check("lbeta", 0, |a| lbeta(a[0].f(), a[1].f())); }
#[test] fn qnchisq_log_() { check("qnchisq_log", 0, |a| qnchisq_log(a[0].f(), a[1].f(), a[2].f(), a[3].b())); }

/// `expl` here and `fast_libm::v231::x87::expl` (0.19.0) are the same routine of glibc 2.31:
/// every bit on fresh arguments.
#[test]
fn expl_is_that_of_fast_libm() {
    let mut st = 0x0E5B_1F00_u64;
    let mut next = || { st = st.wrapping_add(0x9E37_79B9_7F4A_7C15); let mut z = st; z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9); z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB); z ^ (z >> 31) };
    let mut n = 0;
    for i in 0..60000 {
        let r = next();
        // finite values over the whole range, then values where expl is neither 0, 1 nor ∞
        let x = if i % 3 == 0 {
            F80::from_x87(r | 1 << 63, (next() as u16) & 0xbfff | 0x3000 * (i % 2 == 0) as u16)
        } else {
            let v = ((r >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * [1.0, 50.0, 11400.0][i % 3];
            F80::from_f64(v).add(F80::from_x87(next() >> 12 | 1 << 52, 0x3fbf))
        };
        let (a, b) = (expl(x).to_x87(), fast_libm::v231::x87::expl(x).to_x87());
        assert_eq!(a, b, "expl({:?})", x.to_x87());
        n += 1;
    }
    assert_eq!(n, 60000);
}

#[test]
fn expl_() {
    let path = dir().join("r452_expl.tsv");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let c: Vec<&str> = line.split('\t').collect();
        let h = |s: &str| u64::from_str_radix(s, 16).unwrap();
        let x = F80::from_x87(h(c[0]), h(c[1]) as u16);
        let want = (h(c[2]), h(c[3]) as u16);
        let got = expl(x).to_x87();
        n += 1;
        if got != want {
            bad += 1;
            if bad <= 8 { eprintln!("expl({line}): port {:016x} {:04x}", got.0, got.1); }
        }
    }
    eprintln!("expl: {} of {n} identical", n - bad);
    assert!(n > 1000);
    // not every bit: the original's result is that of the instruction f2xm1 on the processor
    // that made the key, which is the neighbour of the correctly rounded value in a few cases
    // in a thousand (see the head of src/nmath/r452/pnchisq.rs)
    assert!(bad * 200 <= n, "expl: {bad} of {n} differ");
}
