// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_gsl::v26::cdf and ::sf against GSL 2.6 in the pinned GEMMA binary, every bit
//! (tests/fixtures/v26_*.txt, made by validation/gsl/gen_cdf.c, whose input ranges are
//! repeated here). For every input: the value, the number of calls of the error handler and
//! the code of the first; for the special functions also the error estimate and the status.
mod common;
use common::*;
use fast_gsl::v26::{cdf, sf, Errors, Status};

const INF: f64 = f64::INFINITY;
const NSPECIAL: usize = 19;
fn special(i: usize) -> f64 {
    const S: [f64; 16] = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e-300, 1e300, 5e-324, 1.7976931348623157e308, 0.05, 0.95, 20.0, 1e6, 1e5, 10.0];
    match i { 0..=15 => S[i], 16 => INF, 17 => -INF, _ => f64::from_bits(0x7ff8_0000_0000_0000) }
}
fn werr(out: &mut Vec<u64>, e: &Errors) {
    out.push(e.calls as u64);
    out.push(e.first.map_or(0, |s| s.code()) as i64 as u64);
}
fn coin(g: &mut Gen) -> bool { g.next() & 1 != 0 }

fn chisq_q_in(g: &mut Gen, k: usize, i: usize) -> (f64, f64) {
    let (x, nu);
    match k {
        0 => { nu = 1.0; x = g.rde(-20, 11, false); }
        1 => { nu = g.ri(1, 40); x = g.ru() * 4.0 * nu; }
        2 => { nu = g.rde(-6, 12, false); x = nu * (0.2 + g.ru() * 3.0); }
        3 => { nu = g.rde(15, 30, false); x = nu * (1.0 + g.scaled(4, 30)); }
        4 => { nu = g.rde(-30, -2, false); x = g.rde(-30, 4, false); }
        5 => { nu = g.ri(1, 10); x = g.ru() * 3000.0; }
        6 => { nu = special(i % NSPECIAL); x = special((i / NSPECIAL) % NSPECIAL); }
        7 => { nu = g.rde(-2, 20, false); x = g.rde(20, 40, false); }
        8 => { nu = g.rde(-1000, 1000, false); x = g.rde(-1000, 1000, false); }
        9 => { nu = g.rde(0, 24, false); x = nu * g.ru(); }
        10 => { nu = g.rde(0, 24, false); x = nu * (1.0 + 8.0 * g.ru()); }
        11 => { nu = g.ri(1, 4); x = g.rde(-1074, 12, true); }
        _ => panic!("range {k}"),
    }
    (x, nu)
}

#[test]
fn chisq_q() {
    let words = replay("chisq_q", 134, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let (x, nu) = chisq_q_in(&mut g, c.u("range"), i + c.u("n") * c.u("rep"));
            note(|| hx(&[x, nu]));
            let (v, e) = cdf::chisq_q_e(x, nu);
            assert_eq!(v.to_bits(), cdf::chisq_q(x, nu).to_bits());
            out.push(v.to_bits());
            werr(&mut out, &e);
        }
        out
    });
    assert!(words >= 120 * 256 * 3, "{words} words");
}

fn chisq_qinv_in(g: &mut Gen, k: usize, i: usize) -> (f64, f64) {
    let (mut q, mut nu);
    match k {
        0 => { nu = 1.0; q = g.ru() * 0.95; }
        1 => { nu = 1.0; q = g.rde(-1074, -5, false); }
        2 => { nu = g.ri(1, 30); q = g.ru() * 0.95; }
        3 => { nu = g.rde(-5, 10, false); q = g.ru() * 0.95; }
        4 => { nu = g.ri(1, 30); q = g.rde(-300, -5, false); }
        5 => { nu = special(i % NSPECIAL); q = special((i / NSPECIAL) % NSPECIAL); if nu < 0.0 { nu = 3.0; } if q > 0.95 && q < 1.0 { q = 0.25; } }
        6 => { nu = g.rde(-5, 20, false); q = g.rde(-40, -5, false); }
        7 => { nu = g.ri(1, 3); let c = if coin(g) { 0.05 } else { 0.925 }; q = g.near(c); }
        8 => { nu = g.rde(-40, -6, false); q = g.ru() * 0.95; }
        _ => panic!("range {k}"),
    }
    (q, nu)
}
fn chisq_qinv_hi_in(g: &mut Gen, k: usize) -> (f64, f64) {
    let (mut q, nu);
    match k {
        0 => { nu = 1.0; q = 0.95 + g.ru() * 0.05; }
        1 => { nu = 1.0; q = 1.0 - g.rde(-53, -5, false); }
        2 => { nu = g.ri(1, 30); q = 0.95 + g.ru() * 0.05; }
        3 => { nu = g.rde(-5, 10, false); q = 1.0 - g.rde(-53, -5, false); }
        _ => panic!("range {k}"),
    }
    if !(q > 0.95) { q = 0.96; }
    (q, nu)
}

fn qinv(part: &str, min: usize) {
    let words = replay(part, min, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let (q, nu) = if part == "chisq_qinv" { chisq_qinv_in(&mut g, c.u("range"), i + c.u("n") * c.u("rep")) } else { chisq_qinv_hi_in(&mut g, c.u("range")) };
            note(|| hx(&[q, nu]));
            let (v, e) = cdf::chisq_qinv_e(q, nu);
            out.push(v.to_bits());
            werr(&mut out, &e);
        }
        out
    });
    assert!(words >= (min - 12) * 256 * 3, "{words} words");
}
#[test] fn chisq_qinv() { qinv("chisq_qinv", 98); }
#[test]
#[ignore = "rests on log1p of glibc 2.31, which fast_libm does not hold yet (see tests/libm.rs); every bit agrees with that log1p in place"]
fn chisq_qinv_hi() { qinv("chisq_qinv_hi", 48); }

fn fdist_q_in(g: &mut Gen, k: usize, i: usize) -> (f64, f64, f64) {
    let (x, mut n1, mut n2);
    match k {
        0 => { n1 = 1.0; n2 = g.ri(1, 2000); x = g.rde(-10, 8, false); }
        1 => { n1 = 1.0; n2 = g.ri(50, 100000); x = g.ru() * 50.0; }
        2 => { n1 = g.ri(1, 60); n2 = g.ri(1, 60); x = g.ru() * 10.0; }
        3 => { n1 = g.rde(-4, 12, false); n2 = g.rde(-4, 12, false); x = g.rde(-6, 6, false); }
        4 => { n1 = g.ri(1, 19); n2 = g.rde(18, 26, false); x = g.rde(-8, 8, false); }
        5 => { n1 = g.rde(18, 26, false); n2 = g.ri(1, 19); x = g.rde(-8, 8, false); }
        6 => { n1 = special(i % NSPECIAL); n2 = special((i / NSPECIAL) % NSPECIAL); x = special((i / NSPECIAL / NSPECIAL + i) % NSPECIAL); if n1 < 0.0 { n1 = 1.0; } if n2 < 0.0 { n2 = 7.0; } }
        7 => { n1 = 1.0; n2 = g.ri(5, 5000); x = g.rde(5, 40, false); }
        8 => { n1 = 1.0; n2 = g.ri(200000, 4000000); x = g.ru() * 30.0; }
        9 => { n1 = g.ri(1, 8); n2 = g.ri(1, 300000); x = g.rde(-1074, 1023, false); }
        _ => panic!("range {k}"),
    }
    (x, n1, n2)
}

#[test]
#[ignore = "rests on log1p of glibc 2.31, which fast_libm does not hold yet (see tests/libm.rs); every bit agrees with that log1p in place"]
fn fdist_q() {
    let words = replay("fdist_q", 224, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let (x, n1, n2) = fdist_q_in(&mut g, c.u("range"), i + c.u("n") * c.u("rep"));
            note(|| hx(&[x, n1, n2]));
            let (v, e) = cdf::fdist_q_e(x, n1, n2);
            out.push(v.to_bits());
            werr(&mut out, &e);
        }
        out
    });
    assert!(words >= 216 * 256 * 3, "{words} words");
}

#[test]
fn gaussian_p() {
    const T: [f64; 5] = [0.66291, 5.656854249492380195206754896838, 8.572, 37.519, 1.1102230246251565e-16];
    let words = replay("gaussian_p", 124, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let i = i + c.u("n") * c.u("rep");
            let (mut x, s);
            match c.u("range") {
                0 => { s = 1.0; x = g.rde(-60, 6, true); }
                1 => { s = 1.0; x = g.ru() * 50.0 - 40.0; }
                2 => { s = 1.0; let t = T[(g.next() % 5) as usize]; x = g.near(t); if coin(&mut g) { x = -x; } }
                3 => { s = g.rde(-8, 8, true); x = g.rde(-8, 8, true); }
                4 => { s = special(i % NSPECIAL); x = special((i / NSPECIAL) % NSPECIAL); }
                5 => { s = 1.0; x = g.ri(-640, 160) / 16.0; if coin(&mut g) { x += g.rd() * p2(-30); } }
                6 => { s = 1.0; x = f64::from_bits(g.next() | 0x7ff0_0000_0000_0001); }
                k => panic!("range {k}"),
            }
            note(|| hx(&[x, s]));
            out.push(cdf::gaussian_p(x, s).to_bits());
            out.push(0);
            out.push(0);
        }
        out
    });
    assert!(words >= 120 * 256 * 3, "{words} words");
}

#[test]
fn ugaussian_qinv() {
    let words = replay("ugaussian_qinv", 98, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let i = i + c.u("n") * c.u("rep");
            let q = match c.u("range") {
                0 => g.ru(),
                1 => g.rde(-1074, -1, false),
                2 => 1.0 - g.rde(-53, -1, false),
                3 => { let c = if coin(&mut g) { 0.075 } else { 0.925 }; g.near(c) }
                4 => special(i % NSPECIAL),
                k => panic!("range {k}"),
            };
            note(|| hx(&[q]));
            out.push(cdf::ugaussian_qinv(q).to_bits());
            out.push(0);
            out.push(0);
        }
        out
    });
    assert!(words >= 96 * 256 * 3, "{words} words");
}

/// The inputs of the special functions.
fn sf_in(f: &str, g: &mut Gen, k: usize, i: usize) -> (f64, f64) {
    let mut a;
    let mut b = 0.0;
    match f {
        "erfc" => match k {
            0 => a = g.rde(-40, 0, true),
            1 => { let v = 1.0 + g.ru() * 4.0; a = g.pm(v); }
            2 => { let v = 5.0 + g.ru() * 5.0; a = g.pm(v); }
            3 => { let v = 10.0 + g.ru() * 20.0; a = g.pm(v); }
            4 => a = special(i % NSPECIAL),
            5 => a = g.rde(4, 12, true),
            6 => { let c = if coin(g) { 1.0 } else if coin(g) { 5.0 } else { 10.0 }; a = g.near(c); if coin(g) { a = -a; } }
            _ => panic!("range {k}"),
        },
        "lngamma" | "lngamma_sgn" | "gammastar" => match k {
            0 => a = g.rde(-30, 30, false),
            1 => a = g.ru() * 3.0,
            2 => { a = 1.0 + g.scaled(12, 20); if coin(g) { a += 1.0; } }
            3 => a = g.ru() * 0.5,
            4 => a = g.rde(-1074, 1023, false),
            5 => { a = special(i % NSPECIAL); if a < 0.0 { a = 0.25; } }
            6 => { a = g.ri(0, 40); a = -(a + 0.1 + 0.8 * g.ru()); }
            7 => { let c = if coin(g) { 0.5 } else if coin(g) { 0.02 } else if coin(g) { 10.0 } else { 0.99 }; a = g.near(c); }
            8 => a = g.ri(1, 400) / 2.0,
            9 => a = g.rd() * p2(-14),
            10 => a = -1.0 + g.rd() * p2(-14),
            _ => panic!("range {k}"),
        },
        "lnbeta" => match k {
            0 => { a = g.rde(-10, 14, false); b = g.rde(-10, 14, false); }
            1 => { a = g.ri(1, 200) / 2.0; b = g.ri(1, 200) / 2.0; }
            2 => { a = 0.5; b = g.ri(1, 100000) / 2.0; }
            3 => { a = g.ru(); b = g.ru(); }
            4 => { a = special(i % NSPECIAL); b = special((i / NSPECIAL) % NSPECIAL); if a < 0.0 { a = 0.25; } if b < 0.0 { b = 3.0; } }
            5 => { a = g.rde(-300, 300, false); b = g.rde(-300, 300, false); }
            _ => panic!("range {k}"),
        },
        "log_1plusx" | "log_1plusx_mx" => match k {
            0 => a = g.rde(-60, -1, true),
            1 => a = g.ru() * 1.5 - 1.0,
            2 => a = g.rde(-2, 60, false),
            3 => a = special(i % NSPECIAL),
            4 => { let c = if coin(g) { 0.5 } else if coin(g) { 7.4009597974140505e-04 } else { 2.4607833005759251e-03 }; a = g.near(c); if coin(g) { a = -a; } }
            _ => panic!("range {k}"),
        },
        "gamma_inc_q" | "gamma_inc_p" => match k {
            0 => { a = g.rde(-10, 12, false); b = a * (g.ru() * 3.0); }
            1 => { a = g.ri(1, 60) / 2.0; b = g.ru() * 80.0; }
            2 => { a = g.rde(19, 32, false); b = g.rd() * p2(-4); b = a + b * (1u64 << (g.next() % 16)) as f64; if b < 0.0 { b = a; } }
            3 => { a = g.rde(-40, -2, false); b = g.rde(-40, 3, false); }
            4 => { a = special(i % NSPECIAL); b = special((i / NSPECIAL) % NSPECIAL); }
            5 => { a = g.rde(-3, 18, false); b = g.rde(19, 30, false); }
            6 => { a = g.rde(-1000, 1000, false); b = g.rde(-1000, 1000, false); }
            7 => { a = g.rde(16, 24, false); b = a * (0.99 + 0.02 * g.ru()); }
            8 => { a = g.rde(0, 16, false); b = g.ru() * 2.0; b = a - b * (1u64 << (g.next() % 9)) as f64; if b < 0.0 { b = a * 0.75; } }
            9 => { a = g.rde(-3, 4, false); b = 15.0 + g.ru() * 10.0; }
            _ => panic!("range {k}"),
        },
        "exprel_n_cf" => match k {
            0 => { a = g.rde(16, 30, false); b = a * (0.99 + 0.02 * g.ru()); }
            1 => { a = g.rde(-4, 12, false); b = g.rde(-4, 12, true); }
            2 => { a = g.ri(1, 50); b = g.ru() * 100.0 - 50.0; }
            3 => { a = g.rde(0, 10, false); b = a * (10.0 + 100.0 * g.ru()); }
            _ => panic!("range {k}"),
        },
        "exp_err" => match k {
            0 => { a = g.ru() * 1500.0 - 750.0; b = g.rde(-60, 3, true); }
            1 => { let c = if coin(g) { 7.0978271289338397e+02 } else { -7.0839641853226408e+02 }; a = g.near(c); b = if coin(g) { 0.0 } else { g.rde(-60, -40, true) }; }
            2 => { a = special(i % NSPECIAL); b = special((i / NSPECIAL) % NSPECIAL); }
            _ => panic!("range {k}"),
        },
        _ => panic!("{f}"),
    }
    (a, b)
}

fn sf_part(f: &str, min: usize, per: usize) {
    let words = replay(&format!("sf_{f}"), min, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for i in 0..c.u("n") {
            let (a, b) = sf_in(f, &mut g, c.u("range"), i + c.u("n") * c.u("rep"));
            note(|| hx(&[a, b]));
            let mut e = Errors::default();
            let (mut sgn, mut plain) = (None, None);
            let (st, r): (Status, sf::SfResult) = match f {
                "erfc" => (Status::Success, sf::erfc_e(a)),
                "lngamma" => { let v = sf::lngamma_e(a, &mut e); plain = Some(sf::lngamma(a, &mut Errors::default())); v }
                "lngamma_sgn" => { let (st, r, s) = sf::lngamma_sgn_e(a, &mut e); sgn = Some(s); (st, r) }
                "gammastar" => sf::gammastar_e(a, &mut e),
                "lnbeta" => { let v = sf::lnbeta_e(a, b, &mut e); plain = Some(sf::lnbeta(a, b, &mut Errors::default())); v }
                "log_1plusx" => sf::log_1plusx_e(a, &mut e),
                "log_1plusx_mx" => sf::log_1plusx_mx_e(a, &mut e),
                "gamma_inc_q" => { let v = sf::gamma_inc_q_e(a, b, &mut e); plain = Some(sf::gamma_inc_q(a, b, &mut Errors::default())); v }
                "gamma_inc_p" => { let v = sf::gamma_inc_p_e(a, b, &mut e); plain = Some(sf::gamma_inc_p(a, b, &mut Errors::default())); v }
                "exprel_n_cf" => sf::exprel_n_cf_e(a, b, &mut e),
                "exp_err" => sf::exp_err_e(a, b, &mut e),
                _ => panic!("{f}"),
            };
            out.push(r.val.to_bits());
            out.push(r.err.to_bits());
            out.push(st.code() as i64 as u64);
            werr(&mut out, &e);
            if let Some(s) = sgn { out.push(s.to_bits()); }
            if let Some(p) = plain { out.push(p.to_bits()); }
        }
        out
    });
    assert!(words >= (min - 12) * 256 * per, "{words} words");
}
#[test] fn sf_erfc() { sf_part("erfc", 74, 5); }
#[test] fn sf_lngamma() { sf_part("lngamma", 122, 6); }
#[test] fn sf_lngamma_sgn() { sf_part("lngamma_sgn", 122, 6); }
#[test] fn sf_gammastar() { sf_part("gammastar", 122, 5); }
#[test] fn sf_lnbeta() { sf_part("lnbeta", 62, 6); }
#[test] fn sf_log_1plusx() { sf_part("log_1plusx", 50, 5); }
#[test] fn sf_log_1plusx_mx() { sf_part("log_1plusx_mx", 50, 5); }
#[test] fn sf_gamma_inc_q() { sf_part("gamma_inc_q", 110, 6); }
#[test] fn sf_gamma_inc_p() { sf_part("gamma_inc_p", 110, 6); }
#[test] fn sf_exprel_n_cf() { sf_part("exprel_n_cf", 48, 5); }
#[test] fn sf_exp_err() { sf_part("exp_err", 26, 5); }
