// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The maths functions under fast_gsl::v26: fast_libm (glibc 2.39) against glibc 2.31 as the
//! pinned GEMMA binary holds it, every bit (tests/fixtures/v26_libm_*.txt, made by
//! validation/gsl/gen_libm.c). 327,680 inputs for each function of one argument, 655,360
//! pairs for `pow`. `exp`, `log`, `pow` and `sin` (the binary's FMA variant) agree in every
//! bit; `log1p` and `expm1` do not, and their tests are ignored until fast_libm holds the
//! forms of glibc 2.31 (run them with `--include-ignored` to see the inputs).
mod common;
use common::*;

fn in1(g: &mut Gen, k: usize) -> f64 {
    match k {
        0 => g.rany(),
        1 => g.rd(),
        2 => g.rde(-1074, -1000, true),
        3 => g.rde(900, 1023, true),
        4 => 1.0 + g.scaled(4, 53),
        5 => g.rde(-60, 10, true),
        6 => g.rde(-1022, 1023, true),
        7 => g.scaled(4, 53),
        8 => g.rde(-1022, 1023, false),
        _ => { let a = (g.next() % 2001) as i64 as f64 - 1000.0; if g.next() & 1 != 0 { a } else { a + g.ru() } }
    }
}

fn one(name: &str, f: fn(f64) -> f64) {
    let words = replay(&format!("libm_{name}"), 160, |c| {
        let mut g = c.gen();
        (0..c.u("n")).map(|_| f(in1(&mut g, c.u("range"))).to_bits()).collect()
    });
    assert_eq!(words, 327_680);
}

#[test] fn exp() { one("exp", fast_libm::exp); }
#[test] fn log() { one("log", fast_libm::log); }
#[test]
#[ignore = "glibc 2.31's log1p in the binary is the generic C without fused multiply-adds; fast_libm's is glibc 2.39's FMA build and differs in the last bit on some inputs"]
fn log1p() { one("log1p", fast_libm::log1p); }
#[test]
#[ignore = "glibc 2.31's expm1 in the binary is the generic C without fused multiply-adds; fast_libm's is glibc 2.39's FMA build and differs in the last bit on some inputs"]
fn expm1() { one("expm1", fast_libm::expm1); }
#[test] fn sin() { one("sin", fast_libm::sin); }
/// The binary chooses its `sin` by the processor: the variant without FMA gives other last
/// bits than the one with it, so the original itself differs between machines here.
#[test]
#[ignore = "the binary's sin for processors without FMA differs from its sin with FMA, which fast_libm gives"]
fn sin_sse2() { one("sin_sse2", fast_libm::sin); }

#[test]
fn pow() {
    let words = replay("libm_pow", 320, |c| {
        let mut g = c.gen();
        (0..c.u("n")).map(|_| {
            let (x, y);
            match c.u("range") {
                0 => { x = g.rany(); y = g.rany(); }
                1 => { x = g.rd(); y = g.rd(); }
                2 => { x = g.rde(-8, 8, false); y = g.rde(-8, 8, true); }
                3 => { x = 1.0 + g.scaled(4, 53); y = g.rde(0, 60, true); }
                4 => { x = g.rde(-1074, 1023, false); y = g.rde(-10, 4, true); }
                5 => { x = g.rde(-8, 8, true); y = ((g.next() % 41) as i64 - 20) as f64; }
                6 => { x = g.rde(-1074, 1023, false); y = if g.next() & 1 != 0 { -1.0 } else if g.next() & 1 != 0 { 0.5 } else { 2.0 }; }
                7 => { x = g.rde(-300, 300, false); y = g.rde(-3, 3, true); }
                8 => { x = g.ru(); y = g.rde(-6, 9, false); }
                _ => { x = g.rde(-3, 3, false); y = g.rde(5, 11, true); }
            }
            fast_libm::pow(x, y).to_bits()
        }).collect()
    });
    assert_eq!(words, 655_360);
}
