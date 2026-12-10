// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_gsl::v26::roots against GSL 2.6 in the pinned GEMMA binary, every bit
//! (tests/fixtures/v26_brent.txt, v26_newton.txt, v26_test_interval.txt, v26_test_delta.txt,
//! made by validation/gsl/gen_roots.c, whose test functions are repeated here). After `set`
//! and after every `iterate` a case compares the code, the calls of the error handler so
//! far (those of the convergence test included), the root, the bracket, the solver's state, a hash of the points the function was
//! called at (so also the order and the number of the calls) and the code of the
//! convergence test.
mod common;
use common::*;
use fast_gsl::v26::roots::{self, Brent, Newton};
use fast_gsl::v26::Status;
use std::cell::Cell;

const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

fn eps(g: &mut Gen) -> f64 {
    let u = g.next() % 16;
    let k = (g.next() % 60) as i32;
    match u { 0 => 0.0, 1 => -p2(-k), 2 => NAN, _ => p2(-k) }
}
/// One call in the hash of the calls: a tag (1 f, 2 df, 3 fdf) and the bits of the point.
fn seen(acc: &Cell<u64>, tag: u64, x: f64) {
    let mut h = acc.get();
    for v in [tag, x.to_bits()] { for b in v.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); } }
    acc.set(h);
}
fn handler(calls: &mut u64, s: Status) -> u64 {
    if s != Status::Success && s != Status::Continue { *calls += 1; }
    s.code() as i64 as u64
}

fn bf(kind: usize, p: &[f64; 6], x: f64) -> f64 {
    match kind {
        0 => ((x + p[0]) * x + p[1]) * x + p[2],
        1 => p[0] / (x - p[1]) - p[2],
        2 => ((x * x) * (x * x)) * x - p[0],
        3 => if x < p[0] { -p[1] } else { p[1] },
        4 => p[0] * x + p[1],
        5 => p[0] / (x + p[3]) + p[1] / (x + p[4]) + p[2] / (x + p[5]) - 1.0,
        6 => if x > p[0] { if p[2] > 0.0 { f64::INFINITY } else { NAN } } else { x - p[1] },
        _ => ((x * x) * x - p[0]) * p[1],
    }
}

#[test]
fn brent() {
    let words = replay("brent", 2048, |c| {
        let mut g = c.gen();
        let kind = c.u("kind");
        let mut lo = g.rd();
        let t = g.rd().abs();
        let mut hi = lo + t;
        let r = lo + t * g.ru();
        let q: [f64; 6] = std::array::from_fn(|_| g.rd());
        let mut p = q;
        match kind {
            0 => p[2] = -(((r + p[0]) * r + p[1]) * r),
            1 => p[2] = p[0] / (r - p[1]),
            2 => p[0] = ((r * r) * (r * r)) * r,
            3 => p[0] = r,
            4 => p[1] = -(p[0] * r),
            5 => { p = q.map(f64::abs); lo = 0.0; hi = t * 64.0; }
            6 => { p[0] = r + t * 0.25; p[1] = r; }
            _ => { let k = (g.next() % 1000) as i32; p[0] = (r * r) * r; p[1] = p2(k); }
        }
        let mode = g.next() % 16;
        if mode == 0 { std::mem::swap(&mut lo, &mut hi); }
        if mode == 1 { hi = lo; }
        if mode == 2 { lo = r + t; hi = lo + t; }
        let niter = 1 + (g.next() % 60) as usize;
        let epsabs = eps(&mut g);
        let epsrel = eps(&mut g);
        let acc = Cell::new(0xcbf29ce484222325u64);
        let f = |x: f64| { seen(&acc, 1, x); bf(kind, &p, x) };
        let mut sv = Brent::new();
        let mut calls = 0u64;
        let mut out = Vec::new();
        for it in 0..=niter {
            let status = if it == 0 { sv.set(f, lo, hi) } else { sv.iterate(f) };
            out.push(handler(&mut calls, status));
            out.push(calls);
            out.extend(dw(&[sv.root(), sv.x_lower(), sv.x_upper()]));
            out.extend(dw(&sv.state()));
            out.push(acc.get());
            out.push(handler(&mut calls, roots::test_interval(sv.x_lower(), sv.x_upper(), epsabs, epsrel)));
        }
        out
    });
    assert!(words >= 2048 * 2 * 15, "{words} words");
}

fn nf(kind: usize, p: &[f64; 6], x: f64) -> f64 {
    match kind {
        0 => ((x + p[0]) * x + p[1]) * x + p[2],
        1 => p[0] / (x - p[1]) - p[2],
        2 => x * x - p[0],
        3 => p[0] / (x + p[3]) + p[1] / (x + p[4]) + p[2] / (x + p[5]) - 1.0,
        4 => p[0],
        5 => ((x * x) * x - p[0]) * p[1],
        _ => x * x + p[0],
    }
}
fn ndf(kind: usize, p: &[f64; 6], x: f64) -> f64 {
    match kind {
        0 => (3.0 * x + 2.0 * p[0]) * x + p[1],
        1 => -(p[0] / ((x - p[1]) * (x - p[1]))),
        2 => 2.0 * x,
        3 => -(p[0] / ((x + p[3]) * (x + p[3])) + p[1] / ((x + p[4]) * (x + p[4])) + p[2] / ((x + p[5]) * (x + p[5]))),
        4 => 0.0,
        5 => (3.0 * (x * x)) * p[1],
        _ => 2.0 * x,
    }
}

#[test]
fn newton() {
    let words = replay("newton", 1792, |c| {
        let mut g = c.gen();
        let kind = c.u("kind");
        let mut x0 = g.rd();
        let r = g.rd();
        let q: [f64; 6] = std::array::from_fn(|_| g.rd());
        let mut p = q;
        match kind {
            0 => p[2] = -(((r + p[0]) * r + p[1]) * r),
            1 => p[2] = p[0] / (r - p[1]),
            2 => { p[0] = r * r; if g.next() % 8 == 0 { x0 = 0.0; } }
            3 => p = q.map(f64::abs),
            4 => {}
            5 => { let k = (g.next() % 1000) as i32; p[0] = (r * r) * r; p[1] = p2(k); }
            _ => p[0] = q[0].abs(),
        }
        let niter = 1 + (g.next() % 40) as usize;
        let epsabs = eps(&mut g);
        let epsrel = eps(&mut g);
        let acc = Cell::new(0xcbf29ce484222325u64);
        let mut sv = Newton::new();
        let mut calls = 0u64;
        let mut prev = x0;
        let mut out = Vec::new();
        for it in 0..=niter {
            let status = if it == 0 {
                sv.set(|x| { seen(&acc, 1, x); nf(kind, &p, x) }, |x| { seen(&acc, 2, x); ndf(kind, &p, x) }, x0)
            } else {
                sv.iterate(|x| { seen(&acc, 3, x); (nf(kind, &p, x), ndf(kind, &p, x)) })
            };
            out.push(handler(&mut calls, status));
            out.push(calls);
            out.extend(dw(&[sv.root()]));
            out.extend(dw(&sv.state()));
            out.push(acc.get());
            out.push(handler(&mut calls, roots::test_delta(sv.root(), prev, epsabs, epsrel)));
            prev = sv.root();
        }
        out
    });
    assert!(words >= 1792 * 2 * 7, "{words} words");
}

fn special(i: u64) -> f64 {
    const S: [f64; 10] = [0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, 1e300, -1e300, 0.5, 2.0];
    match i % 13 { j @ 0..=9 => S[j as usize], 10 => f64::INFINITY, 11 => f64::NEG_INFINITY, _ => NAN }
}
fn pair(g: &mut Gen, k: usize) -> (f64, f64) {
    match k {
        0 => { let a = g.rd(); (a, g.rd()) }
        1 => { let a = g.rd(); let t = g.scaled(0, 60).abs(); (a, a + t) }
        2 => { let a = special(g.next()); (a, special(g.next())) }
        3 => { let a = g.rde(-30, 30, true); let t = g.rde(-60, 30, false); (a, a + t) }
        4 => { let a = g.rde(-1074, 1023, true); (a, g.rde(-1074, 1023, true)) }
        _ => { let a = g.rd(); (a, f64::from_bits(a.to_bits().wrapping_add(g.next() % 5).wrapping_sub(2))) }
    }
}
fn tests(part: &str, f: fn(f64, f64, f64, f64) -> Status) {
    let words = replay(part, 96, |c| {
        let mut g = c.gen();
        let mut out = Vec::new();
        for _ in 0..256 {
            let (a, b) = pair(&mut g, c.u("range"));
            let epsabs = eps(&mut g);
            let epsrel = eps(&mut g);
            note(|| hx(&[a, b, epsabs, epsrel]));
            let mut calls = 0;
            out.push(handler(&mut calls, f(a, b, epsabs, epsrel)));
            out.push(calls);
        }
        out
    });
    assert_eq!(words, 96 * 256 * 2);
}
#[test] fn test_interval() { tests("test_interval", roots::test_interval); }
#[test] fn test_delta() { tests("test_delta", roots::test_delta); }
