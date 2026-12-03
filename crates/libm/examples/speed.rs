// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Nanoseconds per call of the port and of the platform's C library (std's methods):
//!   cargo run --release -p fast_libm --example speed
use std::hint::black_box;
use std::time::Instant;

fn time(n: usize, xs: &[f64], f: &dyn Fn(f64) -> f64) -> f64 {
    let t = Instant::now();
    let mut s = 0.0;
    for _ in 0..n / xs.len() { for &x in xs { s += f(black_box(x)); } }
    black_box(s);
    t.elapsed().as_nanos() as f64 / n as f64
}

fn main() {
    let xs: Vec<f64> = (0..4096).map(|i| 0.001 + (i as f64) * 0.00731).collect();
    let n = 40_000_000;
    let rows: [(&str, &dyn Fn(f64) -> f64, &dyn Fn(f64) -> f64); 10] = [
        ("exp", &fast_libm::exp, &f64::exp), ("log", &fast_libm::log, &f64::ln), ("log2", &fast_libm::log2, &f64::log2),
        ("pow", &|x| fast_libm::pow(x, 1.37), &|x: f64| x.powf(1.37)), ("log1p", &fast_libm::log1p, &f64::ln_1p),
        ("expm1", &fast_libm::expm1, &f64::exp_m1), ("sin", &fast_libm::sin, &f64::sin), ("cos", &fast_libm::cos, &f64::cos), 
        ("acos", &|x| fast_libm::acos(x * 0.0333), &|x: f64| (x * 0.0333).acos()),
        ("lgamma", &fast_libm::lgamma, &|x| fast_libm::lgamma(x)),
    ];
    for (name, port, sys) in rows {
        println!("{name:7} port {:5.2} ns   system {:5.2} ns", time(n, &xs, port), time(n, &xs, sys));
    }
}
