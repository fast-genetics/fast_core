// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Milliseconds per call of `v0334::dnrm2` at n = 400,000 on the x87 unit (x86-64, since
//! 0.23.0) and on the portable path (the 80-bit arithmetic in integers, which every call took
//! before). A measurement, not a part of the library:
//!   cargo run --release --manifest-path crates/openblas/Cargo.toml --example bench_dnrm2
use fast_openblas::v0334 as ob;
use std::hint::black_box;
use std::time::Instant;

fn time(mut f: impl FnMut()) -> f64 {
    // the best of five runs of at least 0.2 s each
    let mut reps = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..reps { f(); }
        if t.elapsed().as_secs_f64() > 0.2 { break; }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps { f(); }
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best * 1e3
}

fn main() {
    println!("dnrm2 runs on the x87 unit: {}", fast_openblas::x87_path_in_use());
    println!("{:>8} {:>5} {:>16} {:>16} {:>7}", "n", "incx", "portable ms/call", "x87 ms/call", "ratio");
    for (n, incx) in [(400_000usize, 1usize), (400_000, 2), (1000, 1)] {
        let x: Vec<f64> = (0..n * incx).map(|i| ((i * 7919) % 1000) as f64 / 500.0 - 1.0).collect();
        let mut sink = 0.0;
        let a = time(|| sink += fast_openblas::with_portable_path(|| ob::dnrm2(n, black_box(&x), incx)));
        let b = time(|| sink += ob::dnrm2(n, black_box(&x), incx));
        println!("{:8} {:5} {:16.4} {:16.4} {:7.1}", n, incx, a, b, a / b);
        black_box(sink);
    }
}
