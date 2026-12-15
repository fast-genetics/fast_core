// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Nanoseconds per element of `v0334::ddot`, `daxpy` and `dgemv` on the path chosen at run
//! time (AVX2 and FMA where the processor has them) and on the portable path, which is what
//! every call took up to release 0.16.0. A measurement, not a part of the library:
//!   cargo run --release --manifest-path crates/openblas/Cargo.toml --example bench_level1
use fast_openblas::v0334 as ob;
use std::hint::black_box;
use std::time::Instant;

fn time(mut f: impl FnMut()) -> f64 {
    // the best of five runs of at least 0.1 s each
    let mut reps = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..reps { f(); }
        if t.elapsed().as_secs_f64() > 0.1 { break; }
        reps *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..reps { f(); }
        best = best.min(t.elapsed().as_secs_f64() / reps as f64);
    }
    best * 1e9
}

fn main() {
    println!("the path chosen at run time uses AVX2 and FMA: {}", fast_openblas::fma_path_in_use());
    println!("{:8} {:>8} {:>14} {:>14} {:>7}", "routine", "n", "portable ns/el", "chosen ns/el", "ratio");
    for n in [50usize, 1000, 50_000] {
        let x: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 500.0 - 1.0).collect();
        let y: Vec<f64> = (0..n).map(|i| ((i * 104729) % 1000) as f64 / 500.0 - 1.0).collect();
        let mut sink = 0.0;
        let a = time(|| sink += fast_openblas::with_portable_path(|| ob::ddot(n, black_box(&x), 1, black_box(&y), 1)));
        let b = time(|| sink += ob::ddot(n, black_box(&x), 1, black_box(&y), 1));
        println!("{:8} {:8} {:14.3} {:14.3} {:7.1}", "ddot", n, a / n as f64, b / n as f64, a / b);
        let mut z = y.clone();
        let a = time(|| fast_openblas::with_portable_path(|| ob::daxpy(n, 1e-9, black_box(&x), 1, &mut z, 1)));
        let b = time(|| ob::daxpy(n, 1e-9, black_box(&x), 1, &mut z, 1));
        println!("{:8} {:8} {:14.3} {:14.3} {:7.1}", "daxpy", n, a / n as f64, b / n as f64, a / b);
        black_box(sink);
    }
    for (m, n) in [(50usize, 50usize), (1000, 50), (1000, 1000)] {
        let a: Vec<f64> = (0..m * n).map(|i| ((i * 7919) % 1000) as f64 / 500.0 - 1.0).collect();
        let x: Vec<f64> = (0..m.max(n)).map(|i| ((i * 104729) % 1000) as f64 / 500.0 - 1.0).collect();
        for trans in [b'N', b'T'] {
            let mut y = vec![0.0f64; m.max(n)];
            let p = time(|| fast_openblas::with_portable_path(|| ob::dgemv(trans, m, n, 1e-9, black_box(&a), m, &x, 1.0, &mut y)));
            let c = time(|| ob::dgemv(trans, m, n, 1e-9, black_box(&a), m, &x, 1.0, &mut y));
            let el = (m * n) as f64;
            println!("dgemv {}  {:4}x{:<4} {:13.3} {:14.3} {:7.1}", trans as char, m, n, p / el, c / el, p / c);
        }
    }
    let n = 256;
    let a: Vec<f64> = (0..n * n).map(|i| ((i * 7919) % 1000) as f64 / 500.0 - 1.0).collect();
    let mut c = vec![0.0f64; n * n];
    let p = time(|| fast_openblas::with_portable_path(|| ob::dgemm(b'N', b'N', n, n, n, 1e-9, black_box(&a), n, &a, n, 1.0, &mut c, n)));
    let h = time(|| ob::dgemm(b'N', b'N', n, n, n, 1e-9, black_box(&a), n, &a, n, 1.0, &mut c, n));
    let el = (n * n * n) as f64;
    println!("dgemm    {:4}^3    {:13.3} {:14.3} {:7.1}", n, p / el, h / el, p / h);
}
