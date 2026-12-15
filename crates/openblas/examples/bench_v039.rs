// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The kernels of `v039` that 0.26.0 rewrote, against their released forms (0.23.0,
//! `tests/common/released.rs`), on the shapes GEMMA's paths give them through GSL:
//!
//!   cargo run --release --manifest-path crates/openblas/Cargo.toml --example bench_v039 [portable]
//!
//! A released form that would run for minutes is timed on a part of the problem (fewer terms
//! or fewer rows: its time is linear in them) and its time scaled up; the line says so. The
//! released forms of v0334's routines are timed as they run on this processor (the copy built
//! for AVX2 and FMA where it has them); v039's were not built for them, as released. A
//! measurement, not a part of the library.
#![allow(clippy::all, dead_code)]
#[path = "../tests/common/released.rs"]
mod old;

use fast_openblas::v039 as ob;
use std::time::Instant;

fn v(n: usize, s: u64) -> Vec<f64> {
    let mut x = s.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 11) as f64 / 9007199254740992.0 - 0.5 }).collect()
}

/// Seconds of the fastest of `reps` runs.
fn time(reps: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps { let t = Instant::now(); f(); best = best.min(t.elapsed().as_secs_f64()); }
    best
}

fn secs(t: f64) -> String {
    if t >= 1.0 { format!("{t:.2} s") } else if t >= 1e-3 { format!("{:.2} ms", t * 1e3) } else { format!("{:.2} us", t * 1e6) }
}

fn line(what: &str, old: f64, new: f64, note: &str) {
    println!("{what:52} released {:>10}   new {:>10}   {:>6.1} x {note}", secs(old), secs(new), old / new);
}

fn main() {
    let portable = std::env::args().any(|a| a == "portable");
    let run = || {
        println!("path: {}", if fast_openblas::fma_path_in_use() { "AVX2 and FMA" } else { "portable" });
        // X X' (kin.rs: gsl_blas_dgemm(N, T) of an n x k block, OpenBLAS sees dgemm(T, N))
        for &(n, k, kold) in &[(500usize, 20000usize, 2000usize), (2000, 20000, 128)] {
            let x = v(n * k, 1);
            let mut c = vec![0.0; n * n];
            let tn = time(2, || ob::dgemm(b'T', b'N', n, n, k, 1.0, &x, k, &x, k, 1.0, &mut c, n));
            let to = time(1, || old::dgemm_hw(b'T', b'N', n, n, kold, 1.0, &x, k, &x, k, 1.0, &mut c, n)) * k as f64 / kold as f64;
            line(&format!("X X'   n = {n}, k = {k}"), to, tn, &format!("(released on k = {kold}, scaled)"));
        }
        // U'X (lmm.rs: gsl_blas_dgemm(T, N) of U (n x n) and X (n x 20000), OpenBLAS sees
        // dgemm(N, T, 20000, n, n))
        for &(n, cols, cold) in &[(500usize, 20000usize, 2000usize), (2000, 20000, 64)] {
            let (u, x) = (v(n * n, 2), v(n * cols, 3));
            let mut c = vec![0.0; n * cols];
            let tn = time(2, || ob::dgemm(b'N', b'T', cols, n, n, 1.0, &x, cols, &u, n, 0.0, &mut c, cols));
            let to = time(1, || old::dgemm_hw(b'N', b'T', cold, n, n, 1.0, &x, cols, &u, n, 0.0, &mut c, cols)) * cols as f64 / cold as f64;
            line(&format!("U'X    n = {n}, {cols} columns"), to, tn, &format!("(released on {cold} columns, scaled)"));
        }
        // the small products of the multivariate model
        for d in [2usize, 4, 6, 8, 10] {
            let (a, b) = (v(d * d, 4), v(d * d, 5));
            let mut c = vec![0.0; d * d];
            let reps = 20000;
            let tn = time(3, || for _ in 0..reps { ob::dgemm(b'N', b'N', d, d, d, 1.0, &a, d, &b, d, 0.0, &mut c, d) }) / reps as f64;
            let to = time(3, || for _ in 0..reps { old::dgemm_hw(b'N', b'N', d, d, d, 1.0, &a, d, &b, d, 0.0, &mut c, d) }) / reps as f64;
            line(&format!("dgemm {d} x {d} x {d} (per call)"), to, tn, "");
        }
        // the kernel of dsyrk as mvlmm.rs calls it (an order of 2 to 10, chunks of 256 terms)
        for d in [2usize, 6, 10] {
            let (a, b) = (v(d * 256, 6), v(d * 256, 7));
            let mut c = vec![0.0; d * d];
            let reps = 5000;
            let tn = time(3, || for _ in 0..reps { ob::gemm_kernel(d, d, 256, 1.0, &a, &b, &mut c, 0, d) }) / reps as f64;
            let to = time(3, || for _ in 0..reps { old::gemm_kernel(d, d, 256, 1.0, &a, &b, &mut c, 0, d) }) / reps as f64;
            line(&format!("gemm kernel {d} x {d} x 256 (dsyrk's chunk, per call)"), to, tn, "");
        }
        // dgemv of an n x n matrix, both forms; dsymv
        for n in [500usize, 2000] {
            let (a, x) = (v(n * n, 8), v(n, 9));
            let mut y = vec![0.0; n];
            let reps = if n == 500 { 200 } else { 20 };
            for t in [b'N', b'T'] {
                let tn = time(3, || for _ in 0..reps { ob::dgemv(t, n, n, 1.0, &a, n, &x, 0.5, &mut y) }) / reps as f64;
                let to = time(3, || for _ in 0..reps { old::dgemv_hw(t, n, n, 1.0, &a, n, &x, 0.5, &mut y) }) / reps as f64;
                line(&format!("dgemv {} {n} x {n} (per call)", t as char), to, tn, "");
            }
            let tn = time(3, || for _ in 0..reps { ob::dsymv_lower(n, 1.0, &a, n, &x, 0.5, &mut y) }) / reps as f64;
            let to = time(3, || for _ in 0..reps { old::dsymv_lower(n, 1.0, &a, n, &x, 0.5, &mut y) }) / reps as f64;
            line(&format!("dsymv lower {n} (per call)"), to, tn, "");
        }
        // ddot of a vector with every column of an n x n matrix stored by rows (step n)
        for n in [500usize, 2000] {
            let (a, x) = (v(n * n, 10), v(n, 11));
            let mut s = 0.0;
            let tn = time(3, || for j in 0..n { s += ob::ddot(n, &x, 1, &a[j..], n) });
            line(&format!("ddot n = {n}, step {n}, all {n} columns"), tn, tn, "(unchanged)");
            std::hint::black_box(s);
        }
    };
    if portable { fast_openblas::with_portable_path(run) } else { run() }
}
