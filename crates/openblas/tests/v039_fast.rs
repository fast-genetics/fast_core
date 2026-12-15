// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The kernels of fast_openblas that release 0.26.0 rewrote to compute many elements at a
//! time (`dgemm` of v0334 and v039, the `gemm` kernel of v039's level-3 routines, `dgemv` of
//! v039 in both forms, `dsymv_lower`), against release 0.23.0: the released crate itself (a
//! dependency of the tests at its tag) for the routines it exports, run on its own path with
//! AVX2 and FMA and on its portable one, and the copy in `common/released.rs` for the `gemm`
//! kernel, which it does not export. A copy compiled here is not enough for the others: which
//! of two NaNs comes out of an operation depends on where the compiler puts its operands, and
//! Rust 1.89 placed them otherwise in the copy than in the crate. On fresh random inputs (finite numbers of many sizes, zeros of both signs,
//! infinities and NaNs; every transposition; steps; alpha and beta of 0, 1 and others), on the
//! path with AVX2 and FMA and on the portable one, every bit. `FAST_OPENBLAS_SEED` repeats a run.
#![allow(clippy::all, dead_code)]
use fast_openblas::{v0334, v039};

/// A call of release 0.23.0, on its path with AVX2 and FMA (where the processor has them) and
/// on its portable path.
fn released2<T>(f: impl Fn() -> T) -> (T, T) { (f(), released::with_portable_path(&f)) }

#[path = "common/released.rs"]
mod old;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
    /// A double of either sign with an exponent within 2^-20..2^20.
    fn d(&mut self) -> f64 {
        let u = self.next();
        let e = 1023 + ((u >> 52) & 0x7ff) % 41 - 20;
        f64::from_bits((u & 0x800F_FFFF_FFFF_FFFF) | (e << 52))
    }
    /// Values of a matrix: with `special`, one in about forty is a zero of either sign, an
    /// infinity or a NaN.
    fn v(&mut self, n: usize, special: bool) -> Vec<f64> {
        (0..n).map(|_| {
            if special && self.below(40) == 0 {
                [0.0, -0.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -0.0][self.below(7)]
            } else { self.d() }
        }).collect()
    }
    fn scalar(&mut self) -> f64 { [0.0, 1.0, -1.0, 0.5, self.d(), self.d()][self.below(6)] }
}

fn seed() -> u64 {
    // fresh inputs on every run; FAST_OPENBLAS_SEED repeats one
    let s = std::env::var("FAST_OPENBLAS_SEED").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    eprintln!("FAST_OPENBLAS_SEED={s}");
    s
}

fn bits(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }

/// The new form on both paths against the old one, on one input: `old_hw` is the result of the
/// released form on the path with AVX2 and FMA, `old` on the portable one.
fn both_paths(what: &str, s: u64, old: &[f64], new: impl FnMut() -> Vec<f64>) -> usize { both_paths2(what, s, old, old, new) }

fn both_paths2(what: &str, s: u64, old_hw: &[f64], old: &[f64], mut new: impl FnMut() -> Vec<f64>) -> usize {
    let a = new();
    if bits(&a) != bits(old_hw) {
        let old = old_hw;
        let i = (0..old.len()).find(|&i| old[i].to_bits() != a[i].to_bits()).unwrap_or(0);
        panic!("{what}: element {i} is {:e} ({:016x}), it was {:e} ({:016x}); FAST_OPENBLAS_SEED={s}", a[i], a[i].to_bits(), old[i], old[i].to_bits());
    }
    let b = fast_openblas::with_portable_path(&mut new);
    if bits(&b) != bits(old) {
        let i = (0..old.len()).find(|&i| old[i].to_bits() != b[i].to_bits()).unwrap_or(0);
        panic!("{what}, portable path: element {i} is {:e}, it was {:e}; FAST_OPENBLAS_SEED={s}", b[i], old[i]);
    }
    1
}

/// A dimension: small ones often, then some across the blocks of the kernels and the chunks of
/// the inner dimension.
fn dim(g: &mut Rng, big: bool) -> usize {
    match g.below(if big { 10 } else { 8 }) {
        0 => g.below(2),
        1..=4 => 1 + g.below(12),
        5..=6 => 1 + g.below(40),
        7 => 40 + g.below(100),
        _ => 128 + g.below(400),
    }
}

#[test]
fn dgemm_as_before_on_both_paths() {
    let s = seed();
    let mut g = Rng(s);
    let mut cases = 0;
    for round in 0..1500 {
        let big = round % 10 == 0;
        let (m, n) = (dim(&mut g, big), dim(&mut g, big));
        // the inner dimension across the chunks of 256 (and their halving) now and then
        let k = if round % 7 == 0 { 250 + g.below(600) } else { dim(&mut g, big) };
        let (ta, tb) = ([b'N', b'T'][g.below(2)], [b'N', b'T'][g.below(2)]);
        let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
        let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
        let (lda, ldb, ldc) = (ar.max(1) + g.below(3), br.max(1) + g.below(3), m.max(1) + g.below(3));
        let special = round % 3 == 0;
        let a = g.v(lda * ac.max(1), special);
        let b = g.v(ldb * bc.max(1), special);
        let c0 = g.v(ldc * n.max(1), special);
        let (alpha, beta) = (g.scalar(), g.scalar());
        let (want_hw, want) = released2(|| { let mut c = c0.clone(); released::v0334::dgemm(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut c, ldc); c });
        let what = format!("dgemm {}{} m={m} n={n} k={k} alpha={alpha} beta={beta}", ta as char, tb as char);
        cases += both_paths2(&what, s, &want_hw, &want, || { let mut c = c0.clone(); v0334::dgemm(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut c, ldc); c });
        cases += both_paths2(&what, s, &want_hw, &want, || { let mut c = c0.clone(); v039::dgemm(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut c, ldc); c });
    }
    eprintln!("dgemm: {cases} comparisons");
}

/// Columns of `B` past the blocks of 1,536 columns the kernel packs at a time.
#[test]
fn dgemm_wide_as_before() {
    let s = seed();
    let mut g = Rng(s ^ 0x1f2e3d4c);
    for &(m, n, k) in &[(9, 1601, 17), (17, 3075, 5), (130, 1537, 3)] {
        for (ta, tb) in [(b'N', b'N'), (b'T', b'T')] {
            let (ar, ac) = if ta == b'N' { (m, k) } else { (k, m) };
            let (br, bc) = if tb == b'N' { (k, n) } else { (n, k) };
            let (a, b, c0) = (g.v(ar * ac, true), g.v(br * bc, true), g.v(m * n, false));
            let (want_hw, want) = released2(|| { let mut c = c0.clone(); released::v0334::dgemm(ta, tb, m, n, k, 0.75, &a, ar, &b, br, -2.0, &mut c, m); c });
            both_paths2(&format!("dgemm m={m} n={n} k={k}"), s, &want_hw, &want, || { let mut c = c0.clone(); v039::dgemm(ta, tb, m, n, k, 0.75, &a, ar, &b, br, -2.0, &mut c, m); c });
        }
    }
}

/// The kernel of v039's level-3 routines (`dsyrk`, `dsyr2k`, `dtrmm` with the triangle on
/// the right), on packed operands and into a part of `C`.
#[test]
fn gemm_kernel_as_before_on_both_paths() {
    let s = seed();
    let mut g = Rng(s ^ 0x6a09e667);
    let mut cases = 0;
    for round in 0..1500 {
        let big = round % 10 == 0;
        let (m, n, k) = (dim(&mut g, big), dim(&mut g, big), if round % 9 == 0 { 256 } else { dim(&mut g, big) });
        let special = round % 3 == 0;
        let (sa, sb) = (g.v(m * k, special), g.v(n * k, special));
        let ldc = m + g.below(4);
        let off = g.below(3);
        let c0 = g.v(off + ldc * n.max(1), special);
        let alpha = g.scalar();
        let mut want = c0.clone();
        old::gemm_kernel(m, n, k, alpha, &sa, &sb, &mut want, off, ldc);
        cases += both_paths(&format!("gemm_kernel m={m} n={n} k={k} alpha={alpha}"), s, &want, || {
            let mut c = c0.clone(); v039::gemm_kernel(m, n, k, alpha, &sa, &sb, &mut c, off, ldc); c
        });
    }
    eprintln!("gemm_kernel: {cases} comparisons");
}

#[test]
fn dgemv_as_before_on_both_paths() {
    let s = seed();
    let mut g = Rng(s ^ 0x5bd1e995);
    let mut cases = 0;
    for round in 0..3000 {
        let big = round % 10 == 0;
        let m = if round % 50 == 0 { 2040 + g.below(4200) } else { dim(&mut g, big) };
        let n = dim(&mut g, big);
        let trans = [b'N', b'T'][g.below(2)];
        let lda = m.max(1) + g.below(3);
        let special = round % 3 == 0;
        let a = g.v(lda * n.max(1), special);
        let (lx, ly) = if trans == b'N' { (n, m) } else { (m, n) };
        let x = g.v(lx, special);
        let y0 = g.v(ly, special);
        let (alpha, beta) = (g.scalar(), g.scalar());
        let (want_hw, want) = released2(|| { let mut y = y0.clone(); released::v039::dgemv(trans, m, n, alpha, &a, lda, &x, beta, &mut y); y });
        let what = format!("dgemv {} m={m} n={n} lda={lda} alpha={alpha} beta={beta}", trans as char);
        cases += both_paths2(&what, s, &want_hw, &want, || { let mut y = y0.clone(); v039::dgemv(trans, m, n, alpha, &a, lda, &x, beta, &mut y); y });
        if trans == b'N' {
            cases += both_paths2(&format!("v0334 {what}"), s, &want_hw, &want, || { let mut y = y0.clone(); v0334::dgemv(trans, m, n, alpha, &a, lda, &x, beta, &mut y); y });
        } else {
            // with steps: the library copies the vectors and runs the same kernel
            let (ix, iy) = (1 + g.below(3), 1 + g.below(3));
            let xs: Vec<f64> = (0..lx * ix).map(|i| if i % ix == 0 { x[i / ix] } else { f64::NAN }).collect();
            let ys0: Vec<f64> = (0..ly * iy).map(|i| if i % iy == 0 { y0[i / iy] } else { -7.0 }).collect();
            let (wants_hw, wants) = released2(|| { let mut y = ys0.clone(); released::v039::dgemv_inc(trans, m, n, alpha, &a, lda, &xs, ix, beta, &mut y, iy); y });
            cases += both_paths2(&format!("{what} incx={ix} incy={iy}"), s, &wants_hw, &wants, || { let mut y = ys0.clone(); v039::dgemv_inc(trans, m, n, alpha, &a, lda, &xs, ix, beta, &mut y, iy); y });
        }
    }
    eprintln!("dgemv: {cases} comparisons");
}

#[test]
fn dsymv_lower_as_before_on_both_paths() {
    let s = seed();
    let mut g = Rng(s ^ 0x3c6ef372);
    let mut cases = 0;
    for round in 0..1500 {
        let n = dim(&mut g, round % 10 == 0);
        let lda = n.max(1) + g.below(3);
        let special = round % 3 == 0;
        let a = g.v(lda * n.max(1), special);
        let x = g.v(n, special);
        let y0 = g.v(n, special);
        let (alpha, beta) = (g.scalar(), g.scalar());
        let (want_hw, want) = released2(|| { let mut y = y0.clone(); released::v039::dsymv_lower(n, alpha, &a, lda, &x, beta, &mut y); y });
        cases += both_paths2(&format!("dsymv_lower n={n} lda={lda} alpha={alpha} beta={beta}"), s, &want_hw, &want, || {
            let mut y = y0.clone(); v039::dsymv_lower(n, alpha, &a, lda, &x, beta, &mut y); y
        });
    }
    eprintln!("dsymv_lower: {cases} comparisons");
}

/// The tests above can reach the path with AVX2 and FMA where the processor has it.
#[test]
fn the_paths_are_both_taken() {
    #[cfg(target_arch = "x86_64")]
    assert_eq!(fast_openblas::fma_path_in_use(), std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
    assert!(!fast_openblas::with_portable_path(fast_openblas::fma_path_in_use));
}
