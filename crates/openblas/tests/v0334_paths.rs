// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The level-1 and level-2 routines of fast_openblas::v0334 as they were before they chose
//! between a copy built for AVX2 and FMA and the portable one (release 0.16.0), kept here as
//! the reference: on fresh random inputs the routines of the library must give their bits on
//! both paths. The keys of tests/v0334*.rs are held against both paths as well. And `dnrm2`,
//! which runs on the x87 unit since 0.23.0, on both paths against its form of 0.22.0.
#![allow(clippy::all, dead_code)]
use fast_openblas::v0334 as ob;

mod old {
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

/// `ddot(n, x, incx, y, incy)` (kernel/x86_64/ddot.c with ddot_microk_haswell-2.c).
///
/// With both steps 1: the first `n & -16` elements in four accumulators of four doubles with
/// fused multiply-adds, folded (upper half onto lower half, 0+1, 2+3, their sum, the two
/// lanes); the rest added one product after the other. With another step: two accumulators,
/// `temp1 += m1 + m3` and `temp2 += m2 + m4` over groups of four products.
pub fn ddot(n: usize, x: &[f64], incx: usize, y: &[f64], incy: usize) -> f64 {
    if n == 0 { return 0.0; }
    if incx == 1 && incy == 1 {
        let n1 = n & !15;
        let mut dot = 0.0f64;
        if n1 > 0 {
            let mut acc = [[0.0f64; 4]; 4];
            let mut i = 0;
            while i < n1 {
                for (a, lanes) in acc.iter_mut().enumerate() {
                    let o = i + 4 * a;
                    for (l, v) in lanes.iter_mut().enumerate() { *v = fma(x[o + l], y[o + l], *v); }
                }
                i += 16;
            }
            let mut t = [[0.0f64; 2]; 4];
            for a in 0..4 { for l in 0..2 { t[a][l] = acc[a][l] + acc[a][l + 2]; } }
            let w0 = (t[0][0] + t[1][0]) + (t[2][0] + t[3][0]);
            let w1 = (t[0][1] + t[1][1]) + (t[2][1] + t[3][1]);
            dot = w0 + w1;
        }
        for i in n1..n { dot += y[i] * x[i]; }
        return dot;
    }
    let (mut t1, mut t2) = (0.0f64, 0.0f64);
    let n1 = n & !3;
    let (mut ix, mut iy, mut i) = (0, 0, 0);
    while i < n1 {
        let m1 = y[iy] * x[ix];
        let m2 = y[iy + incy] * x[ix + incx];
        let m3 = y[iy + 2 * incy] * x[ix + 2 * incx];
        let m4 = y[iy + 3 * incy] * x[ix + 3 * incx];
        ix += 4 * incx; iy += 4 * incy;
        t1 += m1 + m3;
        t2 += m2 + m4;
        i += 4;
    }
    while i < n { t1 += y[iy] * x[ix]; ix += incx; iy += incy; i += 1; }
    t1 + t2
}

/// `daxpy(n, alpha, x, incx, y, incy)`: `y += alpha * x` (kernel/x86_64/daxpy.c with
/// daxpy_microk_haswell-2.c). With both steps 1 the first `n & -16` elements with a fused
/// multiply-add, the rest with a product and a sum; with another step always the latter.
/// The interface returns at once for `alpha == 0`.
pub fn daxpy(n: usize, alpha: f64, x: &[f64], incx: usize, y: &mut [f64], incy: usize) {
    if n == 0 || alpha == 0.0 { return; }
    daxpy_k(n, alpha, x, incx, y, incy)
}

/// The kernel behind [`daxpy`], as the other routines of the library call it: also for
/// `alpha == 0`.
pub fn daxpy_k(n: usize, alpha: f64, x: &[f64], incx: usize, y: &mut [f64], incy: usize) {
    if n == 0 { return; }
    if incx == 1 && incy == 1 {
        let n1 = n & !15;
        for i in 0..n1 { y[i] = fma(alpha, x[i], y[i]); }
        for i in n1..n { y[i] += alpha * x[i]; }
        return;
    }
    let (mut ix, mut iy) = (0, 0);
    for _ in 0..n { y[iy] += alpha * x[ix]; ix += incx; iy += incy; }
}

// ---------------------------------------------------------------------------------------------
// gemv

/// The row blocks of the gemv kernels: at most `nbmax` rows each (a multiple of four), over
/// the first `m & -4` rows. Calls `f(first row, rows)` for each.
pub fn row_blocks(m: usize, nbmax: usize, mut f: impl FnMut(usize, usize)) {
    let m3 = m & 3;
    let mut m1 = (m & !3) as isize;
    let m2 = (m & (nbmax - 1)) - m3;
    let mut nb = nbmax;
    let mut r0 = 0;
    loop {
        m1 -= nb as isize;
        if m1 < 0 {
            if m2 == 0 { break; }
            nb = m2;
        }
        f(r0, nb);
        r0 += nb;
        if nb != nbmax { break; }
    }
}

macro_rules! gemv_impl {
    ($t:ty, $gemv:ident, $gemv_n:ident, $gemv_t:ident, $tail_n:ident, $tail_t:ident, $fused:expr) => {
        /// The last `m & 3` rows of `y += alpha * A x`: a sum over the columns for each row, with
        /// a product and a sum per term, in pairs of terms when the matrix has exactly these rows.
        fn $tail_n(m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], y: &mut [$t]) {
            let m3 = m & 3;
            if m3 == 0 { return; }
            let r0 = m - m3;
            let at = |r: usize, j: usize| a[r0 + r + j * lda];
            for r in 0..m3 {
                let mut temp: $t = 0.0;
                let mut j = 0;
                if lda == m3 {
                    let n4 = n & !3;
                    if m3 == 1 {
                        while j < n4 { temp += at(r, j) * x[j] + at(r, j + 1) * x[j + 1] + at(r, j + 2) * x[j + 2] + at(r, j + 3) * x[j + 3]; j += 4; }
                    } else {
                        while j < n4 {
                            temp += at(r, j) * x[j] + at(r, j + 1) * x[j + 1];
                            temp += at(r, j + 2) * x[j + 2] + at(r, j + 3) * x[j + 3];
                            j += 4;
                        }
                    }
                }
                while j < n { temp += at(r, j) * x[j]; j += 1; }
                y[r0 + r] += alpha * temp;
            }
        }

        /// The last `m & 3` rows of `y += alpha * A' x`.
        fn $tail_t(m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], y: &mut [$t]) {
            let m3 = m & 3;
            if m3 == 0 { return; }
            let r0 = m - m3;
            let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
            for j in 0..n {
                let c = &a[r0 + j * lda..];
                if $fused {
                    // this file of the library is compiled with contraction: the first product of
                    // a sum is fused with the sum, the second is not, the third is fused again
                    // with three rows the compiler's vector code fuses the first two products the
                    // other way round in some places: in the whole groups of four columns except a
                    // last odd group (when the matrix has more than these three rows), and in the
                    // first two of two or three columns left over
                    let groups = n >> 2;
                    let swapped = if j < (n & !3) { lda != 3 && !(groups & 1 == 1 && (j >> 2) == groups - 1) } else { n & 3 >= 2 && j - (n & !3) < 2 };
                    match m3 {
                        3 if swapped => y[j] += c[2].mul_add(xt[2], c[1].mul_add(xt[1], c[0] * xt[0])),
                        3 => y[j] += c[2].mul_add(xt[2], c[0].mul_add(xt[0], c[1] * xt[1])),
                        2 => y[j] += c[0].mul_add(xt[0], c[1] * xt[1]),
                        _ => y[j] = c[0].mul_add(xt[0], y[j]),
                    }
                } else {
                    match m3 {
                        3 => y[j] += c[0] * xt[0] + c[1] * xt[1] + c[2] * xt[2],
                        2 => y[j] += c[0] * xt[0] + c[1] * xt[1],
                        _ => y[j] += c[0] * xt[0],
                    }
                }
            }
        }

        /// `gemv(trans, m, n, alpha, A, lda, x, 1, beta, y, 1)` through the interface: `y` is
        /// scaled by `beta` first (set to zero for `beta == 0`), nothing more is done for
        /// `alpha == 0`. `trans` is `b'N'` or `b'T'`.
        pub fn $gemv(trans: u8, m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], beta: $t, y: &mut [$t]) {
            if m == 0 || n == 0 { return; }
            let leny = if trans == b'N' { m } else { n };
            if beta != 1.0 {
                if beta == 0.0 { for v in y[..leny].iter_mut() { *v = 0.0; } } else { for v in y[..leny].iter_mut() { *v *= beta; } }
            }
            if alpha == 0.0 { return; }
            if trans == b'N' { $gemv_n(m, n, alpha, a, lda, x, y) } else { $gemv_t(m, n, alpha, a, lda, x, y) }
        }
    };
}

gemv_impl!(f64, dgemv, dgemv_n, dgemv_t, dtail_n, dtail_t, true);
/// `y += alpha * A x` (kernel/x86_64/dgemv_n_4.c with dgemv_n_microk_haswell-4.c). Rows in
/// fours: the columns four at a time, `y += alpha * ((a0 x0 + a2 x2) + (a1 x1 + a3 x3))` with
/// the second product of each bracket and the last step fused; then two columns
/// (`y += alpha * (a0 x0 + a1 x1)`, the last step fused), then one (`y += a * (x alpha)`).
pub fn dgemv_n(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let mb = m & !3;
    let n4 = n & !3;
    for i in 0..mb {
        let at = |j: usize| a[i + j * lda];
        let mut yi = y[i];
        let mut j = 0;
        while j < n4 {
            let t4 = fma(at(j + 2), x[j + 2], at(j) * x[j]);
            let t5 = fma(at(j + 3), x[j + 3], at(j + 1) * x[j + 1]);
            yi = fma(alpha, t5 + t4, yi);
            j += 4;
        }
        if n & 2 != 0 {
            let s = at(j + 1) * x[j + 1] + at(j) * x[j];
            yi = fma(alpha, s, yi);
            j += 2;
        }
        if n & 1 != 0 { yi += at(j) * (x[j] * alpha); }
        y[i] = yi;
    }
    dtail_n(m, n, alpha, a, lda, x, y);
}

/// `y += alpha * A' x` (kernel/x86_64/dgemv_t_4.c with dgemv_t_microk_haswell-4.c). The rows
/// in blocks of at most 2048; within a block each column's dot product with `x` in four
/// accumulators by row modulo four (fused for the columns taken four at a time, a product and
/// a sum for the last one to three columns, where two columns use two accumulators), folded
/// as (0 + 2) + (1 + 3), times `alpha`, added to `y` (fused for those last columns: the C
/// code of this file is compiled with contraction, see also the last rows).
fn dgemv_t(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let n4 = n & !3;
    row_blocks(m, 2048, |r0, nb| {
        for j in 0..n4 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] = fma(c[i], x[r0 + i], acc[i & 3]); }
            let t = (acc[0] + acc[2]) + (acc[1] + acc[3]);
            y[j] += t * alpha;
        }
        let mut j = n4;
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let c = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f64; 2];
                for i in 0..nb { acc[i & 1] += c[i] * x[r0 + i]; }
                y[jj] = fma(acc[0] + acc[1], alpha, y[jj]);
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
            y[j] = fma((acc[0] + acc[2]) + (acc[1] + acc[3]), alpha, y[j]);
        }
    });
    dtail_t(m, n, alpha, a, lda, x, y);
}

/// `dnrm2` as it was up to release 0.22.0, on every platform: the 80-bit arithmetic of the
/// kernel in integers.
pub fn dnrm2(n: usize, x: &[f64], incx: usize) -> f64 {
    use fast_base::f80::F80;
    if n == 0 || incx == 0 { return 0.0; }
    let mut acc = [F80::from_f64(0.0); 4];
    let sq = |v: f64| { let e = F80::from_f64(v); e.mul_x87(e) };
    let n8 = n & !7;
    let mut ix = 0;
    for i in 0..n8 { acc[i & 3] = acc[i & 3].add(sq(x[ix])); ix += incx; }
    for _ in n8..n { acc[0] = acc[0].add(sq(x[ix])); ix += incx; }
    let s = acc[2].add(acc[0]).add(acc[1]);
    acc[3].add(s).sqrt().to_f64()
}

}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// a double with a random sign, mantissa and an exponent within 2^-8 .. 2^8
    fn d(&mut self) -> f64 {
        let u = self.next();
        let e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
        f64::from_bits((u & 0x800F_FFFF_FFFF_FFFF) | (e << 52))
    }
    fn v(&mut self, n: usize) -> Vec<f64> { (0..n).map(|_| self.d()).collect() }
    fn below(&mut self, n: usize) -> usize { (self.next() % n as u64) as usize }
}

fn seed() -> u64 {
    // fresh inputs on every run; FAST_OPENBLAS_SEED repeats one
    let s = std::env::var("FAST_OPENBLAS_SEED").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64);
    eprintln!("FAST_OPENBLAS_SEED={s}");
    s
}

fn bits(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }

#[test]
fn ddot_and_daxpy_as_before_on_both_paths() {
    let mut g = Rng(seed());
    let mut cases = 0;
    for round in 0..4000 {
        let n = if round < 600 { round % 200 } else if round % 50 == 0 { 20_000 + g.below(40_000) } else { g.below(3000) };
        let (ix, iy) = if round % 3 == 0 { (1 + g.below(3), 1 + g.below(3)) } else { (1, 1) };
        let (x, y) = (g.v(n * ix + 1), g.v(n * iy + 1));
        let al = if round % 97 == 0 { 0.0 } else { g.d() };
        let want = old::ddot(n, &x, ix, &y, iy).to_bits();
        assert_eq!(ob::ddot(n, &x, ix, &y, iy).to_bits(), want, "ddot n={n} incx={ix} incy={iy}");
        assert_eq!(fast_openblas::with_portable_path(|| ob::ddot(n, &x, ix, &y, iy)).to_bits(), want, "ddot, portable path, n={n} incx={ix} incy={iy}");
        let mut y0 = y.clone();
        old::daxpy(n, al, &x, ix, &mut y0, iy);
        let mut y1 = y.clone();
        ob::daxpy(n, al, &x, ix, &mut y1, iy);
        assert_eq!(bits(&y1), bits(&y0), "daxpy n={n} incx={ix} incy={iy}");
        let mut y2 = y.clone();
        fast_openblas::with_portable_path(|| ob::daxpy(n, al, &x, ix, &mut y2, iy));
        assert_eq!(bits(&y2), bits(&y0), "daxpy, portable path, n={n} incx={ix} incy={iy}");
        cases += 1;
    }
    assert_eq!(cases, 4000);
}

#[test]
fn dgemv_as_before_on_both_paths() {
    let mut g = Rng(seed() ^ 0x5bd1e995);
    for round in 0..1500 {
        let (m, n) = if round % 100 == 0 { (2000 + g.below(2500), 1 + g.below(12)) } else if round % 100 == 1 { (1 + g.below(12), 2000 + g.below(2500)) } else { (1 + g.below(70), 1 + g.below(70)) };
        let lda = m + if round % 4 == 0 { g.below(3) } else { 0 };
        let a = g.v(lda * n);
        let (al, be) = (if round % 89 == 0 { 0.0 } else { g.d() }, match round % 5 { 0 => 0.0, 1 => 1.0, _ => g.d() });
        for trans in [b'N', b'T'] {
            let (lx, ly) = if trans == b'N' { (n, m) } else { (m, n) };
            let (x, y) = (g.v(lx), g.v(ly));
            let mut y0 = y.clone();
            old::dgemv(trans, m, n, al, &a, lda, &x, be, &mut y0);
            let mut y1 = y.clone();
            ob::dgemv(trans, m, n, al, &a, lda, &x, be, &mut y1);
            assert_eq!(bits(&y1), bits(&y0), "dgemv {} m={m} n={n} lda={lda}", trans as char);
            let mut y2 = y.clone();
            fast_openblas::with_portable_path(|| ob::dgemv(trans, m, n, al, &a, lda, &x, be, &mut y2));
            assert_eq!(bits(&y2), bits(&y0), "dgemv {}, portable path, m={m} n={n} lda={lda}", trans as char);
        }
    }
}

/// A double of a kind: 0 random (2^-8 to 2^8); 1 near the largest; 2 near the smallest normal;
/// 3 subnormal or zero; 4 a signed zero; 5 a quiet NaN of any sign and payload; 6 a signalling
/// NaN; 7 an infinity of either sign.
fn special(g: &mut Rng, kind: usize) -> f64 {
    let sm = g.next() & 0x800F_FFFF_FFFF_FFFF;
    match kind {
        0 => g.d(),
        1 => f64::from_bits(sm | ((2046 - g.below(40) as u64) << 52)),
        2 => f64::from_bits(sm | ((1 + g.below(40) as u64) << 52)),
        3 => f64::from_bits(sm),
        4 => if g.next() & 1 == 1 { -0.0 } else { 0.0 },
        5 => f64::from_bits(0x7FF8_0000_0000_0000 | (sm & 0x8007_FFFF_FFFF_FFFF)),
        6 => f64::from_bits(0x7FF0_0000_0000_0001 | (sm & 0x8007_FFFF_FFFF_FFFF)),
        _ => if g.next() & 1 == 1 { f64::INFINITY } else { f64::NEG_INFINITY },
    }
}

/// `dnrm2` on the x87 unit (x86-64) and on the portable path gives the bits of `dnrm2` as it
/// was up to 0.22.0 (`old::dnrm2`): lengths 0 to 10^6, steps 1 to 4, values near overflow and
/// underflow, subnormal, zeros, NaNs (quiet and signalling, of any sign and payload),
/// infinities, and mixtures.
#[test]
fn dnrm2_on_both_paths() {
    let mut g = Rng(seed() ^ 0x2545F4914F6CDD1D);
    let mut nan = 0;
    for round in 0..6000 {
        let n = match round { 0..=79 => round, _ if round % 1000 == 0 => [1_000_000, 400_000, 123_457, 65_543, 8_191][round / 1000 - 1], _ if round % 40 == 0 => 1000 + g.below(20_000), _ => g.below(300) };
        let incx = if round % 3 == 0 { 1 + g.below(4) } else { 1 };
        let base = if round % 2 == 0 { 0 } else { g.below(5) };
        let mut x: Vec<f64> = (0..n * incx + 1).map(|_| special(&mut g, base)).collect();
        // a few elements of another kind, NaN and infinities among them
        if n > 0 && round % 4 != 0 {
            for _ in 0..1 + g.below(3) {
                let (i, k) = (g.below(n) * incx, g.below(8));
                x[i] = special(&mut g, k);
            }
        }
        let want = old::dnrm2(n, &x, incx);
        let a = ob::dnrm2(n, &x, incx);
        let b = fast_openblas::with_portable_path(|| ob::dnrm2(n, &x, incx));
        assert_eq!(a.to_bits(), want.to_bits(), "dnrm2 n={n} incx={incx} base={base}: {a:e} on the path in use, {want:e} as before");
        assert_eq!(b.to_bits(), want.to_bits(), "dnrm2, portable path, n={n} incx={incx} base={base}: {b:e}, {want:e} as before");
        if a.is_nan() { nan += 1; }
    }
    assert!(nan > 100, "only {nan} NaN results");
}

#[test]
fn the_portable_path_can_be_chosen() {
    assert!(!fast_openblas::with_portable_path(fast_openblas::x87_path_in_use));
    assert_eq!(fast_openblas::x87_path_in_use(), cfg!(target_arch = "x86_64"));
    assert!(!fast_openblas::with_portable_path(fast_openblas::fma_path_in_use));
    #[cfg(target_arch = "x86_64")]
    assert_eq!(fast_openblas::fma_path_in_use(), std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"));
}
