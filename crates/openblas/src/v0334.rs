// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! OpenBLAS 0.3.34 with the kernels of its Haswell and Zen cores (the two give the same
//! bits), one thread: the routines that R, Armadillo and SuperLU call when they are linked to
//! it, each in its order of operations.
//!
//! What decides the bits of a routine is which parts of it are written as vector assembly
//! with fused multiply-adds and which are C compiled without them (the library's build does
//! not contract a product and a sum), in which order the partial sums are folded, and how a
//! routine cuts its work into blocks. Each function below says what it follows. The answer
//! key is `tests/fixtures/v0334_*.txt`, made by `validation/openblas/make_key_v0334.sh` from
//! the library itself.
//!
//! With more than one thread OpenBLAS splits long vectors and large products between the
//! threads and adds the parts, which gives other last bits; these functions are the result
//! of one thread (`OPENBLAS_NUM_THREADS=1`), and of any number of threads for the small
//! problems the library does not split (vectors of at most 10,000 elements for `dot`).
use fast_base::f80::F80;

pub use crate::v0330::sdot_haswell as sdot;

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
    if incx == 1 && incy == 1 {
        let n1 = n & !15;
        for i in 0..n1 { y[i] = fma(alpha, x[i], y[i]); }
        for i in n1..n { y[i] += alpha * x[i]; }
        return;
    }
    let (mut ix, mut iy) = (0, 0);
    for _ in 0..n { y[iy] += alpha * x[ix]; ix += incx; iy += incy; }
}

/// `dscal(n, alpha, x, incx)`: every element times `alpha` (also for `alpha == 0`, so that a
/// NaN stays one); nothing is done for `alpha == 1`.
pub fn dscal(n: usize, alpha: f64, x: &mut [f64], incx: usize) {
    if n == 0 || incx == 0 || alpha == 1.0 { return; }
    let mut ix = 0;
    for _ in 0..n { x[ix] *= alpha; ix += incx; }
}

/// `dnrm2(n, x, incx)` (kernel/x86_64/nrm2.S): the squares are summed on the x87 unit, in
/// 80-bit arithmetic, in four accumulators (element i goes to accumulator i mod 4 while whole
/// groups of eight last, the last `n mod 8` elements go to the first); the four are added as
/// ((a2 + a0) + a1) + a3, and the square root is taken in 80 bits and rounded to double.
/// There is no scaling: the squares do not overflow in 80 bits.
pub fn dnrm2(n: usize, x: &[f64], incx: usize) -> f64 {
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

// ---------------------------------------------------------------------------------------------
// gemv

/// The row blocks of the gemv kernels: at most `nbmax` rows each (a multiple of four), over
/// the first `m & -4` rows. Calls `f(first row, rows)` for each.
fn row_blocks(m: usize, nbmax: usize, mut f: impl FnMut(usize, usize)) {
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
gemv_impl!(f32, sgemv, sgemv_n, sgemv_t, stail_n, stail_t, false);

/// `y += alpha * A x` (kernel/x86_64/dgemv_n_4.c with dgemv_n_microk_haswell-4.c). Rows in
/// fours: the columns four at a time, `y += alpha * ((a0 x0 + a2 x2) + (a1 x1 + a3 x3))` with
/// the second product of each bracket and the last step fused; then two columns
/// (`y += alpha * (a0 x0 + a1 x1)`, the last step fused), then one (`y += a * (x alpha)`).
fn dgemv_n(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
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

/// `y += alpha * A x` in single precision (kernel/x86_64/sgemv_n_4.c with
/// sgemv_n_microk_haswell-4.c). The rows in blocks of at most 4096. The first `nb & 12` rows
/// of a block take the columns of a group in two fused chains (even and odd columns) and
/// then `y + (chains) * alpha` with a product and a sum; the other rows take one fused chain
/// over the group and a fused `y += alpha * chain`. Groups of eight columns, then four, then
/// two (`(y + a0 (x0 alpha)) + a1 (x1 alpha)`), then one.
fn sgemv_n(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    let n8 = n & !7;
    row_blocks(m, 4096, |r0, nb| {
        let head = nb & 12;
        for ii in 0..nb {
            let i = r0 + ii;
            let at = |j: usize| a[i + j * lda];
            let mut yi = y[i];
            let mut j = 0;
            let group = |j: usize, w: usize, yi: f32| -> f32 {
                if ii < head {
                    let (mut t4, mut t5) = (0.0f32, 0.0f32);
                    let mut k = 0;
                    while k < w { t4 = at(j + k).mul_add(x[j + k], t4); t5 = at(j + k + 1).mul_add(x[j + k + 1], t5); k += 2; }
                    yi + (t5 + t4) * alpha
                } else {
                    let mut acc = 0.0f32;
                    for k in 0..w { acc = at(j + k).mul_add(x[j + k], acc); }
                    alpha.mul_add(acc, yi)
                }
            };
            while j < n8 { yi = group(j, 8, yi); j += 8; }
            if n & 4 != 0 { yi = group(j, 4, yi); j += 4; }
            if n & 2 != 0 { yi = (yi + at(j) * (x[j] * alpha)) + at(j + 1) * (x[j + 1] * alpha); j += 2; }
            if n & 1 != 0 { yi += at(j) * (x[j] * alpha); }
            y[i] = yi;
        }
    });
    stail_n(m, n, alpha, a, lda, x, y);
}

/// `y += alpha * A' x` in single precision (kernel/x86_64/sgemv_t_4.c with
/// sgemv_t_microk_haswell-4.c). The rows in blocks of at most 4096; a block's first `nb & 4`
/// rows go to the first four of a column's accumulators, the rows after them to eight
/// accumulators in turn (fused, for the columns taken four at a time; the last one to three
/// columns use four accumulators with a product and a sum, the very last column two sets of
/// four in turn).
fn sgemv_t(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    let n4 = n & !3;
    row_blocks(m, 4096, |r0, nb| {
        let q = nb & 4;
        for j in 0..n4 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f32; 8];
            for i in 0..q { acc[i] = c[i].mul_add(x[r0 + i], acc[i]); }
            for i in q..nb { let l = (i - q) & 7; acc[l] = c[i].mul_add(x[r0 + i], acc[l]); }
            let h = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
            y[j] += ((h[0] + h[1]) + (h[2] + h[3])) * alpha;
        }
        let mut j = n4;
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let c = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f32; 4];
                for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
                y[jj] += ((acc[0] + acc[1]) + (acc[2] + acc[3])) * alpha;
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let (mut p, mut s) = ([0.0f32; 4], [0.0f32; 4]);
            for i in 0..q { p[i] += c[i] * x[r0 + i]; }
            for i in q..nb {
                let k = i - q;
                if (k >> 2) & 1 == 0 { p[k & 3] += c[i] * x[r0 + i]; } else { s[k & 3] += c[i] * x[r0 + i]; }
            }
            let h = [p[0] + s[0], p[1] + s[1], p[2] + s[2], p[3] + s[3]];
            y[j] += ((h[0] + h[1]) + (h[2] + h[3])) * alpha;
        }
    });
    stail_t(m, n, alpha, a, lda, x, y);
}
