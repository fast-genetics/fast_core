// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! OpenBLAS 0.3.9 with the kernels of its Haswell core, one thread, as the static binary of
//! GEMMA 0.98.5 holds it (built by GCC 7.5.0, with the LAPACK 3.9.0 it bundles): the routines
//! GEMMA, GSL and LAPACK's `dsyevr` and `dsyev` call, each in its order of operations.
//!
//! The answer key is `tests/fixtures/v039_*.txt`, made from that binary itself by
//! `validation/openblas/make_key_v039.sh` (through `validation/pinned_gemma/inject.sh`).
//! Where a routine gives the bits of 0.3.34's (the key of 0.3.9 was run through
//! `v0334`), it is that function under this module's name; where it does not, it is written
//! here.
pub mod dense;
pub mod level3;
pub mod syev;
pub mod syevr;

pub use crate::v0334::{daxpy, ddot, dgemm, dnrm2, dtrsm_left};

/// The driver's blocks for this core: rows (`GEMM_P`), the inner dimension (`GEMM_Q`), columns
/// (`GEMM_R`), and the block of the triangular level-2 routines (`DTB_ENTRIES`).
const GEMM_P: usize = 512;
const GEMM_Q: usize = 256;
const GEMM_R: usize = 13824;
const DTB_ENTRIES: usize = 64;

/// `dscal(n, alpha, x, incx)` (kernel/x86_64/dscal.c): every element times `alpha`; for
/// `alpha == 0` every element becomes +0, whatever it was (0.3.34 multiplies, so that a NaN
/// stays one and a negative number gives -0).
pub fn dscal(n: usize, alpha: f64, x: &mut [f64], incx: usize) {
    if n == 0 || incx == 0 || alpha == 1.0 { return; }
    let mut ix = 0;
    if alpha == 0.0 { for _ in 0..n { x[ix] = 0.0; ix += incx; } return; }
    for _ in 0..n { x[ix] *= alpha; ix += incx; }
}

use crate::v0334::{daxpy_k, dgemv_n, row_blocks};

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

/// `dgemv(trans, m, n, alpha, A, lda, x, 1, beta, y, 1)` through the interface: `y` is scaled
/// by `beta` first (set to zero for `beta == 0`), nothing more is done for `alpha == 0`.
/// `trans` is `b'N'` or `b'T'`. Without transposition it is 0.3.34's routine; with it, the C
/// parts of kernel/x86_64/dgemv_t_4.c are not contracted in this build (they are in 0.3.34's).
pub fn dgemv(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if m == 0 || n == 0 { return; }
    let leny = if trans == b'N' { m } else { n };
    if beta != 1.0 {
        if beta == 0.0 { for v in y[..leny].iter_mut() { *v = 0.0; } } else { for v in y[..leny].iter_mut() { *v *= beta; } }
    }
    if alpha == 0.0 { return; }
    if trans == b'N' { dgemv_n(m, n, alpha, a, lda, x, y) } else { dgemv_t(m, n, alpha, a, lda, x, y) }
}

/// `y += alpha * A' x` (kernel/x86_64/dgemv_t_4.c with dgemv_t_microk_haswell-4.c). The rows
/// in blocks of at most 2048; within a block each column's dot product with `x`: for the
/// columns taken four at a time in four accumulators by row modulo four, fused, folded as
/// (0 + 2) + (1 + 3); for two columns left over in two accumulators with a product and a sum;
/// for one in four. Each times `alpha`, added to `y`, with a product and a sum. The last
/// `m & 3` rows are added to every `y` as a plain sum of products.
fn dgemv_t(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    if n > 0 && m >= 4 { assert!(a.len() >= (m & !3) + (n - 1) * lda && x.len() >= (m & !3) && y.len() >= n, "fast_openblas::v039::dgemv: a vector or the matrix is too short"); }
    // which of two NaNs comes out of an operation depends on how the compiler placed its
    // operands: where a NaN comes out, the released code from `y` as it was
    let save = y[..n].to_vec();
    #[cfg(target_arch = "x86_64")]
    if crate::hw_fma() {
        // SAFETY: the processor has the features; the lengths are checked above
        unsafe { dgemv_t_avx2(m, n, alpha, a, lda, x, y) };
    } else {
        dgemv_t_portable(m, n, alpha, a, lda, x, y);
    }
    #[cfg(not(target_arch = "x86_64"))]
    dgemv_t_portable(m, n, alpha, a, lda, x, y);
    dgemv_t_tail(m, n, alpha, a, lda, x, y);
    if y[..n].iter().any(|v| v.is_nan()) {
        y[..n].copy_from_slice(&save);
        dgemv_t_released(m, n, alpha, a, lda, x, y);
    }
}

/// [`dgemv_t`] as released (0.23.0 and before), built as it was (without the features of AVX2
/// and FMA): the reference the tests hold the new form to, and the form that decides the sign
/// of a NaN.
#[inline(never)]
fn dgemv_t_released(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 2048) {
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
                y[jj] += (acc[0] + acc[1]) * alpha;
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
            y[j] += ((acc[0] + acc[2]) + (acc[1] + acc[3])) * alpha;
        }
    }
    let m3 = m & 3;
    if m3 == 0 { return; }
    let r0 = m - m3;
    let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
    for j in 0..n {
        let c = &a[r0 + j * lda..];
        match m3 {
            3 => y[j] += c[0] * xt[0] + c[1] * xt[1] + c[2] * xt[2],
            2 => y[j] += c[0] * xt[0] + c[1] * xt[1],
            _ => y[j] += c[0] * xt[0],
        }
    }
}

/// The first `m & -4` rows of [`dgemv_t`], columns side by side: the lanes of a column's
/// accumulators are the four accumulators of the kernel.
fn dgemv_t_portable(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 2048) {
        let xb = &x[r0..r0 + nb];
        let mut j = 0;
        while j < n4 {
            let mut acc = [[0.0f64; 4]; 4];
            for (c, lanes) in acc.iter_mut().enumerate() {
                let col = &a[r0 + (j + c) * lda..r0 + (j + c) * lda + nb];
                for (cc, xx) in col.chunks_exact(4).zip(xb.chunks_exact(4)) {
                    for l in 0..4 { lanes[l] = fma(cc[l], xx[l], lanes[l]); }
                }
            }
            for (c, v) in acc.iter().enumerate() { y[j + c] += ((v[0] + v[2]) + (v[1] + v[3])) * alpha; }
            j += 4;
        }
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let col = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f64; 2];
                for (cc, xx) in col.chunks_exact(2).zip(xb.chunks_exact(2)) { acc[0] += cc[0] * xx[0]; acc[1] += cc[1] * xx[1]; }
                y[jj] += (acc[0] + acc[1]) * alpha;
            }
            j += 2;
        }
        if n & 1 != 0 {
            let col = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for (cc, xx) in col.chunks_exact(4).zip(xb.chunks_exact(4)) { for l in 0..4 { acc[l] += cc[l] * xx[l]; } }
            y[j] += ((acc[0] + acc[2]) + (acc[1] + acc[3])) * alpha;
        }
    }
}

/// [`dgemv_t_portable`] in the registers of AVX2, eight or four columns at a time.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dgemv_t_avx2(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn fold(v: __m256d) -> f64 {
        // (0 + 2) + (1 + 3)
        let s = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
        _mm_cvtsd_f64(s) + _mm_cvtsd_f64(_mm_unpackhi_pd(s, s))
    }
    let n4 = n & !3;
    let (pa, px) = (a.as_ptr(), x.as_ptr());
    for (r0, nb) in row_blocks(m, 2048) {
        let mut j = 0;
        while j + 8 <= n4 {
            let mut acc = [_mm256_setzero_pd(); 8];
            let mut i = 0;
            while i < nb {
                let xv = _mm256_loadu_pd(px.add(r0 + i));
                for (c, v) in acc.iter_mut().enumerate() { *v = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(r0 + i + (j + c) * lda)), xv, *v); }
                i += 4;
            }
            for (c, v) in acc.iter().enumerate() { y[j + c] += fold(*v) * alpha; }
            j += 8;
        }
        if j < n4 {
            let mut acc = [_mm256_setzero_pd(); 4];
            let mut i = 0;
            while i < nb {
                let xv = _mm256_loadu_pd(px.add(r0 + i));
                for (c, v) in acc.iter_mut().enumerate() { *v = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(r0 + i + (j + c) * lda)), xv, *v); }
                i += 4;
            }
            for (c, v) in acc.iter().enumerate() { y[j + c] += fold(*v) * alpha; }
            j += 4;
        }
        if n & 2 != 0 {
            let mut acc = [_mm_setzero_pd(); 2];
            let mut i = 0;
            while i < nb {
                let xv = _mm_loadu_pd(px.add(r0 + i));
                for (c, v) in acc.iter_mut().enumerate() { *v = _mm_add_pd(*v, _mm_mul_pd(_mm_loadu_pd(pa.add(r0 + i + (j + c) * lda)), xv)); }
                i += 2;
            }
            for (c, v) in acc.iter().enumerate() { y[j + c] += (_mm_cvtsd_f64(*v) + _mm_cvtsd_f64(_mm_unpackhi_pd(*v, *v))) * alpha; }
            j += 2;
        }
        if n & 1 != 0 {
            let mut acc = _mm256_setzero_pd();
            let mut i = 0;
            while i < nb {
                acc = _mm256_add_pd(acc, _mm256_mul_pd(_mm256_loadu_pd(pa.add(r0 + i + j * lda)), _mm256_loadu_pd(px.add(r0 + i))));
                i += 4;
            }
            y[j] += fold(acc) * alpha;
        }
    }
}

/// The last `m & 3` rows of [`dgemv_t`]: added to every `y` as a plain sum of products.
fn dgemv_t_tail(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let m3 = m & 3;
    if m3 == 0 { return; }
    let r0 = m - m3;
    let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
    for j in 0..n {
        let c = &a[r0 + j * lda..];
        match m3 {
            3 => y[j] += c[0] * xt[0] + c[1] * xt[1] + c[2] * xt[2],
            2 => y[j] += c[0] * xt[0] + c[1] * xt[1],
            _ => y[j] += c[0] * xt[0],
        }
    }
}

/// `dsymv('L', n, alpha, A, lda, x, 1, beta, y, 1)`: `y = alpha A x + beta y` from the lower
/// triangle of `A` (interface/symv.c, kernel/x86_64/dsymv_L.c with
/// dsymv_L_microk_haswell-2.c). `y` is scaled by `beta` first (set to +0 for `beta == 0`),
/// and nothing more is done for `alpha == 0`. The columns are taken four at a time: each
/// adds `alpha x[j]` times itself to `y` below the diagonal and gathers its own dot product
/// with `x` there, which is added to `y[j]` times `alpha` at the end. With at least twelve
/// rows below the first diagonal element of the four, the rows from the fourth below it to
/// the last whole four of the matrix are done with fused multiply-adds, the dot products in
/// four accumulators by row modulo four, folded as (0 + 2) + (1 + 3); everything else is a
/// product and a sum. The last `n mod 4` columns are done one at a time, plainly.
pub fn dsymv_lower(n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if n == 0 { return; }
    // which of two NaNs comes out of an operation depends on how the compiler placed its
    // operands: where a NaN comes out, the released code from `y` as it was
    let save = y[..n].to_vec();
    dsymv_lower_fast(n, alpha, a, lda, x, beta, y);
    if y[..n].iter().any(|v| v.is_nan()) {
        y[..n].copy_from_slice(&save);
        dsymv_lower_released(n, alpha, a, lda, x, beta, y);
    }
}

/// [`dsymv_lower`] with the fused rows of each group of four columns taken four at a time.
fn dsymv_lower_fast(n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if beta != 1.0 { dscal(n, beta, y, 1); }
    if alpha == 0.0 { return; }
    let m = n;
    let offset1 = n & !3;
    let mut j = 0;
    while j < offset1 {
        let tmp1 = [alpha * x[j], alpha * x[j + 1], alpha * x[j + 2], alpha * x[j + 3]];
        let mut tmp2 = [0.0f64; 4];
        let ap = |c: usize, i: usize| a[(j + c) * lda + i];
        for c in 0..4 { y[j + c] += tmp1[c] * ap(c, j + c); }
        for c in 0..3 {
            for i in j + c + 1..j + 4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        let fused_to = if m - (j + 1) >= 12 { (m & !3).max(j + 4) } else { j + 4 };
        if fused_to > j + 4 {
            let acc = symv_fused(j + 4, fused_to, &a[j * lda..], lda, &tmp1, x, y);
            for c in 0..4 { tmp2[c] += (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]); }
        }
        for i in fused_to..m {
            for c in 0..4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        for c in 0..4 { y[j + c] += alpha * tmp2[c]; }
        j += 4;
    }
    for j in offset1..n {
        let temp1 = alpha * x[j];
        let mut temp2 = 0.0f64;
        y[j] += temp1 * a[j * lda + j];
        for i in j + 1..m { y[i] += temp1 * a[j * lda + i]; temp2 += a[j * lda + i] * x[i]; }
        y[j] += alpha * temp2;
    }
}

/// [`dsymv_lower`] as released (0.23.0 and before), built as it was (without the features of
/// AVX2 and FMA): the reference the tests hold the new form to, and the form that decides the
/// sign of a NaN.
#[inline(never)]
fn dsymv_lower_released(n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if n == 0 { return; }
    if beta != 1.0 { dscal(n, beta, y, 1); }
    if alpha == 0.0 { return; }
    let m = n;
    let offset1 = n & !3;
    let mut j = 0;
    while j < offset1 {
        let tmp1 = [alpha * x[j], alpha * x[j + 1], alpha * x[j + 2], alpha * x[j + 3]];
        let mut tmp2 = [0.0f64; 4];
        let ap = |c: usize, i: usize| a[(j + c) * lda + i];
        for c in 0..4 { y[j + c] += tmp1[c] * ap(c, j + c); }
        for c in 0..3 {
            for i in j + c + 1..j + 4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        let fused_to = if m - (j + 1) >= 12 { (m & !3).max(j + 4) } else { j + 4 };
        if fused_to > j + 4 {
            let mut acc = [[0.0f64; 4]; 4];
            for i in j + 4..fused_to {
                let l = (i - (j + 4)) & 3;
                let mut yi = y[i];
                for c in 0..4 {
                    let v = ap(c, i);
                    yi = fma(tmp1[c], v, yi);
                    acc[c][l] = fma(x[i], v, acc[c][l]);
                }
                y[i] = yi;
            }
            for c in 0..4 { tmp2[c] += (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]); }
        }
        for i in fused_to..m {
            for c in 0..4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        for c in 0..4 { y[j + c] += alpha * tmp2[c]; }
        j += 4;
    }
    for j in offset1..n {
        let temp1 = alpha * x[j];
        let mut temp2 = 0.0f64;
        y[j] += temp1 * a[j * lda + j];
        for i in j + 1..m { y[i] += temp1 * a[j * lda + i]; temp2 += a[j * lda + i] * x[i]; }
        y[j] += alpha * temp2;
    }
}

/// The fused rows `lo..hi` of a group of four columns of [`dsymv_lower`] (`hi - lo` a
/// multiple of four; column `c` of the group is `a[c lda..]`): row `i` gets `tmp1[c]` times
/// its element of each column added, fused, and the dot product of column `c` with `x` is
/// gathered in the accumulator `(i - lo) mod 4`, fused. The four rows of a step are the lanes
/// of a register on x86-64 with AVX2 and FMA.
fn symv_fused(lo: usize, hi: usize, a: &[f64], lda: usize, tmp1: &[f64; 4], x: &[f64], y: &mut [f64]) -> [[f64; 4]; 4] {
    assert!(a.len() >= 3 * lda + hi && x.len() >= hi && y.len() >= hi && (hi - lo) % 4 == 0);
    #[cfg(target_arch = "x86_64")]
    if crate::hw_fma() {
        // SAFETY: the processor has the features; the lengths are checked above
        return unsafe { symv_fused_avx2(lo, hi, a, lda, tmp1, x, y) };
    }
    symv_fused_portable(lo, hi, a, lda, tmp1, x, y)
}

/// [`symv_fused`] with the lanes as arrays.
fn symv_fused_portable(lo: usize, hi: usize, a: &[f64], lda: usize, tmp1: &[f64; 4], x: &[f64], y: &mut [f64]) -> [[f64; 4]; 4] {
    let mut acc = [[0.0f64; 4]; 4];
    let mut i = lo;
    while i < hi {
        for l in 0..4 {
            let mut yi = y[i + l];
            for c in 0..4 {
                let v = a[c * lda + i + l];
                yi = fma(tmp1[c], v, yi);
                acc[c][l] = fma(x[i + l], v, acc[c][l]);
            }
            y[i + l] = yi;
        }
        i += 4;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn symv_fused_avx2(lo: usize, hi: usize, a: &[f64], lda: usize, tmp1: &[f64; 4], x: &[f64], y: &mut [f64]) -> [[f64; 4]; 4] {
    use std::arch::x86_64::*;
    let (pa, px, py) = (a.as_ptr(), x.as_ptr(), y.as_mut_ptr());
    let t = [_mm256_set1_pd(tmp1[0]), _mm256_set1_pd(tmp1[1]), _mm256_set1_pd(tmp1[2]), _mm256_set1_pd(tmp1[3])];
    let mut acc = [_mm256_setzero_pd(); 4];
    let mut i = lo;
    while i < hi {
        let xv = _mm256_loadu_pd(px.add(i));
        let mut yv = _mm256_loadu_pd(py.add(i));
        for c in 0..4 {
            let v = _mm256_loadu_pd(pa.add(c * lda + i));
            yv = _mm256_fmadd_pd(t[c], v, yv);
            acc[c] = _mm256_fmadd_pd(xv, v, acc[c]);
        }
        _mm256_storeu_pd(py.add(i), yv);
        i += 4;
    }
    let mut out = [[0.0f64; 4]; 4];
    for c in 0..4 { _mm256_storeu_pd(out[c].as_mut_ptr(), acc[c]); }
    out
}

/// `dsyr2('L', n, alpha, x, 1, y, 1, A, lda)`: `A += alpha x y' + alpha y x'` in the lower
/// triangle (interface/syr2.c, driver/level2/syr2_k.c): column `i` from the diagonal down
/// gets `alpha x[i]` times `y` and then `alpha y[i]` times `x`, each as the library's `axpy`
/// kernel does it (fused for the first whole sixteen elements of the column's part).
pub fn dsyr2_lower(n: usize, alpha: f64, x: &[f64], y: &[f64], a: &mut [f64], lda: usize) {
    if n == 0 || alpha == 0.0 { return; }
    for i in 0..n {
        let col = &mut a[i * lda + i..i * lda + n];
        daxpy_k(n - i, alpha * x[i], &y[i..], 1, col, 1);
        daxpy_k(n - i, alpha * y[i], &x[i..], 1, col, 1);
    }
}

/// `dger(m, n, alpha, x, 1, y, 1, A, lda)`: `A += alpha x y'` (interface/ger.c,
/// kernel/x86_64/dger.c, which has no vector kernel of its own for this core): column `j`
/// gets `alpha y[j]` times `x` by the `axpy` kernel.
pub fn dger(m: usize, n: usize, alpha: f64, x: &[f64], y: &[f64], a: &mut [f64], lda: usize) {
    if m == 0 || n == 0 || alpha == 0.0 { return; }
    for j in 0..n { daxpy_k(m, alpha * y[j], x, 1, &mut a[j * lda..j * lda + m], 1); }
}

// ---------------------------------------------------------------------------------------------
// the level-3 kernels on packed blocks: `sa` holds `m` rows of `k` values each, `sb` holds `n`
// columns of `k` values each

/// `GEMM_KERNEL(m, n, k, alpha, sa, sb, C)` (kernel/x86_64/dgemm_kernel_4x8_haswell.S):
/// `C += alpha sa sb`, every element summed over `k` in one accumulator with fused multiply-adds;
/// in the last column of an odd number of columns the rows in whole fours use four
/// accumulators (term l of the first `8 * (k / 8)` goes to accumulator l mod 4, the rest to
/// the first), added as (0 + 1) + (2 + 3).
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub fn gemm_kernel(m: usize, n: usize, k: usize, alpha: f64, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize) {
    use crate::gemmk::{gemm_acc, View};
    if m == 0 || n == 0 { return; }
    #[cfg(target_arch = "x86_64")]
    if m * n <= 16 && crate::hw_fma() {
        // a few elements: one after the other, without panels (a NaN: the released code)
        // SAFETY: the processor has the features
        if !unsafe { gemm_kernel_small_avx2(m, n, k, alpha, sa, sb, c, c0, ldc) } { gemm_kernel_released(m, n, k, alpha, sa, sb, c, c0, ldc, 0..m, 0..n); }
        return;
    }
    // tiles with a NaN in their result: the released loops over them (see crate::gemmk)
    for (i0, mr, j0, nr) in gemm_acc(m, n, k, alpha, View { s: sa, rs: k, cs: 1 }, View { s: sb, rs: k, cs: 1 }, c, c0, ldc) {
        gemm_kernel_released(m, n, k, alpha, sa, sb, c, c0, ldc, i0..i0 + mr, j0..j0 + nr);
    }
}

/// [`gemm_kernel`] of at most sixteen elements, each as the released code computes it, with
/// the processor's fused multiply-add. Writes nothing and returns `false` where a result is a
/// NaN.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_kernel_small_avx2(m: usize, n: usize, k: usize, alpha: f64, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize) -> bool {
    let (m4, l8) = (m & !3, k & !7);
    let mut out = [0.0f64; 16];
    for j in 0..n {
        let bcol = &sb[j * k..(j + 1) * k];
        let last_odd = n & 1 == 1 && j == n - 1;
        for i in 0..m {
            let arow = &sa[i * k..(i + 1) * k];
            let total = if last_odd && i < m4 {
                let mut acc = [0.0f64; 4];
                for l in 0..l8 { acc[l & 3] = fma(arow[l], bcol[l], acc[l & 3]); }
                for l in l8..k { acc[0] = fma(arow[l], bcol[l], acc[0]); }
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            } else {
                let mut acc = 0.0f64;
                for l in 0..k { acc = fma(arow[l], bcol[l], acc); }
                acc
            };
            let v = c[c0 + i + j * ldc] + alpha * total;
            if v.is_nan() { return false; }
            out[i + j * m] = v;
        }
    }
    for j in 0..n { for i in 0..m { c[c0 + i + j * ldc] = out[i + j * m]; } }
    true
}

/// The elements `rows` x `cols` of [`gemm_kernel`] as the released code (0.23.0 and before)
/// computed every element: its loops, restricted to the block, built as they were (without
/// the features of AVX2 and FMA, so with the C library's `fma`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gemm_kernel_released(m: usize, n: usize, k: usize, alpha: f64, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) {
    let (m4, l8) = (m & !3, k & !7);
    for j in cols {
        let bcol = &sb[j * k..(j + 1) * k];
        let last_odd = n & 1 == 1 && j == n - 1;
        for i in rows.clone() {
            let arow = &sa[i * k..(i + 1) * k];
            let total = if last_odd && i < m4 {
                let mut acc = [0.0f64; 4];
                for l in 0..l8 { acc[l & 3] = fma(arow[l], bcol[l], acc[l & 3]); }
                for l in l8..k { acc[0] = fma(arow[l], bcol[l], acc[0]); }
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            } else {
                let mut acc = 0.0f64;
                for l in 0..k { acc = fma(arow[l], bcol[l], acc); }
                acc
            };
            c[c0 + i + j * ldc] += alpha * total;
        }
    }
}

/// `TRMM_KERNEL(m, n, k, 1, sa, sb, C, offset)` for a triangular matrix on the right
/// (kernel/x86_64/dtrmm_kernel_4x8_haswell.c): `C = sa sb` where `sb` is a packed triangle.
/// The columns are taken eight at a time, then four, two, one; a block of `w` columns that
/// starts at column `off` sums over the terms `off..k` (`backwards`) or `0..off + w`. In a
/// block of eight the rows in whole fours use fused multiply-adds; everything else is a
/// product and a sum.
#[allow(clippy::too_many_arguments)]
fn trmm_kernel_right(m: usize, n: usize, k: usize, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize, backwards: bool) {
    let m4 = m & !3;
    let mut off = 0;
    while off < n {
        let left = n - off;
        let w = if left >= 8 { 8 } else if left & 4 != 0 { 4 } else if left & 2 != 0 { 2 } else { 1 };
        let (lo, hi) = if backwards { (off, k) } else { (0, off + w) };
        for j in off..off + w {
            let bcol = &sb[j * k..(j + 1) * k];
            for i in 0..m {
                let arow = &sa[i * k..(i + 1) * k];
                let mut acc = 0.0f64;
                if w == 8 && i < m4 { for l in lo..hi { acc = fma(arow[l], bcol[l], acc); } } else { for l in lo..hi { acc += arow[l] * bcol[l]; } }
                c[c0 + i + j * ldc] = acc;
            }
        }
        off += w;
    }
}

/// `dtrmm('R', uplo, trans, diag, m, n, alpha, A, lda, B, ldb)`: `B = alpha B op(A)` with a
/// triangular `A` on the right (interface/trsm.c, driver/level3/trmm_R.c). `B` is multiplied
/// by `alpha` first (set to zero for `alpha == 0`, and nothing more is done). The columns of
/// `A` are taken in blocks of 256: a block's own columns of `B` are replaced by the product
/// with its triangle (see the kernel above for the order of the terms), and the columns of `B`
/// that the block also reaches get its part added by the `gemm` kernel; the blocks go upwards
/// for lower `A` without transposition and upper `A` with it, downwards otherwise. `uplo` is
/// `b'U'` or `b'L'`, `trans` `b'N'` or `b'T'`, `diag` `b'U'` or `b'N'`. More than 13,824
/// columns are not ported.
#[allow(clippy::too_many_arguments)]
pub fn dtrmm_right(uplo: u8, trans: u8, diag: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v039::dtrmm_right: more than {GEMM_R} columns are not ported");
    if alpha != 1.0 {
        for j in 0..n { for v in b[j * ldb..j * ldb + m].iter_mut() { if alpha == 0.0 { *v = 0.0 } else { *v *= alpha } } }
        if alpha == 0.0 { return; }
    }
    let (upper, tr, unit) = (uplo == b'U', trans != b'N', diag == b'U');
    let op = |r: usize, c: usize| if tr { a[c + r * lda] } else { a[r + c * lda] };
    // op(A) is lower when A is lower and not transposed, or upper and transposed
    let lower = upper == tr;
    let starts: Vec<usize> = (0..n).step_by(GEMM_Q).collect();
    let order: Vec<usize> = if lower { starts } else { starts.into_iter().rev().collect() };
    for ls in order {
        let min_l = (n - ls).min(GEMM_Q);
        // the triangle of the block, packed: zeros on the other side, ones on a unit diagonal
        let mut tb = vec![0.0f64; min_l * min_l];
        for c in 0..min_l {
            for l in 0..min_l {
                tb[c * min_l + l] = if l == c { if unit { 1.0 } else { op(ls + l, ls + c) } } else if (l > c) == lower { op(ls + l, ls + c) } else { 0.0 };
            }
        }
        // the columns of B outside the block that the block reaches
        let (g0, gn) = if lower { (0, ls) } else { (ls + min_l, n - ls - min_l) };
        let mut gb = vec![0.0f64; gn * min_l];
        for j in 0..gn { for l in 0..min_l { gb[j * min_l + l] = op(ls + l, g0 + j); } }
        let mut is = 0;
        while is < m {
            let min_i = (m - is).min(GEMM_P);
            let mut sa = vec![0.0f64; min_i * min_l];
            for i in 0..min_i { for l in 0..min_l { sa[i * min_l + l] = b[is + i + (ls + l) * ldb]; } }
            if lower {
                gemm_kernel(min_i, gn, min_l, 1.0, &sa, &gb, b, is + g0 * ldb, ldb);
                trmm_kernel_right(min_i, min_l, min_l, &sa, &tb, b, is + ls * ldb, ldb, true);
            } else {
                trmm_kernel_right(min_i, min_l, min_l, &sa, &tb, b, is + ls * ldb, ldb, false);
                gemm_kernel(min_i, gn, min_l, 1.0, &sa, &gb, b, is + g0 * ldb, ldb);
            }
            is += min_i;
        }
    }
}

/// `dtrmv(uplo, trans, diag, n, A, lda, x, 1)`: `x = op(A) x` with a triangular `A`
/// (interface/trmv.c, driver/level2/trmv_U.c and trmv_L.c). In blocks of 64: without
/// transposition a block's part of `x` is first added, times the columns of the block outside
/// its triangle, to the part of `x` already done (`gemv`), then the triangle is applied column
/// by column (`axpy`, then the diagonal); with transposition each element of the block is its
/// diagonal term plus a `dot` with the rest of the block, and then the rows outside the block
/// are added (`gemv`).
pub fn dtrmv(uplo: u8, trans: u8, diag: u8, n: usize, a: &[f64], lda: usize, x: &mut [f64]) {
    if n == 0 { return; }
    let (upper, tr, unit) = (uplo == b'U', trans != b'N', diag == b'U');
    let m = n;
    if upper == !tr {
        // upper without transposition, lower with it: the blocks go upwards
        let mut is = 0;
        while is < m {
            let min_i = (m - is).min(DTB_ENTRIES);
            if !tr && is > 0 {
                let xb = x[is..is + min_i].to_vec();
                dgemv_n(is, min_i, 1.0, &a[is * lda..], lda, &xb, x);
            }
            for i in 0..min_i {
                let col = &a[is + (i + is) * lda..];
                if !tr && i > 0 { let t = x[is + i]; daxpy_k(i, t, col, 1, &mut x[is..is + i], 1); }
                if !unit { x[is + i] *= col[i]; }
                if tr && i < min_i - 1 { x[is + i] += ddot(min_i - i - 1, &col[i + 1..], 1, &x[is + i + 1..], 1); }
            }
            if tr && m - is > min_i {
                let xr = x[is + min_i..m].to_vec();
                dgemv_t(m - is - min_i, min_i, 1.0, &a[is + min_i + is * lda..], lda, &xr, &mut x[is..is + min_i]);
            }
            is += min_i;
        }
    } else {
        // lower without transposition, upper with it: the blocks go downwards
        let mut is = m;
        while is > 0 {
            let min_i = is.min(DTB_ENTRIES);
            if !tr && m - is > 0 {
                let xb = x[is - min_i..is].to_vec();
                dgemv_n(m - is, min_i, 1.0, &a[is + (is - min_i) * lda..], lda, &xb, &mut x[is..]);
            }
            for i in 0..min_i {
                let d = is - i - 1;
                if !tr && i > 0 { let t = x[d]; daxpy_k(i, t, &a[d + 1 + d * lda..], 1, &mut x[d + 1..d + 1 + i], 1); }
                if !unit { x[d] *= a[d + d * lda]; }
                if tr && i < min_i - 1 {
                    let r = min_i - i - 1;
                    x[d] += ddot(r, &a[d - r + d * lda..], 1, &x[d - r..], 1);
                }
            }
            if tr && is - min_i > 0 {
                let xr = x[..is - min_i].to_vec();
                dgemv_t(is - min_i, min_i, 1.0, &a[(is - min_i) * lda..], lda, &xr, &mut x[is - min_i..is]);
            }
            if is < DTB_ENTRIES { break; }
            is -= DTB_ENTRIES;
        }
    }
}

/// The row blocks of the symmetric level-3 drivers: 512 rows while at least 1,024 remain; a
/// remainder above 512 is halved, rounded up to a multiple of 32.
fn sym_row_block(left: usize) -> usize {
    if left >= 2 * GEMM_P { GEMM_P } else if left > GEMM_P { ((left / 2 + 31) / 32) * 32 } else { left }
}

/// `dsyr2k('L', trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`: the lower triangle of
/// `C = alpha A B' + alpha B A' + beta C` (`trans == b'N'`, `A` and `B` of `n` rows and `k`
/// columns) or of `alpha A' B + alpha B' A + beta C` (`b'T'`, `k` rows and `n` columns)
/// (interface/syr2k.c, driver/level3/level3_syr2k.c, syr2k_kernel.c). The lower triangle is
/// scaled by `beta` first, column by column. Then, for each chunk of the inner dimension (256
/// while at least 512 remain, a remainder above 256 halved), `A B'` is added and after it
/// `B A'`, each through the `gemm` kernel with `alpha`: a product, then a sum. Only the
/// diagonal blocks of 32 (counted within each block of rows) differ: there both products of
/// the block are formed first, from zero, and the element gets their sum, in the pass of
/// `A B'`. More than 13,824 columns are not ported.
#[allow(clippy::too_many_arguments)]
pub fn dsyr2k_lower(trans: u8, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v039::dsyr2k_lower: an order above {GEMM_R} is not ported");
    if beta != 1.0 { for j in 0..n { dscal(n - j, beta, &mut c[j * ldc + j..j * ldc + n], 1); } }
    if k == 0 || alpha == 0.0 { return; }
    let tr = trans != b'N';
    let mut ls = 0;
    while ls < k {
        let mut min_l = k - ls;
        if min_l >= 2 * GEMM_Q { min_l = GEMM_Q; } else if min_l > GEMM_Q { min_l = (min_l + 1) / 2; }
        let pack = |x: &[f64], ld: usize| {
            let mut p = vec![0.0f64; n * min_l];
            for i in 0..n { for l in 0..min_l { p[i * min_l + l] = if tr { x[ls + l + i * ld] } else { x[i + (ls + l) * ld] }; } }
            p
        };
        let (pa, pb) = (pack(a, lda), pack(b, ldb));
        for pass in 0..2 {
            let (p, q, flag) = if pass == 0 { (&pa, &pb, true) } else { (&pb, &pa, false) };
            let mut is = 0;
            while is < n {
                let min_i = sym_row_block(n - is);
                let (sa, sb) = (&p[is * min_l..(is + min_i) * min_l], &q[is * min_l..(is + min_i) * min_l]);
                // the square on the diagonal, in blocks of 32
                let mut lp = 0;
                while lp < min_i {
                    let nn = (min_i - lp).min(32);
                    if flag {
                        let mut sub = vec![0.0f64; nn * nn];
                        gemm_kernel(nn, nn, min_l, alpha, &sa[lp * min_l..], &sb[lp * min_l..], &mut sub, 0, nn);
                        for j in 0..nn { for i in j..nn { c[is + lp + i + (is + lp + j) * ldc] += sub[i + j * nn] + sub[j + i * nn]; } }
                    }
                    gemm_kernel(min_i - lp - nn, nn, min_l, alpha, &sa[(lp + nn) * min_l..], &sb[lp * min_l..], c, is + lp + nn + (is + lp) * ldc, ldc);
                    lp += nn;
                }
                // the columns to the left of the block of rows
                gemm_kernel(min_i, is, min_l, alpha, sa, q, c, is, ldc);
                is += min_i;
            }
        }
        ls += min_l;
    }
}
pub mod stemr;

/// `dgemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy)` with positive steps of any
/// size (kernel/x86_64/dgemv_n_4.c and dgemv_t_4.c). With both steps 1 it is [`dgemv`]. With
/// transposition the steps change nothing in the arithmetic. Without it they do: with a step
/// in `x`, the one to three columns left over after the groups of four are taken one at a
/// time (`y += a * (x alpha)` each) and the last `m mod 4` rows are always plain sums; with a
/// step in `y`, the rows in whole fours are summed from zero and then added to `y`.
#[allow(clippy::too_many_arguments)]
pub fn dgemv_inc(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], incx: usize, beta: f64, y: &mut [f64], incy: usize) {
    if incx == 1 && incy == 1 { return dgemv(trans, m, n, alpha, a, lda, x, beta, y); }
    if m == 0 || n == 0 { return; }
    let (lenx, leny) = if trans == b'N' { (n, m) } else { (m, n) };
    if beta != 1.0 {
        for i in 0..leny { if beta == 0.0 { y[i * incy] = 0.0 } else { y[i * incy] *= beta } }
    }
    if alpha == 0.0 { return; }
    if trans != b'N' {
        let xc: Vec<f64> = (0..lenx).map(|i| x[i * incx]).collect();
        let mut yc: Vec<f64> = (0..leny).map(|i| y[i * incy]).collect();
        dgemv_t(m, n, alpha, a, lda, &xc, &mut yc);
        for i in 0..leny { y[i * incy] = yc[i]; }
        return;
    }
    let xs = |j: usize| x[j * incx];
    let (mb, n4) = (m & !3, n & !3);
    for i in 0..mb {
        let at = |j: usize| a[i + j * lda];
        let mut yi = if incy == 1 { y[i] } else { 0.0 };
        let mut j = 0;
        while j < n4 {
            let t4 = fma(at(j + 2), xs(j + 2), at(j) * xs(j));
            let t5 = fma(at(j + 3), xs(j + 3), at(j + 1) * xs(j + 1));
            yi = fma(alpha, t5 + t4, yi);
            j += 4;
        }
        if incx == 1 {
            if n & 2 != 0 {
                let s = at(j + 1) * xs(j + 1) + at(j) * xs(j);
                yi = fma(alpha, s, yi);
                j += 2;
            }
            if n & 1 != 0 { yi += at(j) * (xs(j) * alpha); }
        } else {
            while j < n { yi += at(j) * (xs(j) * alpha); j += 1; }
        }
        if incy == 1 { y[i] = yi } else { y[i * incy] += yi }
    }
    let m3 = m & 3;
    for i in mb..m {
        let at = |j: usize| a[i + j * lda];
        let mut temp = 0.0f64;
        let mut j = 0;
        if lda == m3 && incx == 1 {
            // the matrix has exactly these rows: the terms in pairs (in fours for one row)
            while j < n4 {
                if m3 == 1 {
                    temp += at(j) * xs(j) + at(j + 1) * xs(j + 1) + at(j + 2) * xs(j + 2) + at(j + 3) * xs(j + 3);
                } else {
                    temp += at(j) * xs(j) + at(j + 1) * xs(j + 1);
                    temp += at(j + 2) * xs(j + 2) + at(j + 3) * xs(j + 3);
                }
                j += 4;
            }
        }
        while j < n { temp += at(j) * xs(j); j += 1; }
        y[i * incy] += alpha * temp;
    }
}
