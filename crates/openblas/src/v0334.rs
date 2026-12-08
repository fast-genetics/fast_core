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

// ---------------------------------------------------------------------------------------------
// gemm

/// The chunks into which the level-3 driver (driver/level3/level3.c) cuts the inner dimension
/// `k`: `q` at a time while at least `2 q` remain; a remainder between `q` and `2 q` is halved
/// (rounded up to a multiple of `unroll`).
fn k_chunks(k: usize, q: usize, unroll: usize, mut f: impl FnMut(usize, usize)) {
    let mut ls = 0;
    while ls < k {
        let mut min_l = k - ls;
        if min_l >= 2 * q { min_l = q; } else if min_l > q { min_l = ((min_l / 2 + unroll - 1) / unroll) * unroll; }
        f(ls, min_l);
        ls += min_l;
    }
}

/// The row blocks of the level-3 driver: `p` rows at a time while at least `2 p` remain; a
/// remainder between `p` and `2 p` is halved (rounded up to a multiple of `unroll`).
fn row_chunks(m: usize, p: usize, unroll: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut is = 0;
    while is < m {
        let mut min_i = m - is;
        if min_i >= 2 * p { min_i = p; } else if min_i > p { min_i = ((min_i / 2 + unroll - 1) / unroll) * unroll; }
        v.push((is, min_i));
        is += min_i;
    }
    v
}

fn beta_step<T: Copy + PartialEq + std::ops::MulAssign + From<f32>>(m: usize, n: usize, beta: T, c: &mut [T], ldc: usize) {
    if beta == T::from(1.0) { return; }
    for j in 0..n {
        let col = &mut c[j * ldc..j * ldc + m];
        if beta == T::from(0.0) { for v in col.iter_mut() { *v = T::from(0.0); } } else { for v in col.iter_mut() { *v *= beta; } }
    }
}

/// `dgemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`:
/// `C = alpha op(A) op(B) + beta C`, with one thread (interface/gemm.c, driver/level3/level3.c
/// and kernel/x86_64/dgemm_kernel_4x8_haswell.S). `C` is scaled by `beta` first (set to zero
/// for `beta == 0`). Then, for each chunk of the inner dimension in turn, every element of
/// the product is summed over the chunk in one accumulator with fused multiply-adds,
/// multiplied by `alpha` and added to `C` (a product and a sum). One place differs: in the
/// last column of an odd number of columns, the rows in whole fours use four accumulators
/// (term l of the first `8 * (chunk / 8)` terms goes to accumulator l mod 4, the rest to the
/// first), added as (0 + 1) + (2 + 3). `transa` and `transb` are `b'N'` or `b'T'`.
#[allow(clippy::too_many_arguments)]
pub fn dgemm(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 { return; }
    beta_step(m, n, beta, c, ldc);
    if k == 0 || alpha == 0.0 { return; }
    let (ta, tb) = (transa != b'N', transb != b'N');
    let m4 = m & !3;
    k_chunks(k, 256, 4, |ls, min_l| {
        let mut bcol = vec![0.0f64; min_l];
        let mut arow = vec![0.0f64; min_l];
        let l8 = min_l & !7;
        for j in 0..n {
            for l in 0..min_l { bcol[l] = if tb { b[j + (ls + l) * ldb] } else { b[ls + l + j * ldb] }; }
            let last_odd = n & 1 == 1 && j == n - 1;
            for i in 0..m {
                for l in 0..min_l { arow[l] = if ta { a[ls + l + i * lda] } else { a[i + (ls + l) * lda] }; }
                let total = if last_odd && i < m4 {
                    let mut acc = [0.0f64; 4];
                    for l in 0..l8 { acc[l & 3] = fma(arow[l], bcol[l], acc[l & 3]); }
                    for l in l8..min_l { acc[0] = fma(arow[l], bcol[l], acc[0]); }
                    (acc[0] + acc[1]) + (acc[2] + acc[3])
                } else {
                    let mut acc = 0.0f64;
                    for l in 0..min_l { acc = fma(arow[l], bcol[l], acc); }
                    acc
                };
                c[i + j * ldc] += alpha * total;
            }
        }
    });
}

/// `sgemm(...)`: as [`dgemm`] in single precision (kernel/x86_64/sgemm_kernel_8x4_haswell_2.c),
/// where the last step is fused (`C = alpha * sum + C` in one operation) and the places with
/// more than one accumulator are others. The kernel takes the columns it is given twelve at a
/// time, then eight, four, two, one, and the rows eight at a time, then four, two, one. Two
/// accumulators (even and odd terms of the first `8 * (chunk / 8)`, the rest to the first)
/// are used for a group of eight rows in a block of four columns, and in a block of twelve
/// columns with at least sixteen rows for the first group of eight rows in the left six
/// columns and for the last group of eight rows in the left six (an even number of groups)
/// or the right six (an odd number). The driver hands the first block of rows its columns
/// in pieces of twelve and then of four, later blocks of rows all columns at once, so the
/// place of a block of four columns depends on the block of rows.
#[allow(clippy::too_many_arguments)]
pub fn sgemm(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    if m == 0 || n == 0 { return; }
    beta_step(m, n, beta, c, ldc);
    if k == 0 || alpha == 0.0 { return; }
    let (ta, tb) = (transa != b'N', transb != b'N');
    // the kind of column block each column is in: 12 (with its place in the block), 8, 4, 2 or 1
    let tile = |n0: usize, nn: usize, kinds: &mut Vec<(u8, u8)>| {
        let _ = n0;
        let mut r = nn;
        while r > 11 { for q in 0..12 { kinds.push((12, q)); } r -= 12; }
        while r > 7 { for q in 0..8 { kinds.push((8, q)); } r -= 8; }
        while r > 3 { for q in 0..4 { kinds.push((4, q)); } r -= 4; }
        while r > 1 { for q in 0..2 { kinds.push((2, q)); } r -= 2; }
        if r > 0 { kinds.push((1, 0)); }
    };
    let mut first_kinds = Vec::with_capacity(n);
    {
        let mut j = 0;
        while j < n {
            let mut min_jj = n - j;
            if min_jj >= 12 { min_jj = 12; } else if min_jj > 4 { min_jj = 4; }
            tile(j, min_jj, &mut first_kinds);
            j += min_jj;
        }
    }
    let mut later_kinds = Vec::with_capacity(n);
    tile(0, n, &mut later_kinds);
    let rows = row_chunks(m, 320, 8);
    k_chunks(k, 320, 8, |ls, min_l| {
        let mut bcol = vec![0.0f32; min_l];
        let mut arow = vec![0.0f32; min_l];
        let l8 = min_l & !7;
        for (bi, &(is, min_i)) in rows.iter().enumerate() {
            let kinds = if bi == 0 { &first_kinds } else { &later_kinds };
            let m8 = min_i / 8;
            for j in 0..n {
                for l in 0..min_l { bcol[l] = if tb { b[j + (ls + l) * ldb] } else { b[ls + l + j * ldb] }; }
                let (kind, place) = kinds[j];
                for ii in 0..min_i {
                    let i = is + ii;
                    let g = ii / 8;
                    let two = g < m8 && match kind {
                        4 => true,
                        12 if m8 >= 2 => if place < 6 { g == 0 || (m8 % 2 == 0 && g == m8 - 1) } else { m8 % 2 == 1 && g == m8 - 1 },
                        _ => false,
                    };
                    for l in 0..min_l { arow[l] = if ta { a[ls + l + i * lda] } else { a[i + (ls + l) * lda] }; }
                    let total = if two {
                        let (mut p, mut q) = (0.0f32, 0.0f32);
                        let mut l = 0;
                        while l < l8 { p = arow[l].mul_add(bcol[l], p); q = arow[l + 1].mul_add(bcol[l + 1], q); l += 2; }
                        for l in l8..min_l { p = arow[l].mul_add(bcol[l], p); }
                        p + q
                    } else {
                        let mut acc = 0.0f32;
                        for l in 0..min_l { acc = arow[l].mul_add(bcol[l], acc); }
                        acc
                    };
                    c[i + j * ldc] = alpha.mul_add(total, c[i + j * ldc]);
                }
            }
        }
    });
}
