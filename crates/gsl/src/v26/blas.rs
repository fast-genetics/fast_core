// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The `gsl_blas_*` calls of GSL 2.6 (blas/blas.c) over OpenBLAS 0.3.9, as the pinned binary
//! runs them.
//!
//! A matrix is GSL's: rows of doubles, row `i` starting at `i * tda`. GSL hands it to the
//! CBLAS interface as stored by rows, and OpenBLAS then works on its transpose stored by
//! columns with `tda` as the leading dimension (interface/gemv.c, gemm.c, ger.c): a product
//! without transposition is computed as one with it, the operands of a matrix product change
//! places, and so on. The order of operations is that of the call OpenBLAS receives, which
//! is the call each function here makes. A vector is `n` elements with a positive step from
//! the start of its slice.
use fast_openblas::v039 as ob;
use fast_openblas::v039::level3 as l3;

/// `gsl_blas_ddot(X, Y, &result)`.
pub fn ddot(n: usize, x: &[f64], incx: usize, y: &[f64], incy: usize) -> f64 { ob::ddot(n, x, incx, y, incy) }

/// `gsl_blas_daxpy(alpha, X, Y)`: `y += alpha x`.
pub fn daxpy(n: usize, alpha: f64, x: &[f64], incx: usize, y: &mut [f64], incy: usize) { ob::daxpy(n, alpha, x, incx, y, incy) }

/// `gsl_blas_dgemv(TransA, alpha, A, X, beta, Y)` for the `m` x `n` matrix `a`:
/// `y = alpha op(A) x + beta y`, with `trans` `b'N'` or `b'T'`.
#[allow(clippy::too_many_arguments)]
pub fn dgemv(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], tda: usize, x: &[f64], incx: usize, beta: f64, y: &mut [f64], incy: usize) {
    let t = if trans == b'N' { b'T' } else { b'N' };
    ob::dgemv_inc(t, n, m, alpha, a, tda, x, incx, beta, y, incy);
}

/// `gsl_blas_dgemm(TransA, TransB, alpha, A, B, beta, C)`: `C = alpha op(A) op(B) + beta C`
/// for the `m` x `n` matrix `c`, with `k` the inner dimension.
#[allow(clippy::too_many_arguments)]
pub fn dgemm(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], tda_a: usize, b: &[f64], tda_b: usize, beta: f64, c: &mut [f64], tda_c: usize) {
    ob::dgemm(transb, transa, n, m, k, alpha, b, tda_b, a, tda_a, beta, c, tda_c);
}

/// `gsl_blas_dger(alpha, X, Y, A)` for the `m` x `n` matrix `a`: `A += alpha x y'`.
#[allow(clippy::too_many_arguments)]
pub fn dger(m: usize, n: usize, alpha: f64, x: &[f64], incx: usize, y: &[f64], incy: usize, a: &mut [f64], tda: usize) {
    let xs: Vec<f64> = (0..m).map(|i| x[i * incx]).collect();
    let ys: Vec<f64> = (0..n).map(|i| y[i * incy]).collect();
    ob::dger(n, m, alpha, &ys, &xs, a, tda);
}

/// The triangle OpenBLAS works on: the other one, since it sees the transpose.
fn flip(uplo: u8) -> u8 { if uplo == b'U' { b'L' } else { b'U' } }

/// `gsl_blas_dsyr(Uplo, alpha, X, A)`: `A += alpha x x'` in the upper (`b'U'`) or lower
/// triangle of the `n` x `n` matrix.
pub fn dsyr(uplo: u8, n: usize, alpha: f64, x: &[f64], incx: usize, a: &mut [f64], tda: usize) {
    l3::dsyr(flip(uplo), n, alpha, x, incx, a, tda);
}

/// `gsl_blas_dsyr2(Uplo, alpha, X, Y, A)`: `A += alpha (x y' + y x')` in one triangle.
#[allow(clippy::too_many_arguments)]
pub fn dsyr2(uplo: u8, n: usize, alpha: f64, x: &[f64], incx: usize, y: &[f64], incy: usize, a: &mut [f64], tda: usize) {
    l3::dsyr2(flip(uplo), n, alpha, x, incx, y, incy, a, tda);
}

/// `gsl_blas_dsyrk(Uplo, Trans, alpha, A, beta, C)`: `C = alpha A A' + beta C` (`b'N'`, `a`
/// of `n` x `k`) or `alpha A' A + beta C` (`b'T'`, `a` of `k` x `n`) in one triangle of the
/// `n` x `n` matrix `c`.
#[allow(clippy::too_many_arguments)]
pub fn dsyrk(uplo: u8, trans: u8, n: usize, k: usize, alpha: f64, a: &[f64], tda_a: usize, beta: f64, c: &mut [f64], tda_c: usize) {
    let t = if trans == b'N' { b'T' } else { b'N' };
    l3::dsyrk(flip(uplo), t, n, k, alpha, a, tda_a, beta, c, tda_c);
}
