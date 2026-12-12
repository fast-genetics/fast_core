// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Functions of Armadillo 15.6 (RcppArmadillo 15.6.2) over this library, as a program
//! compiled with its headers and linked to OpenBLAS 0.3.34 computes them: what Armadillo does
//! itself (its tests, tolerances and small products) around the routines of
//! [`crate::v0334`] it calls. The key is `tests/fixtures/v0334_arma156_pinv.txt`, made by
//! `validation/openblas/make_key_arma156_pinv.sh` in the image of SAIGE 1.5.3 from Armadillo
//! itself (`validation/openblas/gen_arma156_pinv.cpp`).
use super::dgemm;
use super::lapack::{dgesdd_s_small, DGESDD_S_SMALL_MAX};

/// Why [`pinv`] gives no matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinvError {
    /// Armadillo stops with `pinv(): svd failed`: a NaN on the diagonal of a diagonal
    /// matrix, a NaN or an infinity in any other, or `dgesdd` did not converge.
    SvdFailed,
    /// The matrix is not diagonal and of order above 25, where `dgesdd` takes its divide and
    /// conquer (and above 40 Armadillo may take `dsyevd`): not ported.
    NotPorted,
}

impl std::fmt::Display for PinvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PinvError::SvdFailed => write!(f, "pinv(): svd failed"),
            PinvError::NotPorted => write!(f, "pinv() of a matrix that is not diagonal and of order above 25 is not ported"),
        }
    }
}

/// `std::numeric_limits<double>::epsilon()`: 2^-52.
const EPSILON: f64 = 2.220446049250313e-16;

/// Armadillo's `A.is_diagmat()`: every element off the diagonal is zero (a NaN is not).
fn is_diagmat(q: usize, a: &[f64]) -> bool {
    if q * q <= 1 { return true; }
    if a[1] != 0.0 { return false; }
    (0..q).all(|j| (0..q).all(|i| i == j || a[i + j * q] == 0.0))
}

/// `arma::pinv(A)` of a square `q x q` matrix (column by column), with the default tolerance
/// and method (op_pinv_meat.hpp), as a `q x q` matrix.
///
/// A diagonal matrix (every element off the diagonal zero; any 1 x 1 matrix) takes
/// Armadillo's own route: a NaN on the diagonal is [`PinvError::SvdFailed`]; the tolerance is
/// `q * max|a_ii| * 2^-52` (in that order), and each element at least as large in absolute
/// value and not zero becomes `1 / a_ii`, the others 0. Any other matrix with a NaN or an
/// infinity is [`PinvError::SvdFailed`] (Armadillo checks before LAPACK); otherwise its SVD by
/// [`dgesdd_s_small`] (`info != 0` is [`PinvError::SvdFailed`]), the tolerance
/// `q * s_1 * 2^-52`, the `count` singular values at least that large inverted (`1 / s`, 0
/// for a zero), `T = V_count diag(1 / s)` (each element one product) and the result
/// `T U_count'`: for `q <= 4` with every value kept by Armadillo's own loops (each element
/// summed from the first product to the last), otherwise by `dgemm('N', 'T', q, q, count)`.
/// No value kept gives the zero matrix.
///
/// A matrix that is not diagonal and of order above 25 is [`PinvError::NotPorted`].
pub fn pinv(q: usize, a: &[f64]) -> Result<Vec<f64>, PinvError> {
    assert!(a.len() >= q * q, "pinv: a holds fewer than q * q elements");
    if q == 0 { return Ok(Vec::new()); }
    let mut out = vec![0.0f64; q * q];
    if is_diagmat(q, a) {
        let mut abs = vec![0.0f64; q];
        let mut max_abs = 0.0f64;
        for i in 0..q {
            let aii = a[i + i * q];
            if aii.is_nan() { return Err(PinvError::SvdFailed); }
            abs[i] = aii.abs();
            max_abs = if abs[i] > max_abs { abs[i] } else { max_abs };
        }
        let tol = q as f64 * max_abs * EPSILON;
        if tol.is_nan() { return Err(PinvError::SvdFailed); }
        for i in 0..q {
            let aii = a[i + i * q];
            if abs[i] >= tol && aii != 0.0 { out[i + i * q] = 1.0 / aii; }
        }
        return Ok(out);
    }
    if q > DGESDD_S_SMALL_MAX { return Err(PinvError::NotPorted); }
    if a[..q * q].iter().any(|v| !v.is_finite()) { return Err(PinvError::SvdFailed); }
    let mut aa = a[..q * q].to_vec();
    let mut s = vec![0.0f64; q];
    let mut u = vec![0.0f64; q * q];
    let mut vt = vec![0.0f64; q * q];
    if dgesdd_s_small(q, &mut aa, q, &mut s, &mut u, q, &mut vt, q) != 0 { return Err(PinvError::SvdFailed); }
    let tol = q as f64 * s[0] * EPSILON;
    if tol.is_nan() { return Err(PinvError::SvdFailed); }
    let kept: Vec<f64> = s.iter().filter(|&&v| v >= tol).map(|&v| if v > 0.0 { 1.0 / v } else { 0.0 }).collect();
    let count = kept.len();
    if count == 0 { return Ok(out); }
    // T = V(:, 0..count) diag(kept), V = VT'
    let mut t = vec![0.0f64; q * count];
    for (c, &w) in kept.iter().enumerate() {
        for i in 0..q { t[i + c * q] = vt[c + i * q] * w; }
    }
    if q <= 4 && count == q {
        // gemm_emul_tinysq on the transposed U: column k of the result is T times row k of U
        for k in 0..q {
            for i in 0..q {
                let mut acc = t[i] * u[k];
                for j in 1..q { acc += t[i + j * q] * u[k + j * q]; }
                out[i + k * q] = acc;
            }
        }
    } else {
        dgemm(b'N', b'T', q, q, count, 1.0, &t, q, &u, q, 0.0, &mut out, q);
    }
    Ok(out)
}
