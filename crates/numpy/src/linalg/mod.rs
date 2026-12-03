// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `numpy.linalg.lstsq`, `solve`, `svd(compute_uv=False)` and `cond` as numpy 2.4.3 computes
//! them on the pinned platform: numpy's own code (numpy/linalg/_linalg.py, umath_linalg.cpp)
//! around the reference BLAS and LAPACK 3.11.0, which are ported here routine by routine and
//! loop by loop, so that every result has the same bits as numpy's on every platform.
//!
//! Matrices are given as numpy holds them by default: by rows (C order), element (i, j) of an
//! m x n matrix at `a[i * n + j]`. The `_cols` variants take them by columns (Fortran order),
//! element (i, j) at `a[i + j * m]`; both give the same bits.
//!
//! What numpy does that plain LAPACK does not, and a user must know:
//! * `lstsq` with `rcond=None` passes `rcond = eps * max(m, n)` (eps = 2^-52) to DGELSD; the
//!   rank is the number of singular values above `rcond * s[0]` as DLALSD counts them.
//! * `lstsq` returns the residual sum of squares only when the rank is n and m > n, and then
//!   computes it itself: the squares of the rows n..m of DGELSD's B (Q' b) summed in order.
//!   Otherwise the residuals are empty. Where DGELSD scaled b (its largest element below
//!   about 1e-292 or above 1e292), these rows are left scaled, as numpy leaves them.
//! * `cond` (p = None) is s[0] / s[n-1] of `svd`; a NaN ratio (0/0) becomes +inf unless the
//!   matrix has a NaN. A singular value of exactly zero gives +inf.
//! * `solve` fails ("Singular matrix") only when a pivot of the LU factorization is exactly
//!   zero; a nearly singular matrix gives a (large) result, as in numpy.
//! * numpy raises for a NaN in the matrix of `svd`/`cond` (DGESDD returns INFO = -4); the
//!   functions here return `Err` there. Other non-finite inputs are not covered by the
//!   answer key.
// The loops are written as the Fortran writes them, which is not the style clippy prefers.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_clamp, clippy::neg_cmp_op_on_partial_ord,
         clippy::assign_op_pattern, clippy::manual_memcpy, clippy::manual_range_contains, clippy::nonminimal_bool,
         clippy::collapsible_else_if, clippy::type_complexity, clippy::excessive_precision, clippy::many_single_char_names,
         clippy::collapsible_if, clippy::comparison_chain, clippy::needless_late_init, clippy::let_and_return,
         clippy::len_without_is_empty)]
pub mod auxil;
pub mod blas;
pub mod dc;
pub mod f;
pub mod lstsq;
pub mod lu;
pub mod qr;
pub mod svd;

use f::A;

/// The error numpy raises (`numpy.linalg.LinAlgError`), with numpy's message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinAlgError(pub String);

impl std::fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for LinAlgError {}

/// What `numpy.linalg.lstsq(a, b, rcond=None)` returns for one right-hand side.
#[derive(Clone, Debug, PartialEq)]
pub struct Lstsq {
    /// The solution, of length n.
    pub x: Vec<f64>,
    /// The residual sum of squares (one number), or empty when the rank is below n or m <= n.
    pub residuals: Vec<f64>,
    pub rank: usize,
    /// The singular values, in decreasing order.
    pub s: Vec<f64>,
}

fn rows_to_cols(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * n, "the matrix has not m x n elements");
    let mut out = vec![0.0; m * n];
    for i in 0..m { for j in 0..n { out[i + j * m] = a[i * n + j]; } }
    out
}

/// `numpy.linalg.lstsq(a, b, rcond=None)` for an m x n matrix `a` (by rows) with m >= n and
/// one right-hand side `b` of length m (shape (m,) or (m, 1) give the same numbers).
pub fn lstsq(a: &[f64], m: usize, n: usize, b: &[f64]) -> Result<Lstsq, LinAlgError> {
    lstsq_cols(&rows_to_cols(a, m, n), m, n, b)
}

/// `lstsq` with the matrix by columns.
pub fn lstsq_cols(a: &[f64], m: usize, n: usize, b: &[f64]) -> Result<Lstsq, LinAlgError> {
    assert_eq!(a.len(), m * n, "the matrix has not m x n elements");
    assert_eq!(b.len(), m, "b has not m elements");
    if m < n { return Err(LinAlgError("lstsq: only m >= n is ported".into())); }
    if n == 0 { return Err(LinAlgError("lstsq: n = 0 is not ported".into())); }
    let (mi, ni) = (m as isize, n as isize);
    let rcond = f64::EPSILON * (m.max(n) as f64);
    let (lwork, liwork) = lstsq::dgelsd_query(mi, ni, 1);
    let mut av = a.to_vec();
    let ldb = m.max(n);
    let mut bv = vec![0.0; ldb];
    bv[..m].copy_from_slice(b);
    let mut sv = vec![0.0; n];
    let mut wv = vec![0.0; lwork as usize];
    let mut iw = vec![0isize; liwork.max(1) as usize];
    let (info, rank) = lstsq::dgelsd(mi, ni, 1, A::new(&mut av), mi.max(1), A::new(&mut bv), ldb as isize, A::new(&mut sv), rcond, A::new(&mut wv), lwork, A::new(&mut iw));
    if info != 0 { return Err(LinAlgError("SVD did not converge in Linear Least Squares".into())); }
    let residuals = if m > n && rank == ni {
        let mut res = 0.0f64;
        for &el in &bv[n..m] { res += el * el; }
        vec![res]
    } else {
        vec![]
    };
    Ok(Lstsq { x: bv[..n].to_vec(), residuals, rank: rank as usize, s: sv })
}

/// `numpy.linalg.solve(a, b)` for an n x n matrix `a` (by rows) and a vector `b` of length n.
pub fn solve(a: &[f64], n: usize, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    solve_cols(&rows_to_cols(a, n, n), n, b)
}

/// `solve` with the matrix by columns.
pub fn solve_cols(a: &[f64], n: usize, b: &[f64]) -> Result<Vec<f64>, LinAlgError> {
    assert_eq!(a.len(), n * n, "the matrix has not n x n elements");
    assert_eq!(b.len(), n, "b has not n elements");
    if n == 0 { return Ok(vec![]); }
    let mut av = a.to_vec();
    let mut bv = b.to_vec();
    let mut ipiv = vec![0isize; n];
    let ni = n as isize;
    let info = lu::dgesv(ni, 1, A::new(&mut av), ni, A::new(&mut ipiv), A::new(&mut bv), ni);
    if info > 0 { return Err(LinAlgError("Singular matrix".into())); }
    Ok(bv)
}

/// `numpy.linalg.svd(a, compute_uv=False)` for an m x n matrix `a` (by rows) with m >= n: the
/// singular values in decreasing order.
pub fn svdvals(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, LinAlgError> {
    svdvals_cols(&rows_to_cols(a, m, n), m, n)
}

/// `svdvals` with the matrix by columns.
pub fn svdvals_cols(a: &[f64], m: usize, n: usize) -> Result<Vec<f64>, LinAlgError> {
    assert_eq!(a.len(), m * n, "the matrix has not m x n elements");
    if m < n { return Err(LinAlgError("svdvals: only m >= n is ported".into())); }
    let mut av = a.to_vec();
    let mut sv = vec![0.0; n];
    let info = svd::dgesdd_n(m as isize, n as isize, A::new(&mut av), (m as isize).max(1), A::new(&mut sv));
    if info != 0 { return Err(LinAlgError("SVD did not converge".into())); }
    Ok(sv)
}

/// `numpy.linalg.cond(a)` (the 2-norm) for an m x n matrix `a` (by rows) with m >= n >= 1.
pub fn cond(a: &[f64], m: usize, n: usize) -> Result<f64, LinAlgError> {
    cond_cols(&rows_to_cols(a, m, n), m, n)
}

/// `cond` with the matrix by columns.
pub fn cond_cols(a: &[f64], m: usize, n: usize) -> Result<f64, LinAlgError> {
    if m == 0 || n == 0 { return Err(LinAlgError("cond is not defined on empty arrays".into())); }
    let s = svdvals_cols(a, m, n)?;
    let r = s[0] / s[n - 1];
    if r.is_nan() && !a.iter().any(|v| v.is_nan()) { return Ok(f64::INFINITY); }
    Ok(r)
}
