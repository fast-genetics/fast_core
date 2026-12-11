// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The routines of R whose last bits depend on the BLAS, for an R that is linked to OpenBLAS:
//! R 4.5.2 with OpenBLAS 0.3.34 and its Haswell or Zen kernels, one thread (the conda-forge
//! build, where `libRblas` and `libRlapack` are OpenBLAS).
//!
//! `fast_rstats` holds the same routines for an R with the reference BLAS. The R code and
//! R's own Fortran (LINPACK's QR in src/appl) are the same in both; what differs is every
//! dot product, vector update, norm and matrix product underneath, which here are those of
//! [`fast_openblas::v0334`], and `solve`, whose LU factorisation is OpenBLAS's own.
//!
//! * [`linpack`]: `dqrdc2`, `dqrsl`, `dqrls` (src/appl).
//! * [`qr`], [`qr_q`], [`qr_r`], [`lm_fit`]: `qr()`, `qr.Q()`, `qr.R()`, `lm.fit()`.
//! * [`glm`]: `glm.fit()` for the binomial family with the logit link and the gaussian family
//!   with the identity link.
//! * [`matprod`], [`crossprod`], [`solve`]: `%*%`, `crossprod(x, y)`, `solve(a, b)`.
// The loops are written as the Fortran and C originals write them.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord, clippy::manual_memcpy)]
pub mod glm;
pub mod linpack;

use fast_openblas::v0334 as ob;
pub use fast_rstats::linalg::Matrix;
use linpack::{dqrdc2, dqrls, dqrsl_qy};

/// The QR decomposition as R keeps it (class "qr").
#[derive(Clone, Debug, PartialEq)]
pub struct Qr {
    /// R in the upper triangle, the Householder vectors below it; the columns in the order of `pivot`.
    pub qr: Matrix,
    pub qraux: Vec<f64>,
    /// The column of the matrix (counted from 0) at each position.
    pub pivot: Vec<usize>,
    pub rank: usize,
}

/// `qr(x)` (LINPACK, `tol = 1e-07`).
pub fn qr(x: &Matrix, tol: f64) -> Qr {
    let (n, p) = (x.nrow, x.ncol);
    let mut q = x.clone();
    let mut qraux = vec![0.0f64; p];
    let mut jpvt: Vec<usize> = (1..=p).collect();
    let rank = dqrdc2(&mut q.data, n.max(1), n, p, tol, &mut qraux, &mut jpvt);
    Qr { qr: q, qraux, pivot: jpvt.iter().map(|&j| j - 1).collect(), rank }
}

/// `qr.Q(qr)`: the first min(n, p) columns of Q.
pub fn qr_q(q: &Qr) -> Matrix {
    let n = q.qr.nrow;
    let nc = n.min(q.qr.ncol);
    let mut out = Matrix::zeros(n, nc);
    if n == 0 { return out; }
    let mut e = vec![0.0f64; n];
    for j in 0..nc {
        for v in e.iter_mut() { *v = 0.0; }
        e[j] = 1.0;
        dqrsl_qy(&q.qr.data, n, n, q.rank, &q.qraux, &e, &mut out.data[j * n..(j + 1) * n]);
    }
    out
}

/// `qr.R(qr)`: the upper triangle, min(n, p) rows.
pub fn qr_r(q: &Qr) -> Matrix {
    let (n, p) = (q.qr.nrow, q.qr.ncol);
    let nr = n.min(p);
    let mut out = Matrix::zeros(nr, p);
    for j in 0..p { for i in 0..nr.min(j + 1) { out.data[i + j * nr] = q.qr.data[i + j * n]; } }
    out
}

/// What `lm.fit(x, y)` computes.
#[derive(Clone, Debug, PartialEq)]
pub struct LmFit {
    /// One per column of x, NA (`fast_base::NA_REAL`) for an aliased one.
    pub coefficients: Vec<f64>,
    pub residuals: Vec<f64>,
    pub effects: Vec<f64>,
    pub rank: usize,
    pub pivot: Vec<usize>,
    pub qr: Matrix,
    pub qraux: Vec<f64>,
}

/// `lm.fit(x, y)` (`tol = 1e-07`): least squares of y on the columns of x.
pub fn lm_fit(x: &Matrix, y: &[f64], tol: f64) -> Result<LmFit, String> {
    if x.data.iter().any(|v| !v.is_finite()) { return Err("NA/NaN/Inf in 'x'".to_string()); }
    if y.iter().any(|v| !v.is_finite()) { return Err("NA/NaN/Inf in 'y'".to_string()); }
    let z = dqrls(x, y, tol);
    let p = x.ncol;
    let mut coef = z.coefficients.clone();
    for v in coef[z.rank..].iter_mut() { *v = fast_base::NA_REAL; }
    if z.pivot.iter().enumerate().any(|(i, &j)| j != i) {
        let old = coef.clone();
        for i in 0..p { coef[z.pivot[i]] = old[i]; }
    }
    Ok(LmFit { coefficients: coef, residuals: z.residuals, effects: z.effects, rank: z.rank, pivot: z.pivot, qr: z.qr, qraux: z.qraux })
}

fn finite(m: &Matrix) -> bool { m.data.iter().all(|v| v.is_finite()) }

/// `x %*% y` of two matrices without NA, NaN or infinite values (src/main/array.c, `matprod`):
/// `dgemv` when `y` has one column or `x` one row, else `dgemm`. With such values R uses its
/// own loops, which are those of the reference BLAS: `fast_rstats::linalg::matprod`.
pub fn matprod(x: &Matrix, y: &Matrix) -> Result<Matrix, String> {
    if x.ncol != y.nrow { return Err("non-conformable arguments".to_string()); }
    if !finite(x) || !finite(y) { return fast_rstats::linalg::matprod(x, y); }
    let (nrx, ncx, nry, ncy) = (x.nrow, x.ncol, y.nrow, y.ncol);
    let mut z = Matrix::zeros(nrx, ncy);
    if nrx == 0 || ncx == 0 || nry == 0 || ncy == 0 { return Ok(z); }
    if ncy == 1 {
        ob::dgemv(b'N', nrx, ncx, 1.0, &x.data, nrx, &y.data, 0.0, &mut z.data);
    } else if nrx == 1 {
        ob::dgemv(b'T', nry, ncy, 1.0, &y.data, nry, &x.data, 0.0, &mut z.data);
    } else {
        ob::dgemm(b'N', b'N', nrx, ncy, ncx, 1.0, &x.data, nrx, &y.data, nry, 0.0, &mut z.data, nrx);
    }
    Ok(z)
}

/// `crossprod(x, y)` = `t(x) %*% y` of two different matrices without NA, NaN or infinite
/// values (`crossprod` of src/main/array.c). `t(x) %*% y` written out in R is not this: it is
/// [`matprod`] of the transposed matrix.
pub fn crossprod(x: &Matrix, y: &Matrix) -> Result<Matrix, String> {
    if x.nrow != y.nrow { return Err("non-conformable arguments".to_string()); }
    if !finite(x) || !finite(y) { return fast_rstats::linalg::crossprod(x, Some(y)); }
    let (nrx, ncx, nry, ncy) = (x.nrow, x.ncol, y.nrow, y.ncol);
    let mut z = Matrix::zeros(ncx, ncy);
    if nrx == 0 || ncx == 0 || nry == 0 || ncy == 0 { return Ok(z); }
    if ncy == 1 {
        ob::dgemv(b'T', nrx, ncx, 1.0, &x.data, nrx, &y.data, 0.0, &mut z.data);
    } else if ncx == 1 {
        ob::dgemv(b'T', nry, ncy, 1.0, &y.data, nry, &x.data, 0.0, &mut z.data);
    } else {
        ob::dgemm(b'T', b'N', ncx, ncy, nrx, 1.0, &x.data, nrx, &y.data, nry, 0.0, &mut z.data, ncx);
    }
    Ok(z)
}

/// `t(x)`.
pub fn t(x: &Matrix) -> Matrix {
    let mut out = Matrix::zeros(x.ncol, x.nrow);
    for j in 0..x.ncol { for i in 0..x.nrow { out.data[j + i * x.ncol] = x.data[i + j * x.nrow]; } }
    out
}

/// `solve(a, b)` with the default tolerance: OpenBLAS's `dgesv`, then the test of the
/// reciprocal condition number against `.Machine$double.eps`. The condition number is
/// estimated with the routines of the reference LAPACK (`fast_rstats`), whose last bits can
/// differ from the library's; it decides only whether R stops with "computationally
/// singular", and a matrix that close to the limit is not solved reliably by either.
pub fn solve(a: &Matrix, b: &Matrix) -> Result<Matrix, String> {
    let n = a.nrow;
    if n == 0 { return Err("'a' is 0-diml".to_string()); }
    if a.ncol != n { return Err(format!("'a' ({} x {}) must be square", n, a.ncol)); }
    let p = b.ncol;
    if p == 0 { return Err("no right-hand side in 'b'".to_string()); }
    if b.nrow != n { return Err(format!("'b' ({} x {}) must be compatible with 'a' ({} x {})", b.nrow, p, n, n)); }
    let mut out = b.clone();
    let mut lu = a.data.clone();
    let mut ipiv = vec![0i32; n];
    let info = ob::dgesv(n, p, &mut lu, n, &mut ipiv, &mut out.data, n);
    if info > 0 { return Err(format!("Lapack routine dgesv: system is exactly singular: U[{info},{info}] = 0")); }
    if lu.iter().all(|v| v.is_finite()) {
        let anorm = fast_rstats::linalg::lapack::dlange_one(n, n, &a.data, n);
        let rcond = fast_rstats::linalg::lapack::dgecon_one(n, &lu, n, anorm);
        if rcond < f64::EPSILON {
            return Err(format!("system is computationally singular: reciprocal condition number = {}", fast_rstats::linalg::solve::format_g(rcond)));
        }
    }
    Ok(out)
}

/// `solve(a)`: the inverse, `solve(a, diag(1, nrow(a)))`.
pub fn solve_inverse(a: &Matrix) -> Result<Matrix, String> { solve(a, &Matrix::identity(a.nrow)) }

/// `eigen(x, symmetric = TRUE, only.values = TRUE)$values`: the eigenvalues of the symmetric
/// matrix in the lower triangle of `x`, largest first (`La_rs` of src/modules/lapack/Lapack.c:
/// LAPACK's `dsyevr` for all eigenvalues without vectors, with the workspace it asks for).
/// R's errors come back as their messages.
pub fn eigen_symmetric_values(x: &Matrix) -> Result<Vec<f64>, String> {
    let n = x.nrow;
    if n == 0 { return Err("0 x 0 matrix".to_string()); }
    if n != x.ncol { return Err("non-square matrix in 'eigen'".to_string()); }
    if !finite(x) { return Err("infinite or missing values in 'x'".to_string()); }
    let mut a = x.data.clone();
    let mut w = vec![0.0f64; n];
    let info = ob::lapack::dsyevr_values_lower(n, &mut a, n, &mut w);
    if info != 0 { return Err(format!("error code {info} from Lapack routine 'dsyevr'")); }
    w.reverse();
    Ok(w)
}

/// What `chol(x, pivot = TRUE)` returns.
#[derive(Clone, Debug, PartialEq)]
pub struct CholPivot {
    /// The factor: the upper triangle as LAPACK leaves it and zeros below. Where the rank is
    /// short, the rows from `rank` on are not a factor of anything (R returns them as they
    /// are, and so does this).
    pub r: Matrix,
    /// `attr(, "pivot")`, counted from 1.
    pub pivot: Vec<i32>,
    /// `attr(, "rank")`.
    pub rank: usize,
    /// True where R warns "the matrix is either rank-deficient or not positive definite".
    pub warning: bool,
}

/// `chol(x, pivot = TRUE)` with the default `tol = -1` (`La_chol`: LAPACK's `dpstrf` on the
/// upper triangle).
pub fn chol_pivot(x: &Matrix) -> Result<CholPivot, String> {
    let n = x.nrow;
    if n != x.ncol { return Err("'a' must be a square matrix".to_string()); }
    let mut r = x.clone();
    for j in 0..n { for i in j + 1..n { r.data[i + j * n] = 0.0; } }
    let p = ob::lapack::dpstrf_upper(n, &mut r.data, n.max(1), -1.0);
    Ok(CholPivot { r, pivot: p.piv, rank: p.rank, warning: p.info > 0 })
}
