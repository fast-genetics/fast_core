// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The LU and Cholesky routines of GSL 2.6 (linalg/lu.c, invtri.c, trimult.c, cholesky.c),
//! over OpenBLAS 0.3.9 as the pinned binary calls it.
//!
//! A matrix is GSL's: `n` rows of `n` doubles, row `i` starting at `i * tda` (`tda >= n`; the
//! words between the rows are not touched). GSL hands such a matrix to the BLAS as stored by
//! rows, and OpenBLAS then works on its transpose stored by columns, with `tda` as the leading
//! dimension: "lower, not transposed" of GSL is "upper, transposed" below, a column of the
//! matrix is a vector with the step `tda`, and the two operands of a product change places.
//! Each call below is written as OpenBLAS receives it, because its order of operations
//! depends on that form (see [`fast_openblas::v039::dgemv_inc`]).
//!
//! Up to the order 24 (`CROSSOVER` of linalg/recurse.h) the library runs its level 2 code;
//! above it, it splits the matrix in two and recurses with level 3 BLAS.
use super::Status;
use fast_libm::Glibc;
use fast_openblas::v039 as ob;
use fast_openblas::v039::level3 as l3;

/// `CROSSOVER` of linalg/recurse.h: up to this order the level 2 code runs.
pub const CROSSOVER: usize = 24;
/// `GSL_DBL_MIN`
const DBL_MIN: f64 = 2.2250738585072014e-308;

/// `GSL_LINALG_SPLIT(n)`: the order of the first part.
fn split(n: usize) -> usize { if n >= 16 { (n + 8) / 16 * 8 } else { n / 2 } }

/// A vector of `n` elements with the step `inc` from `a[off]`, gathered.
fn gather(a: &[f64], off: usize, n: usize, inc: usize) -> Vec<f64> { (0..n).map(|i| a[off + i * inc]).collect() }
fn scatter(a: &mut [f64], off: usize, inc: usize, v: &[f64]) { for (i, x) in v.iter().enumerate() { a[off + i * inc] = *x; } }
/// The words from `a[off]` that a vector of `n` elements with the step `inc` spans, copied.
fn span(a: &[f64], off: usize, n: usize, inc: usize) -> Vec<f64> { if n == 0 { Vec::new() } else { a[off..off + (n - 1) * inc + 1].to_vec() } }

/// The `rows` x `cols` block at `a[off]`, copied with its step.
fn region(a: &[f64], off: usize, rows: usize, cols: usize, tda: usize) -> Vec<f64> { if rows == 0 || cols == 0 { Vec::new() } else { a[off..off + (rows - 1) * tda + cols].to_vec() } }
/// `apply_pivots`: row `i` of the block of `cols` columns at `a[off]` exchanged with row
/// `ipiv[i]`, in turn.
fn swap_rows(a: &mut [f64], off: usize, cols: usize, tda: usize, ipiv: &[usize]) {
    for (i, &pi) in ipiv.iter().enumerate() {
        if pi != i { for c in 0..cols { a.swap(off + i * tda + c, off + pi * tda + c); } }
    }
}

/// `LU_decomp_L2` on the `m` x `n` block at `a[o]`: the level 2 factorisation with partial
/// pivoting (`idamax` on the column, `dswap` of the rows, `dscal` of the column by the
/// reciprocal of the pivot, or a division of each element when the pivot is below
/// `GSL_DBL_MIN`, then `dger`). `ipiv[j]` is the row exchanged with row `j`.
fn lu_l2(a: &mut [f64], o: usize, m: usize, n: usize, tda: usize, ipiv: &mut [usize]) {
    let min = m.min(n);
    for j in 0..min {
        let mut jp = j;
        let mut best = a[o + j * tda + j].abs();
        for i in j + 1..m {
            let v = a[o + i * tda + j].abs();
            if v > best { best = v; jp = i; }
        }
        ipiv[j] = jp;
        if jp != j { for c in 0..n { a.swap(o + j * tda + c, o + jp * tda + c); } }
        if j < m - 1 {
            let ajj = a[o + j * tda + j];
            if ajj.abs() >= DBL_MIN {
                ob::dscal(m - j - 1, 1.0 / ajj, &mut a[o + (j + 1) * tda + j..], tda);
            } else {
                for i in j + 1..m { a[o + i * tda + j] /= ajj; }
            }
        }
        if j < min - 1 {
            // A22 -= v1 v2', as OpenBLAS receives it: rows and columns exchanged
            let v1 = gather(a, o + (j + 1) * tda + j, m - j - 1, tda);
            let v2 = a[o + j * tda + j + 1..o + j * tda + n].to_vec();
            ob::dger(n - j - 1, m - j - 1, -1.0, &v2, &v1, &mut a[o + (j + 1) * tda + j + 1..], tda);
        }
    }
}

/// `LU_decomp_L3` on the `m` x `n` block at `a[o]` (`m >= n`).
fn lu_l3(a: &mut [f64], o: usize, m: usize, n: usize, tda: usize, ipiv: &mut [usize]) {
    if n <= CROSSOVER { return lu_l2(a, o, m, n, tda, ipiv); }
    let (n1, n2, m2) = (split(n), n - split(n), m - split(n));
    let (a12, a21, a22) = (o + n1, o + n1 * tda, o + n1 * tda + n1);
    let (p1, p2) = ipiv.split_at_mut(n1);
    lu_l3(a, o, m, n1, tda, p1);
    swap_rows(a, a12, n2, tda, p1);
    // A12 = A11^-1 A12
    let t = region(a, o, n1, n1, tda);
    l3::dtrsm_right(b'U', b'N', b'U', n2, n1, 1.0, &t, tda, &mut a[a12..], tda);
    // A22 -= A21 A12
    let (x, y) = (region(a, a12, n1, n2, tda), region(a, a21, m2, n1, tda));
    ob::dgemm(b'N', b'N', n2, m2, n1, -1.0, &x, tda, &y, tda, 1.0, &mut a[a22..], tda);
    lu_l3(a, a22, m2, n2, tda, p2);
    swap_rows(a, a21, n1, tda, p2);
    for v in p2.iter_mut() { *v += n1; }
}

/// `gsl_linalg_LU_decomp(A, p, &signum)` for a square matrix: `A` becomes its factors (the
/// unit lower triangle below the diagonal, the upper triangle on and above it), `p` the
/// permutation of the rows, and the value is `signum`, the sign of the permutation. The
/// library reports no error for a singular matrix; a zero then stands on the diagonal.
pub fn lu_decomp(a: &mut [f64], n: usize, tda: usize, p: &mut [usize]) -> i32 {
    let mut ipiv = vec![0usize; n];
    lu_l3(a, 0, n, n, tda, &mut ipiv);
    for (i, v) in p[..n].iter_mut().enumerate() { *v = i; }
    let mut signum = 1;
    for i in 0..n {
        let pi = ipiv[i];
        if p[pi] != p[i] { p.swap(pi, i); signum = -signum; }
    }
    signum
}

/// `singular(LU)`: a zero on the diagonal.
fn singular(lu: &[f64], n: usize, tda: usize) -> bool { (0..n).any(|i| lu[i * tda + i] == 0.0) }

/// `triangular_inverse_L2` on the block of order `n` at `t[o]`: the inverse of the upper
/// (`upper`) or lower triangle in place, column by column (`dtrmv`, `dscal`).
fn tri_inverse_l2(upper: bool, unit: bool, t: &mut [f64], o: usize, n: usize, tda: usize) {
    let diag = if unit { b'U' } else { b'N' };
    if upper {
        for i in 0..n {
            let aii = if unit { -1.0 } else { let d = 1.0 / t[o + i * tda + i]; t[o + i * tda + i] = d; -d };
            if i > 0 {
                let mut v = gather(t, o + i, i, tda);
                ob::dtrmv(b'L', b'T', diag, i, &t[o..], tda, &mut v);
                ob::dscal(i, aii, &mut v, 1);
                scatter(t, o + i, tda, &v);
            }
        }
    } else {
        for j in (0..n).rev() {
            let ajj = if unit { -1.0 } else { let d = 1.0 / t[o + j * tda + j]; t[o + j * tda + j] = d; -d };
            if j < n - 1 {
                let k = n - j - 1;
                let mut v = gather(t, o + (j + 1) * tda + j, k, tda);
                ob::dtrmv(b'U', b'T', diag, k, &t[o + (j + 1) * tda + j + 1..], tda, &mut v);
                ob::dscal(k, ajj, &mut v, 1);
                scatter(t, o + (j + 1) * tda + j, tda, &v);
            }
        }
    }
}

/// `triangular_inverse_L3`.
fn tri_inverse_l3(upper: bool, unit: bool, t: &mut [f64], o: usize, n: usize, tda: usize) {
    if n <= CROSSOVER { return tri_inverse_l2(upper, unit, t, o, n, tda); }
    let (n1, n2) = (split(n), n - split(n));
    let (t12, t21, t22) = (o + n1, o + n1 * tda, o + n1 * tda + n1);
    let diag = if unit { b'U' } else { b'N' };
    tri_inverse_l3(upper, unit, t, o, n1, tda);
    let t11c = region(t, o, n1, n1, tda);
    let t22c = region(t, t22, n2, n2, tda);
    if upper {
        // T12 = -T11 T12, then T12 = T12 T22^-1
        ob::dtrmm_right(b'L', b'N', diag, n2, n1, -1.0, &t11c, tda, &mut t[t12..], tda);
        ob::dtrsm_left(b'L', b'N', diag, n2, n1, 1.0, &t22c, tda, &mut t[t12..], tda);
    } else {
        // T21 = -T21 T11, then T21 = T22^-1 T21
        l3::dtrmm_left(b'U', b'N', diag, n1, n2, -1.0, &t11c, tda, &mut t[t21..], tda);
        l3::dtrsm_right(b'U', b'N', diag, n1, n2, 1.0, &t22c, tda, &mut t[t21..], tda);
    }
    tri_inverse_l3(upper, unit, t, t22, n2, tda);
}

/// `triangular_mult_L2(CblasUpper, A)` on the block of order `n` at `a[o]`: the product of
/// the upper triangle with the unit lower triangle, in place (`ddot`, two `dgemv`, `dscal`).
fn tri_ul_l2(a: &mut [f64], o: usize, n: usize, tda: usize) {
    if n == 1 { return; }
    for i in 0..n {
        let uii = a[o + i * tda + i];
        if i < n - 1 {
            let k = n - i - 1;
            // lb: the column below the diagonal; ur: the row right of it
            let (lb, ur) = (o + (i + 1) * tda + i, o + i * tda + i + 1);
            let tmp = ob::ddot(k, &a[lb..], tda, &a[ur..], 1);
            a[o + i * tda + i] += tmp;
            if i > 0 {
                // ll = L_BL' ur + Uii ll
                let l0 = o + (i + 1) * tda;
                let m1 = a[l0..l0 + (k - 1) * tda + i].to_vec();
                let x = a[ur..ur + k].to_vec();
                ob::dgemv_inc(b'N', i, k, 1.0, &m1, tda, &x, 1, uii, &mut a[o + i * tda..], 1);
                // ut = U_TR lb + ut
                let m2 = a[o + i + 1..o + (i - 1) * tda + i + 1 + k].to_vec();
                let x = span(a, lb, k, tda);
                ob::dgemv_inc(b'T', k, i, 1.0, &m2, tda, &x, tda, 1.0, &mut a[o + i..], tda);
            }
        } else {
            ob::dscal(n - 1, uii, &mut a[o + (n - 1) * tda..], 1);
        }
    }
}

/// `triangular_mult_L3(CblasUpper, A)`.
fn tri_ul_l3(a: &mut [f64], o: usize, n: usize, tda: usize) {
    if n <= CROSSOVER { return tri_ul_l2(a, o, n, tda); }
    let (n1, n2) = (split(n), n - split(n));
    let (a12, a21, a22) = (o + n1, o + n1 * tda, o + n1 * tda + n1);
    tri_ul_l3(a, o, n1, tda);
    // A11 += A12 A21
    let (x, y) = (region(a, a12, n1, n2, tda), region(a, a21, n2, n1, tda));
    ob::dgemm(b'N', b'N', n1, n1, n2, 1.0, &y, tda, &x, tda, 1.0, &mut a[o..], tda);
    // A12 = A12 L22, A21 = U22 A21
    let t = region(a, a22, n2, n2, tda);
    l3::dtrmm_left(b'U', b'N', b'U', n2, n1, 1.0, &t, tda, &mut a[a12..], tda);
    ob::dtrmm_right(b'L', b'N', b'N', n1, n2, 1.0, &t, tda, &mut a[a21..], tda);
    tri_ul_l3(a, a22, n2, tda);
}

/// `gsl_linalg_LU_invert(LU, p, inverse)`: the inverse of the matrix whose factors
/// [`lu_decomp`] left in `lu`. `inverse` (with its own `tda_inv`) first receives a copy of
/// `lu`; for a singular matrix (a zero on the diagonal) the library reports `GSL_EDOM` and
/// leaves that copy. Otherwise: the inverse of the upper triangle, the inverse of the unit
/// lower triangle, their product, and the columns permuted back.
pub fn lu_invert(lu: &[f64], n: usize, tda: usize, p: &[usize], inverse: &mut [f64], tda_inv: usize) -> Status {
    for i in 0..n { inverse[i * tda_inv..i * tda_inv + n].copy_from_slice(&lu[i * tda..i * tda + n]); }
    lu_invx(inverse, n, tda_inv, p)
}

/// `gsl_linalg_LU_invx(LU, p)`: [`lu_invert`] in place.
pub fn lu_invx(lu: &mut [f64], n: usize, tda: usize, p: &[usize]) -> Status {
    if singular(lu, n, tda) { return Status::Edom; }
    tri_inverse_l3(true, false, lu, 0, n, tda);
    tri_inverse_l3(false, true, lu, 0, n, tda);
    tri_ul_l3(lu, 0, n, tda);
    // gsl_permute_vector_inverse on every row
    let mut row = vec![0.0; n];
    for i in 0..n {
        for k in 0..n { row[p[k]] = lu[i * tda + k]; }
        lu[i * tda..i * tda + n].copy_from_slice(&row);
    }
    Status::Success
}

/// `gsl_linalg_LU_solve(LU, p, b, x)`: `x` solves `A x = b`. For a singular matrix the
/// library reports `GSL_EDOM` and leaves `x` as it was.
pub fn lu_solve(lu: &[f64], n: usize, tda: usize, p: &[usize], b: &[f64], x: &mut [f64]) -> Status {
    if singular(lu, n, tda) { return Status::Edom; }
    x[..n].copy_from_slice(&b[..n]);
    lu_svx(lu, n, tda, p, x)
}

/// `gsl_linalg_LU_svx(LU, p, x)`: [`lu_solve`] in place: the permutation, then the two
/// triangular solves (`dtrsv`).
pub fn lu_svx(lu: &[f64], n: usize, tda: usize, p: &[usize], x: &mut [f64]) -> Status {
    if singular(lu, n, tda) { return Status::Edom; }
    let b = x[..n].to_vec();
    for i in 0..n { x[i] = b[p[i]]; }
    l3::dtrsv(b'U', b'T', b'U', n, lu, tda, x, 1);
    l3::dtrsv(b'L', b'T', b'N', n, lu, tda, x, 1);
    Status::Success
}

/// `gsl_linalg_LU_lndet(LU)`: the sum of the logarithms of the absolute diagonal elements,
/// from the first to the last.
pub fn lu_lndet(lu: &[f64], n: usize, tda: usize) -> f64 {
    let mut lndet = 0.0;
    for i in 0..n { lndet += lu[i * tda + i].abs().glibc_ln(); }
    lndet
}

/// `gsl_linalg_LU_det(LU, signum)`: `signum` times the diagonal elements, from the first to
/// the last.
pub fn lu_det(lu: &[f64], n: usize, tda: usize, signum: i32) -> f64 {
    let mut det = signum as f64;
    for i in 0..n { det *= lu[i * tda + i]; }
    det
}

/// `gsl_linalg_LU_sgndet(LU, signum)`: the sign of the determinant, 0 for a zero on the
/// diagonal.
pub fn lu_sgndet(lu: &[f64], n: usize, tda: usize, signum: i32) -> i32 {
    let mut s = signum;
    for i in 0..n {
        let u = lu[i * tda + i];
        if u < 0.0 { s = -s; } else if u == 0.0 { return 0; }
    }
    s
}

/// `gsl_matrix_transpose_tricpy(CblasLower, CblasUnit, A, A)`: the part below the diagonal
/// copied above it.
fn lower_to_upper(a: &mut [f64], n: usize, tda: usize) {
    for i in 1..n { for k in 0..i { a[k * tda + i] = a[i * tda + k]; } }
}

/// `cholesky_decomp_L2` on the block of order `n` at `a[o]`: column by column, the column
/// minus the product of the rows left of it (`dgemv`), then scaled by the reciprocal of the
/// root of its diagonal element (`dscal`). `false` when a diagonal element is not positive:
/// the library reports `GSL_EDOM` there and stops, with the columns before it done and this
/// one updated but not scaled.
fn chol_l2(a: &mut [f64], o: usize, n: usize, tda: usize) -> bool {
    for j in 0..n {
        let v = o + j * tda + j;
        if j > 0 {
            // v -= m w, as OpenBLAS receives it: transposed, with v a column of the matrix
            let w = a[o + j * tda..o + j * tda + j].to_vec();
            let m = a[o + j * tda..o + (n - 1) * tda + j].to_vec();
            ob::dgemv_inc(b'T', j, n - j, -1.0, &m, tda, &w, 1, 1.0, &mut a[v..], tda);
        }
        let ajj = a[v];
        if ajj <= 0.0 { return false; }
        ob::dscal(n - j, 1.0 / ajj.sqrt(), &mut a[v..], tda);
    }
    true
}

/// `cholesky_decomp_L3`.
fn chol_l3(a: &mut [f64], o: usize, n: usize, tda: usize) -> bool {
    if n <= CROSSOVER { return chol_l2(a, o, n, tda); }
    let (n1, n2) = (split(n), n - split(n));
    let (a21, a22) = (o + n1 * tda, o + n1 * tda + n1);
    if !chol_l3(a, o, n1, tda) { return false; }
    // A21 = A21 L11^-T
    let t = region(a, o, n1, n1, tda);
    ob::dtrsm_left(b'U', b'T', b'N', n1, n2, 1.0, &t, tda, &mut a[a21..], tda);
    // A22 -= A21 A21'
    let x = region(a, a21, n2, n1, tda);
    l3::dsyrk(b'U', b'T', n2, n1, -1.0, &x, tda, 1.0, &mut a[a22..], tda);
    chol_l3(a, a22, n2, tda)
}

/// `gsl_linalg_cholesky_decomp1(A)`: the Cholesky factor of the symmetric matrix whose lower
/// triangle `A` holds, in the lower triangle; the part of the original below the diagonal is
/// first copied above it and stays there. `GSL_EDOM` when the matrix is not positive
/// definite, with `A` as the library leaves it at that point.
pub fn cholesky_decomp1(a: &mut [f64], n: usize, tda: usize) -> Status {
    lower_to_upper(a, n, tda);
    if chol_l3(a, 0, n, tda) { Status::Success } else { Status::Edom }
}

/// `gsl_linalg_cholesky_decomp(A)` (the form the library calls deprecated):
/// [`cholesky_decomp1`], and after a success the factor is also copied, transposed, above
/// the diagonal.
pub fn cholesky_decomp(a: &mut [f64], n: usize, tda: usize) -> Status {
    let s = cholesky_decomp1(a, n, tda);
    if s == Status::Success { lower_to_upper(a, n, tda); }
    s
}
