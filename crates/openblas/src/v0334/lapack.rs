// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What R's `eigen(symmetric = TRUE, only.values = TRUE)` and `chol(pivot = TRUE)` run in
//! OpenBLAS 0.3.34 (Haswell kernels, one thread) and in the LAPACK 3.12.0 it bundles (the
//! reference Fortran, compiled without contraction): the symmetric BLAS routines, `dsytrd`
//! from the lower triangle, `dsyevr` for all eigenvalues without vectors, and `dpstrf` /
//! `dpstf2` on the upper triangle.
//!
//! The generators of the key of [`crate::v039`] were run against 0.3.34
//! (validation/openblas/make_key_v0334_lapack.sh). Where a routine of 0.3.9 gives the bits
//! of 0.3.34 on that key it is used here under this module's name: `dsymv`, `dsyr2`, `dsyr`,
//! `dger`, `dsyrk`, `dswap`, `dlarfg`, `dsytd2`, `dsterf`, `dstebz`. What differs is written
//! here: `dsyr2k` (the diagonal blocks are of 8, the Haswell kernel's larger unrolling, not
//! of 32), `dgemv` with a step in `y` under transposition (its C parts are contracted in
//! this build), and with them the blocked `dsytrd`.
//!
//! Since 0.21.0 also the QR factorisation of a matrix of up to 32 columns, as Armadillo's
//! `qr_econ` calls it (`dgeqrf`, `dorgqr`, through the unblocked `dgeqr2` and `dorg2r` of the
//! bundled LAPACK, with its `dlarfg`, `dlapy2` and `dlarf1f`: the copy in 0.3.34 is 3.12.0
//! with later changes, of which `dlarf1f` is one), with its own key
//! (`tests/fixtures/v0334_qr.txt`, `validation/openblas/make_key_v0334_dense.sh`).
//!
//! `dsyrk` (0.3.9's, above) has a key of its own too since 0.21.0
//! (`tests/fixtures/v0334_syrk.txt`): orders 1 to 33 and inner dimensions 1 to 400,009, all
//! four forms, every bit. Armadillo's `A.t() * A` (of more than 48 elements, not a vector) is
//! `dsyrk('U', 'T')` with `alpha = 1` and `beta = 0`, then a copy of the upper triangle to the
//! lower; that triangle is not always the one of `dgemm('T', 'N')` (in 205 of the key's 1,180
//! such calls on finite data it differs: the two cut the inner dimension differently).
//!
//! And, since 0.21.0, the inverse of a positive definite matrix of order up to 32 from its
//! lower triangle, as Armadillo's `inv_sympd` calls it when its own 2 x 2 formula does not apply
//! (`dpotrf_lower_small`, `dpotri_lower_small`: OpenBLAS's own `potrf`, LAPACK's `dpotri` on
//! OpenBLAS's `dtrtri` and `dlauum`), with its own key (`tests/fixtures/v0334_potrf.txt`).
//!
//! The sign of a NaN. Where one of these routines gives a NaN, the library gives one in the
//! same place with the same payload, but not always with the same sign. When two NaNs meet,
//! x86-64 returns one of them by the place of each operand in the instruction (for a fused
//! multiply-add: the two factors before the addend), and the library's kernels, partly
//! compiled C, put the operands in different places from one piece of code to the next; the
//! kernels here follow the order of the operations, not those places. The keys hold such
//! inputs (NaN, infinities); the tests compare every bit of the QR and of `dpotrf_lower_small`
//! and `dpotri_lower_small` except that sign (349 of the 2,614 lines of the QR key and 46 of the
//! 878 of `v0334_potrf.txt` differ in it alone; `dsyrk` gives it too), and any other difference,
//! of a NaN or not, fails. In SAIGE these routines are given finite numbers only, so the sign
//! does not reach its output.
//!
//! Since 0.22.0, the singular value decomposition of a square matrix of order up to 25, as
//! Armadillo's `svd_dc_econ` (and with it `pinv`, [`crate::v0334::arma156`]) calls it:
//! [`dgesdd_s_small`], `dgesdd` with `jobz = 'S'` through `dgebd2`, `dbdsdc` (which hands such
//! an order to `dlasdq` and `dbdsqr`), `dormbr` and, for order 1, `dgeqrf` and `dorgqr`, with
//! its own key (`tests/fixtures/v0334_svd.txt`). Every bit of it is compared, the sign of
//! NaNs too. Above 25, where `dbdsdc` divides and conquers, it stops with a message.
use super::{daxpy, ddot, dgemv, dnrm2, dscal, row_blocks};

mod svd;
pub use svd::{dgesdd_s_small, SMLSIZ as DGESDD_S_SMALL_MAX};
pub use crate::v039::dense::{dlansy_max_lower, dlarfg, dsytd2_lower};
pub use crate::v039::level3::{dswap, dsyr, dsyr2, dsyrk};
pub use crate::v039::stemr::{dstebz, dsterf};
pub use crate::v039::{dger, dsymv_lower, dsyr2_lower};
use crate::v039::{dense::SAFMIN, gemm_kernel};

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

const GEMM_P: usize = 512;
const GEMM_Q: usize = 256;
const GEMM_R: usize = 13824;
/// `GEMM_UNROLL_MN` of the Haswell core: the larger of the kernel's two unrollings.
const UNROLL_MN: usize = 8;

fn sym_row_block(left: usize) -> usize {
    if left >= 2 * GEMM_P { GEMM_P } else if left > GEMM_P { ((left / 2 + UNROLL_MN - 1) / UNROLL_MN) * UNROLL_MN } else { left }
}

/// `dsyr2k('L', trans, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`: the lower triangle of
/// `C = alpha A B' + alpha B A' + beta C` (`trans == b'N'`) or of
/// `alpha A' B + alpha B' A + beta C` (`b'T'`) (interface/syr2k.c,
/// driver/level3/level3_syr2k.c, syr2k_kernel.c). As [`crate::v039::dsyr2k_lower`], with the
/// squares on the diagonal of order 8: there both products of the square are formed first,
/// from zero, and the element gets their sum, in the pass of `A B'`. More than 13,824 columns
/// are not ported.
#[allow(clippy::too_many_arguments)]
pub fn dsyr2k_lower(trans: u8, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v0334::lapack::dsyr2k_lower: an order above {GEMM_R} is not ported");
    if beta != 1.0 { for j in 0..n { crate::v039::dscal(n - j, beta, &mut c[j * ldc + j..j * ldc + n], 1); } }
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
                let mut lp = 0;
                while lp < min_i {
                    let nn = (min_i - lp).min(UNROLL_MN);
                    if flag {
                        let mut sub = vec![0.0f64; nn * nn];
                        gemm_kernel(nn, nn, min_l, alpha, &sa[lp * min_l..], &sb[lp * min_l..], &mut sub, 0, nn);
                        for j in 0..nn { for i in j..nn { c[is + lp + i + (is + lp + j) * ldc] += sub[i + j * nn] + sub[j + i * nn]; } }
                    }
                    gemm_kernel(min_i - lp - nn, nn, min_l, alpha, &sa[(lp + nn) * min_l..], &sb[lp * min_l..], c, is + lp + nn + (is + lp) * ldc, ldc);
                    lp += nn;
                }
                gemm_kernel(min_i, is, min_l, alpha, sa, q, c, is, ldc);
                is += min_i;
            }
        }
        ls += min_l;
    }
}

dispatch! {
    /// `y += alpha * A' x` where `y` has a step other than 1 (kernel/x86_64/dgemv_t_4.c): the
    /// sums of the columns as with a step of 1, but every addition to `y` is in C that this build
    /// contracts: `y = fma(sum, alpha, y)`.
    ///
    /// The last three rows of a row count that leaves three over four are added by a loop that
    /// the compiler wrote twice: for more than 15 columns, where the memory of `A` and of `y` do
    /// not overlap (`apart`), four columns at a time with the first product rounded and the other
    /// two fused onto it, and otherwise (and for the columns left over) with the second product
    /// rounded. LAPACK's `dpstf2` calls it on a row of the matrix itself, where they overlap.
    fn dgemv_t_step_y = dgemv_t_step_y_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64], incy: usize, apart: bool)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemv_t_step_y_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64], incy: usize, apart: bool) {
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 2048) {
        for j in 0..n4 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] = fma(c[i], x[r0 + i], acc[i & 3]); }
            let t = (acc[0] + acc[2]) + (acc[1] + acc[3]);
            y[j * incy] = fma(t, alpha, y[j * incy]);
        }
        let mut j = n4;
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let c = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f64; 2];
                for i in 0..nb { acc[i & 1] += c[i] * x[r0 + i]; }
                y[jj * incy] = fma(acc[0] + acc[1], alpha, y[jj * incy]);
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
            y[j * incy] = fma((acc[0] + acc[2]) + (acc[1] + acc[3]), alpha, y[j * incy]);
        }
    }
    let m3 = m & 3;
    if m3 == 0 { return; }
    let r0 = m - m3;
    let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
    for j in 0..n {
        let c = &a[r0 + j * lda..];
        let yj = &mut y[j * incy];
        match m3 {
            3 if apart && n > 15 && j < n4 => *yj += c[2].mul_add(xt[2], c[1].mul_add(xt[1], c[0] * xt[0])),
            3 => *yj += c[2].mul_add(xt[2], c[0].mul_add(xt[0], c[1] * xt[1])),
            2 => *yj += c[0].mul_add(xt[0], c[1] * xt[1]),
            _ => *yj = c[0].mul_add(xt[0], *yj),
        }
    }
}

/// `dgemv(trans, m, n, alpha, A, lda, x, incx, beta, y, incy)` with positive steps of any
/// size. Without transposition it is [`crate::v039::dgemv_inc`], whose bits are those of
/// 0.3.34; with it and a step of 1 in `y` it is [`super::dgemv`] on the elements of `x`.
#[allow(clippy::too_many_arguments)]
pub fn dgemv_inc(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], incx: usize, beta: f64, y: &mut [f64], incy: usize) {
    if trans == b'N' { return crate::v039::dgemv_inc(trans, m, n, alpha, a, lda, x, incx, beta, y, incy); }
    if incx == 1 && incy == 1 { return dgemv(trans, m, n, alpha, a, lda, x, beta, y); }
    if m == 0 || n == 0 { return; }
    let xc: Vec<f64> = (0..m).map(|i| x[i * incx]).collect();
    if incy == 1 { return dgemv(trans, m, n, alpha, a, lda, &xc, beta, y); }
    if beta != 1.0 { for i in 0..n { if beta == 0.0 { y[i * incy] = 0.0 } else { y[i * incy] *= beta } } }
    if alpha == 0.0 { return; }
    dgemv_t_step_y(m, n, alpha, a, lda, &xc, y, incy, true);
}

/// `dlatrd('L', n, nb, A, lda, e, tau, W, ldw)` (dlatrd.f) on this module's BLAS.
#[allow(clippy::too_many_arguments)]
pub fn dlatrd_lower(n: usize, nb: usize, a: &mut [f64], lda: usize, e: &mut [f64], tau: &mut [f64], w: &mut [f64], ldw: usize) {
    if n == 0 { return; }
    for i in 0..nb {
        let m = n - i;
        if i > 0 {
            let (left, right) = a.split_at_mut(i * lda);
            let y = &mut right[i..i + m];
            dgemv_inc(b'N', m, i, -1.0, &left[i..], lda, &w[i..], ldw, 1.0, y, 1);
            dgemv_inc(b'N', m, i, -1.0, &w[i..], ldw, &left[i..], lda, 1.0, y, 1);
        }
        if i + 1 < n {
            let mm = n - i - 1;
            {
                let col = &mut a[i * lda..i * lda + n];
                let (head, tail) = col.split_at_mut(i + 2);
                tau[i] = dlarfg(mm, &mut head[i + 1], tail);
                e[i] = head[i + 1];
                head[i + 1] = 1.0;
            }
            let v: Vec<f64> = a[i * lda + i + 1..i * lda + n].to_vec();
            let (wl, wi) = w.split_at_mut(i * ldw);
            dsymv_lower(mm, 1.0, &a[(i + 1) * lda + i + 1..], lda, &v, 0.0, &mut wi[i + 1..i + 1 + mm]);
            if i > 0 {
                dgemv(b'T', mm, i, 1.0, &wl[i + 1..], ldw, &v, 0.0, &mut wi[..i]);
                let x = wi[..i].to_vec();
                dgemv(b'N', mm, i, -1.0, &a[i + 1..], lda, &x, 1.0, &mut wi[i + 1..i + 1 + mm]);
                dgemv(b'T', mm, i, 1.0, &a[i + 1..], lda, &v, 0.0, &mut wi[..i]);
                let x = wi[..i].to_vec();
                dgemv(b'N', mm, i, -1.0, &wl[i + 1..], ldw, &x, 1.0, &mut wi[i + 1..i + 1 + mm]);
            }
            dscal(mm, tau[i], &mut wi[i + 1..i + 1 + mm], 1);
            let alpha = -0.5 * tau[i] * ddot(mm, &wi[i + 1..], 1, &v, 1);
            daxpy(mm, alpha, &v, 1, &mut wi[i + 1..i + 1 + mm], 1);
        }
    }
}

/// `dsytrd('L', n, A, lda, d, e, tau, work, lwork)` (dsytrd.f): `Q' A Q = T`, tridiagonal,
/// from the lower triangle of `A`. The block size is 32, or `lwork / n` where the workspace
/// is shorter than `32 n` (R's `eigen` passes `28 n`); orders up to 32 and the last 32
/// columns or more are done by the unblocked [`dsytd2_lower`].
pub fn dsytrd_lower(n: usize, a: &mut [f64], lda: usize, d: &mut [f64], e: &mut [f64], tau: &mut [f64], lwork: usize) {
    if n == 0 { return; }
    let mut nb = 32usize;
    let mut nx = n;
    let ldwork = n;
    if nb > 1 && nb < n {
        nx = nb.max(32);
        if nx < n {
            if lwork < ldwork * nb {
                nb = (lwork / ldwork).max(1);
                if nb < 2 { nx = n; }
            }
        } else {
            nx = n;
        }
    } else {
        nb = 1;
    }
    let mut work = vec![0.0f64; ldwork * nb];
    let mut i = 0;
    while i + nx < n {
        dlatrd_lower(n - i, nb, &mut a[i + i * lda..], lda, &mut e[i..], &mut tau[i..], &mut work, ldwork);
        {
            let (left, right) = a.split_at_mut((i + nb) * lda);
            dsyr2k_lower(b'N', n - i - nb, nb, -1.0, &left[i + nb + i * lda..], lda, &work[nb..], ldwork, 1.0, &mut right[i + nb..], lda);
        }
        for j in i..i + nb {
            a[j + 1 + j * lda] = e[j];
            d[j] = a[j + j * lda];
        }
        i += nb;
    }
    dsytd2_lower(n - i, &mut a[i + i * lda..], lda, &mut d[i..], &mut e[i..], &mut tau[i..]);
}

/// `DLAMCH('Precision')`.
const PREC: f64 = 2.220446049250313e-16;

/// `DSYEVR('N', 'A', 'L', N, A, LDA, ..., ABSTOL = 0, M, W, ...)` (dsyevr.f) with the
/// workspace the routine asks for (`33 N`), as R's `eigen(x, symmetric = TRUE,
/// only.values = TRUE)` calls it: all eigenvalues of the symmetric matrix in the lower
/// triangle of `a` (destroyed), ascending, into `w`. The value is `INFO`.
///
/// The matrix is scaled when its largest absolute element is outside `[RMIN, RMAX]`,
/// reduced by [`dsytrd_lower`] with the workspace `28 N`, and `dsterf` finds the eigenvalues.
/// Where `dsterf` does not converge the original goes on to `dstebz` (bisection, in one
/// ascending order); that path is written here but no case of the key reaches it.
pub fn dsyevr_values_lower(n: usize, a: &mut [f64], lda: usize, w: &mut [f64]) -> i32 {
    if n == 0 { return 0; }
    if n == 1 { w[0] = a[0]; return 0; }
    let smlnum = SAFMIN / PREC;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = { let (x, y) = (bignum.sqrt(), 1.0 / SAFMIN.sqrt().sqrt()); if x < y { x } else { y } };
    let anrm = dlansy_max_lower(n, a, lda);
    let mut sigma = 0.0;
    let mut scaled = false;
    if anrm > 0.0 && anrm < rmin { scaled = true; sigma = rmin / anrm; } else if anrm > rmax { scaled = true; sigma = rmax / anrm; }
    if scaled { for j in 0..n { dscal(n - j, sigma, &mut a[j + j * lda..], 1); } }
    let (mut d, mut e, mut tau) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    dsytrd_lower(n, a, lda, &mut d, &mut e, &mut tau, 28 * n);
    w[..n].copy_from_slice(&d);
    let mut ee = e.clone();
    let mut info = dsterf(n, w, &mut ee);
    let mut m = n;
    if info != 0 {
        let (mut iblock, mut isplit) = (vec![0i32; n], vec![0i32; n]);
        let b = dstebz(n, 0.0, &d, &e, w, &mut iblock, &mut isplit);
        m = b.m as usize;
        info = b.info;
        // ORDER = 'E': the eigenvalues of all blocks in one ascending order
        w[..m].sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    }
    if scaled {
        let imax = if info == 0 { m } else { (info - 1) as usize };
        dscal(imax, 1.0 / sigma, w, 1);
    }
    info
}

/// `DLAMCH('Epsilon')`.
const EPS: f64 = 1.1102230246251565e-16;

/// `MAXLOC` of gfortran over a slice: the place (from 0) of the first largest element that
/// is not a NaN; 0 when all are NaN.
fn maxloc(x: &[f64]) -> usize {
    let mut best: Option<usize> = None;
    for (i, &v) in x.iter().enumerate() {
        if v.is_nan() { continue; }
        match best { None => best = Some(i), Some(b) => if v > x[b] { best = Some(i) } }
    }
    best.unwrap_or(0)
}

/// The result of [`dpstrf_upper`].
#[derive(Clone, Debug, PartialEq)]
pub struct Pstrf {
    /// `PIV`: the column of the matrix (counted from 1) at each position.
    pub piv: Vec<i32>,
    pub rank: usize,
    /// `INFO`: 0, or 1 when the matrix is rank deficient or not positive semidefinite.
    pub info: i32,
}

/// `DPSTRF('U', N, A, LDA, PIV, RANK, TOL, WORK, INFO)` (dpstrf.f, dpstf2.f): the Cholesky
/// factorisation with complete pivoting `P' A P = U' U` of the symmetric matrix in the upper
/// triangle of `a`, which receives `U`. A negative `tol` stands for `N * eps * max(diag)`.
/// Up to order 64 the unblocked `dpstf2` runs; above it blocks of 64 columns, each followed
/// by a `dsyrk` on the rest.
pub fn dpstrf_upper(n: usize, a: &mut [f64], lda: usize, tol: f64) -> Pstrf {
    let mut piv: Vec<i32> = (1..=n as i32).collect();
    if n == 0 { return Pstrf { piv, rank: 0, info: 0 }; }
    let nb = if 64 >= n { n } else { 64 };
    let mut work = vec![0.0f64; 2 * n];
    let mut pvt = 0usize;
    let mut ajj = a[0];
    for i in 1..n { if a[i + i * lda] > ajj { pvt = i; ajj = a[i + i * lda]; } }
    if ajj <= 0.0 || ajj.is_nan() { return Pstrf { piv, rank: 0, info: 1 }; }
    let dstop = if tol < 0.0 { n as f64 * EPS * ajj } else { tol };
    let mut k = 0;
    while k < n {
        let jb = nb.min(n - k);
        for v in work[k..n].iter_mut() { *v = 0.0; }
        for j in k..k + jb {
            for i in j..n {
                if j > k { let t = a[j - 1 + i * lda]; work[i] += t * t; }
                work[n + i] = a[i + i * lda] - work[i];
            }
            if j > 0 {
                pvt = maxloc(&work[n + j..2 * n]) + j;
                ajj = work[n + pvt];
                if ajj <= dstop || ajj.is_nan() {
                    a[j + j * lda] = ajj;
                    return Pstrf { piv, rank: j, info: 1 };
                }
            }
            if j != pvt {
                a[pvt + pvt * lda] = a[j + j * lda];
                for r in 0..j { a.swap(r + j * lda, r + pvt * lda); }
                for c in pvt + 1..n { a.swap(j + c * lda, pvt + c * lda); }
                for t in 0..pvt - j - 1 { a.swap(j + (j + 1 + t) * lda, j + 1 + t + pvt * lda); }
                work.swap(j, pvt);
                piv.swap(j, pvt);
            }
            ajj = ajj.sqrt();
            a[j + j * lda] = ajj;
            if j + 1 < n {
                // row j right of the diagonal: minus the rows k..j of the block times column j,
                // through `dgemv` with a step in `y`
                let x: Vec<f64> = a[k + j * lda..j + j * lda].to_vec();
                let mut row: Vec<f64> = (j + 1..n).map(|c| a[j + c * lda]).collect();
                if j > k { dgemv_t_step_y(j - k, n - j - 1, -1.0, &a[k + (j + 1) * lda..], lda, &x, &mut row, 1, false); }
                dscal(n - j - 1, 1.0 / ajj, &mut row, 1);
                for (t, c) in (j + 1..n).enumerate() { a[j + c * lda] = row[t]; }
            }
        }
        if k + jb < n {
            let j = k + jb;
            let (left, right) = a.split_at_mut(j * lda);
            let _ = left;
            let block: Vec<f64> = (0..n - j).flat_map(|c| right[k + c * lda..k + c * lda + jb].to_vec()).collect();
            dsyrk(b'U', b'T', n - j, jb, -1.0, &block, jb, 1.0, &mut right[j..], lda);
        }
        k += nb;
    }
    Pstrf { piv, rank: n, info: 0 }
}

// ---------------------------------------------------------------------------------------------
// QR of a matrix of up to 32 columns: dgeqrf and dorgqr, through dgeqr2 and dorg2r

/// `DLAMCH('Overflow')`.
const HUGEVAL: f64 = f64::MAX;

/// `DNRM2(n, x, incx)` through the library's interface (interface/nrm2.c): `|x[0]|` for one
/// element, else [`super::dnrm2`] (the x87 kernel). The two differ for one element only in
/// the sign of a NaN.
fn dnrm2_interface(n: usize, x: &[f64], incx: usize) -> f64 {
    if n == 1 { return x[0].abs(); }
    dnrm2(n, x, incx)
}

/// `dlapy2(x, y)` of the LAPACK that OpenBLAS 0.3.34 bundles: `sqrt(x^2 + y^2)` without
/// unnecessary overflow. A NaN argument is the result (`y` before `x`); where the larger
/// magnitude is infinite the result is +Inf (that of LAPACK 3.9.0,
/// [`crate::v039::dense::dlapy2`], is NaN when both are infinite).
pub fn dlapy2(x: f64, y: f64) -> f64 {
    if y.is_nan() { return y; }
    if x.is_nan() { return x; }
    let (xa, ya) = (x.abs(), y.abs());
    let w = if xa >= ya { xa } else { ya };
    let z = if xa <= ya { xa } else { ya };
    if z == 0.0 || w > HUGEVAL { w } else { let q = z / w; w * (1.0 + q * q).sqrt() }
}

/// `dlarfg(n, alpha, x, incx, tau)` of the bundled LAPACK on the BLAS of 0.3.34: the
/// elementary reflector `H = I - tau v v'` with `H (alpha, x)' = (beta, 0)'`; `alpha` becomes
/// `beta`, the `n - 1` elements of `x` (step `incx`) the rest of `v`, and `tau` is returned.
/// The norm is [`super::dnrm2`] (the x87 kernel), the scaling [`super::dscal`].
///
/// [`dlarfg`] (0.3.9's, kept for [`dsytrd_lower`]) gives the same bits except where both
/// `alpha` and the norm are infinite (its `dlapy2`) or `1 / (alpha - beta)` is zero (its
/// `dscal` sets the elements to zero, 0.3.34's multiplies).
pub fn dlarfg_inc(n: usize, alpha: &mut f64, x: &mut [f64], incx: usize) -> f64 {
    if n <= 1 { return 0.0; }
    let mut xnorm = dnrm2_interface(n - 1, x, incx);
    if xnorm == 0.0 { return 0.0; }
    // BETA = -SIGN(DLAPY2(ALPHA, XNORM), ALPHA), as the compiled code keeps it: t = SIGN(...)
    // and BETA = -t; TAU = (BETA - ALPHA) / BETA as -(BETA - ALPHA) / t, and
    // 1 / (ALPHA - BETA) as 1 / (t + ALPHA), which are the same numbers
    let mut t = dlapy2(*alpha, xnorm).copysign(*alpha);
    let safmin = SAFMIN / EPS;
    let mut knt = 0;
    if t.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, incx);
            t *= rsafmn;
            *alpha *= rsafmn;
            if !(t.abs() < safmin && knt < 20) { break; }
        }
        xnorm = dnrm2_interface(n - 1, x, incx);
        t = dlapy2(*alpha, xnorm).copysign(*alpha);
    }
    let mut beta = -t;
    let tau = -(beta - *alpha) / t;
    dscal(n - 1, 1.0 / (t + *alpha), x, incx);
    for _ in 0..knt { beta *= safmin; }
    *alpha = beta;
    tau
}

/// `ILADLC(m, n, A, lda)`: the number of the last column of `A` with an element that is not
/// zero (a NaN is not zero), 0 if there is none.
fn iladlc(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if n == 0 { return 0; }
    if a[(n - 1) * lda] != 0.0 || a[m - 1 + (n - 1) * lda] != 0.0 { return n; }
    for j in (0..n).rev() {
        if (0..m).any(|i| a[i + j * lda] != 0.0) { return j + 1; }
    }
    0
}

/// `dlarf1f('L', m, n, v, incv, tau, C, ldc, work)` (dlarf1f.f): `C = (I - tau v v') C` for
/// the `m x n` matrix `C`, where the first element of `v` is taken to be 1 and not read.
/// Nothing is done for `tau == 0`. Trailing zeros of `v` and trailing zero columns of `C`
/// are left out; with `v` of one element `C`'s first row is scaled by `1 - tau`
/// ([`super::dscal`]); otherwise `w = C(2:, :)' v(2:)` ([`super::dgemv`]), `w += C(1, :)'`
/// and `C(1, :) -= tau w'` ([`super::daxpy`]), and `C(2:, :) -= tau v(2:) w'` (`dger`).
/// `work` holds at least `n` elements.
#[allow(clippy::too_many_arguments)]
pub fn dlarf1f_left(m: usize, n: usize, v: &[f64], incv: usize, tau: f64, c: &mut [f64], ldc: usize, work: &mut [f64]) {
    let mut lastv = 1usize;
    let mut lastc = 0usize;
    if tau != 0.0 {
        lastv = m;
        let mut i = (lastv - 1) * incv;
        while lastv > 1 && v[i] == 0.0 { lastv -= 1; i -= incv; }
        lastc = iladlc(lastv, n, c, ldc);
    }
    if lastc == 0 { return; }
    if lastv == 1 {
        dscal(lastc, 1.0 - tau, c, ldc);
        return;
    }
    let copy: Vec<f64>;
    let vt: &[f64] = if incv == 1 { &v[1..lastv] } else { copy = (1..lastv).map(|i| v[i * incv]).collect(); &copy };
    dgemv(b'T', lastv - 1, lastc, 1.0, &c[1..], ldc, vt, 0.0, &mut work[..lastc]);
    daxpy(lastc, 1.0, c, ldc, work, 1);
    daxpy(lastc, -tau, work, 1, c, ldc);
    dger(lastv - 1, lastc, -tau, vt, &work[..lastc], &mut c[1..], ldc);
}

/// `dgeqr2(m, n, A, lda, tau, work, info)` (dgeqr2.f): the QR factorisation `A = Q R` column
/// by column, each column's reflector by [`dlarfg_inc`] and applied to the columns right of
/// it by [`dlarf1f_left`]. `R` is left in the upper triangle, the reflectors below it, their
/// factors in `tau` (`min(m, n)` elements).
pub fn dgeqr2(m: usize, n: usize, a: &mut [f64], lda: usize, tau: &mut [f64]) {
    let k = m.min(n);
    let mut work = vec![0.0f64; n];
    for i in 0..k {
        {
            let col = &mut a[i * lda..];
            let (head, tail) = col.split_at_mut(i + 1);
            tau[i] = dlarfg_inc(m - i, &mut head[i], tail, 1);
        }
        if i + 1 < n {
            let (left, right) = a.split_at_mut((i + 1) * lda);
            dlarf1f_left(m - i, n - i - 1, &left[i + i * lda..], 1, tau[i], &mut right[i..], lda, &mut work);
        }
    }
}

/// `dgeqrf(m, n, A, lda, tau, work, lwork, info)` (dgeqrf.f) for `min(m, n) <= 32`, where
/// the routine takes the unblocked [`dgeqr2`] whatever the workspace (the block size is 32).
/// A matrix with more columns and rows is not ported (a panic).
pub fn dgeqrf(m: usize, n: usize, a: &mut [f64], lda: usize, tau: &mut [f64]) {
    let k = m.min(n);
    assert!(k <= 32, "fast_openblas::v0334::lapack::dgeqrf: min(m, n) = {k} is above 32, where LAPACK may take its blocked code, which is not ported");
    if k == 0 { return; }
    dgeqr2(m, n, a, lda, tau);
}

/// `dorg2r(m, n, k, A, lda, tau, work, info)` (dorg2r.f): the first `n` columns of the
/// orthogonal matrix `Q` of `k` reflectors as [`dgeqr2`] leaves them (`k <= n <= m`),
/// overwriting `A`: columns `k + 1..n` start as those of the unit matrix, then each
/// reflector from the last is applied by [`dlarf1f_left`] and its own column formed.
pub fn dorg2r(m: usize, n: usize, k: usize, a: &mut [f64], lda: usize, tau: &[f64]) {
    assert!(n <= m && k <= n, "dorg2r: k <= n <= m");
    if n == 0 { return; }
    for j in k..n {
        for l in 0..m { a[l + j * lda] = 0.0; }
        a[j + j * lda] = 1.0;
    }
    let mut work = vec![0.0f64; n];
    for i in (0..k).rev() {
        if i + 1 < n {
            let (left, right) = a.split_at_mut((i + 1) * lda);
            dlarf1f_left(m - i, n - i - 1, &left[i + i * lda..], 1, tau[i], &mut right[i..], lda, &mut work);
        }
        if i + 1 < m { dscal(m - i - 1, -tau[i], &mut a[i + 1 + i * lda..], 1); }
        a[i + i * lda] = 1.0 - tau[i];
        for l in 0..i { a[l + i * lda] = 0.0; }
    }
}

/// `dorgqr(m, n, k, A, lda, tau, work, lwork, info)` (dorgqr.f) for `k <= 32`, where the
/// routine takes the unblocked [`dorg2r`] whatever the workspace: after [`dgeqrf`] the first
/// `n` columns of `Q` (`k <= n <= m`). Armadillo's `qr_econ(Q, R, X)` of a tall `X` is
/// [`dgeqrf`] on `X`, `R` taken from the upper triangle, and this with `n = k` = columns.
/// More reflectors are not ported (a panic).
pub fn dorgqr(m: usize, n: usize, k: usize, a: &mut [f64], lda: usize, tau: &[f64]) {
    assert!(k <= 32, "fast_openblas::v0334::lapack::dorgqr: k = {k} is above 32, where LAPACK may take its blocked code, which is not ported");
    dorg2r(m, n, k, a, lda, tau);
}

// ---------------------------------------------------------------------------------------------
// The inverse of a small positive definite matrix: dpotrf and dpotri of the lower triangle

/// `y += alpha * A x` (the `gemv` kernel without transposition, kernel/x86_64/dgemv_n_4.c)
/// where the library's `x` has a step other than 1 (here copied to `x`): the rows in whole
/// fours take the columns four at a time as with a step of 1, but then each column left over
/// on its own (`y += a (x alpha)`), never two together; the last `m & 3` rows as always.
#[allow(clippy::too_many_arguments)]
fn dgemv_n_xstride(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    if m == 0 || n == 0 { return; }
    let n4 = n & !3;
    for i in 0..m & !3 {
        let at = |j: usize| a[i + j * lda];
        let mut yi = y[i];
        let mut j = 0;
        while j < n4 {
            let t4 = fma(at(j + 2), x[j + 2], at(j) * x[j]);
            let t5 = fma(at(j + 3), x[j + 3], at(j + 1) * x[j + 1]);
            yi = fma(alpha, t5 + t4, yi);
            j += 4;
        }
        while j < n { yi += at(j) * (x[j] * alpha); j += 1; }
        y[i] = yi;
    }
    super::dtail_n(m, n, alpha, a, lda, x, y);
}

/// `dpotrf('L', n, A, lda, info)` for `n <= 32`, where OpenBLAS 0.3.34 (its own `potrf`, not
/// LAPACK's) factorises column by column (lapack/potrf/potrf_L_single.c hands an order up to
/// half its `DTB_ENTRIES` of 64 to lapack/potf2/potf2_L.c). For each column `j`:
/// `ajj = A(j, j) - L(j, :j) . L(j, :j)` ([`super::ddot`] along the row); if `ajj <= 0` the
/// routine stops with `info = j + 1` and `ajj` in `A(j, j)` (a NaN does not stop it); else
/// `L(j, j) = sqrt(ajj)` and the column below it is `A(j+1:, j) - L(j+1:, :j) L(j, :j)'`
/// (the `gemv` kernel, with the row as a vector of step `lda`) times `1 / L(j, j)` (`dscal`
/// as the library calls it inside: +0 for a factor of 0). The upper triangle is not touched.
/// Returns `info`.
pub fn dpotrf_lower_small(n: usize, a: &mut [f64], lda: usize) -> usize {
    assert!(n <= 32, "fast_openblas::v0334::lapack::dpotrf_lower_small: n = {n} is above 32, where OpenBLAS takes its blocked code, which is not ported");
    let mut xrow = vec![0.0f64; n];
    for j in 0..n {
        let d = ddot(j, &a[j..], lda, &a[j..], lda);
        let ajj = a[j + j * lda] - d;
        if ajj <= 0.0 { a[j + j * lda] = ajj; return j + 1; }
        let ajj = ajj.sqrt();
        a[j + j * lda] = ajj;
        let i = n - j - 1;
        if i > 0 {
            if j > 0 {
                for k in 0..j { xrow[k] = a[j + k * lda]; }
                let (left, right) = a.split_at_mut(j * lda);
                dgemv_n_xstride(i, j, -1.0, &left[j + 1..], lda, &xrow[..j], &mut right[j + 1..j + 1 + i]);
            }
            crate::v039::dscal(i, 1.0 / ajj, &mut a[j + 1 + j * lda..], 1);
        }
    }
    0
}

/// `dpotri('L', n, A, lda, info)` for `n <= 32`, after [`dpotrf_lower_small`]. The library's
/// `dpotri` is LAPACK's (dpotri.f), which calls OpenBLAS 0.3.34's own `dtrtri` and `dlauum`.
/// `dtrtri` (interface/lapack/trtri.c) first looks for a zero on the diagonal: if there is one,
/// `info` is its place (from 1) and `A` is left as it is. Otherwise, for these orders column by
/// column, the inverse of the triangle (lapack/trti2/trti2_L.c), from the last column:
/// `L(j, j) = 1 / L(j, j)`, the column below it times the inverse of the triangle after it
/// (`dtrmv`, driver/level2/trmv_L.c: from the bottom, [`super::daxpy`]'s kernel and a product
/// per element) and times `-L(j, j)`. Then its product with its transpose
/// (lapack/lauu2/lauu2_L.c), row by row: the row up to the diagonal times its diagonal
/// element, the diagonal plus the dot product of the column below it with itself, and the row
/// plus the product of the transposed rows below with that column (the `gemv` kernel with a
/// step of `lda` in `y`). The lower triangle holds the inverse, the upper one is not touched.
/// Returns `info`. (Where the diagonal holds both a zero and a NaN, the library's search may
/// not find the zero; that case is not in the key.)
pub fn dpotri_lower_small(n: usize, a: &mut [f64], lda: usize) -> usize {
    assert!(n <= 32, "fast_openblas::v0334::lapack::dpotri_lower_small: n = {n} is above 32, where OpenBLAS takes its blocked code, which is not ported");
    if let Some(j) = (0..n).find(|&j| a[j + j * lda] == 0.0) { return j + 1; }
    let mut x = vec![0.0f64; n];
    for j in (0..n).rev() {
        let ajj = 1.0 / a[j + j * lda];
        a[j + j * lda] = ajj;
        let m = n - j - 1;
        if m == 0 { continue; }
        x[..m].copy_from_slice(&a[j + 1 + j * lda..n + j * lda]);
        for i in 0..m {
            let d = m - 1 - i;
            let col = &a[(j + 1 + d) * lda + j + 1..];
            if i > 0 {
                let xd = x[d];
                let (_, tail) = x.split_at_mut(d + 1);
                super::daxpy_k(i, xd, &col[d + 1..d + 1 + i], 1, &mut tail[..i], 1);
            }
            x[d] *= col[d];
        }
        a[j + 1 + j * lda..n + j * lda].copy_from_slice(&x[..m]);
        crate::v039::dscal(m, -ajj, &mut a[j + 1 + j * lda..], 1);
    }
    let mut yrow = vec![0.0f64; 2 * n];
    for i in 0..n {
        let aii = a[i + i * lda];
        crate::v039::dscal(i + 1, aii, &mut a[i..], lda);
        if i + 1 < n {
            let m = n - i - 1;
            let col: Vec<f64> = a[i + 1 + i * lda..n + i * lda].to_vec();
            let d = ddot(m, &col, 1, &col, 1);
            a[i + i * lda] += d;
            if i > 0 {
                for k in 0..i { yrow[2 * k] = a[i + k * lda]; }
                // y is a row of A itself: the library's memory of A and of y overlap
                dgemv_t_step_y(m, i, 1.0, &a[i + 1..], lda, &col, &mut yrow, 2, false);
                for k in 0..i { a[i + k * lda] = yrow[2 * k]; }
            }
        }
    }
    0
}
