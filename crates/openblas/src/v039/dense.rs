// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The dense part of LAPACK 3.9.0's `dsyevr` as OpenBLAS 0.3.9 bundles it (the reference
//! Fortran, compiled without contraction), on this module's BLAS: the reduction of a
//! symmetric matrix to tridiagonal form from its lower triangle (`dsytrd` with `dlatrd`,
//! `dsytd2`, `dlarfg`) and the product of its orthogonal matrix with another matrix
//! (`dormtr` with `dormqr`, `dorm2r`, `dlarf`, `dlarft`, `dlarfb`).
//!
//! Matrices are stored by columns. A routine takes the length of the workspace its caller
//! would pass (`lwork`), because the original chooses its block size from it.
use super::{daxpy, ddot, dgemm, dgemv, dgemv_inc, dger, dnrm2, dscal, dsymv_lower, dsyr2_lower, dsyr2k_lower, dtrmm_right, dtrmv};

/// `DLAMCH('S')`, the smallest normal number.
pub const SAFMIN: f64 = f64::MIN_POSITIVE;
/// `DLAMCH('E')`, half the distance from 1 to the next number.
pub const EPS: f64 = 1.1102230246251565e-16;

/// `dlapy2(x, y)`: `sqrt(x^2 + y^2)` without unnecessary overflow.
pub fn dlapy2(x: f64, y: f64) -> f64 {
    if y.is_nan() { return y; }
    if x.is_nan() { return x; }
    let (xa, ya) = (x.abs(), y.abs());
    let (w, z) = (if xa >= ya { xa } else { ya }, if xa <= ya { xa } else { ya });
    if z == 0.0 { w } else { let q = z / w; w * (1.0 + q * q).sqrt() }
}

/// `dlarfg(n, alpha, x, 1, tau)`: the elementary reflector `H = I - tau v v'` with
/// `H (alpha, x)' = (beta, 0)'`; `alpha` becomes `beta`, `x` (of `n - 1` elements) the rest of
/// `v`, and `tau` is returned.
pub fn dlarfg(n: usize, alpha: &mut f64, x: &mut [f64]) -> f64 {
    if n <= 1 { return 0.0; }
    let mut xnorm = dnrm2(n - 1, x, 1);
    if xnorm == 0.0 { return 0.0; }
    let mut beta = -dlapy2(*alpha, xnorm).copysign(*alpha);
    let safmin = SAFMIN / EPS;
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, 1);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) { break; }
        }
        xnorm = dnrm2(n - 1, x, 1);
        beta = -dlapy2(*alpha, xnorm).copysign(*alpha);
    }
    let tau = (beta - *alpha) / beta;
    dscal(n - 1, 1.0 / (*alpha - beta), x, 1);
    for _ in 0..knt { beta *= safmin; }
    *alpha = beta;
    tau
}

/// `dlatrd('L', n, nb, A, lda, e, tau, W, ldw)`: the first `nb` columns of the reduction, and
/// the matrix `W` with which the rest of `A` is updated.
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

/// `dsytd2('L', n, A, lda, d, e, tau)`: the reduction one column at a time.
pub fn dsytd2_lower(n: usize, a: &mut [f64], lda: usize, d: &mut [f64], e: &mut [f64], tau: &mut [f64]) {
    if n == 0 { return; }
    for i in 0..n - 1 {
        let mm = n - i - 1;
        let taui = {
            let col = &mut a[i * lda..i * lda + n];
            let (head, tail) = col.split_at_mut(i + 2);
            let t = dlarfg(mm, &mut head[i + 1], tail);
            e[i] = head[i + 1];
            t
        };
        if taui != 0.0 {
            a[i * lda + i + 1] = 1.0;
            let v: Vec<f64> = a[i * lda + i + 1..i * lda + n].to_vec();
            let t = &mut tau[i..i + mm];
            dsymv_lower(mm, taui, &a[(i + 1) * lda + i + 1..], lda, &v, 0.0, t);
            let alpha = -0.5 * taui * ddot(mm, t, 1, &v, 1);
            daxpy(mm, alpha, &v, 1, t, 1);
            dsyr2_lower(mm, -1.0, &v, t, &mut a[(i + 1) * lda + i + 1..], lda);
            a[i * lda + i + 1] = e[i];
        }
        d[i] = a[i * lda + i];
        tau[i] = taui;
    }
    d[n - 1] = a[(n - 1) * lda + n - 1];
}

/// `dsytrd('L', n, A, lda, d, e, tau, work, lwork)`: `Q' A Q = T`, tridiagonal, from the lower
/// triangle of `A`. `d` (`n`) and `e` (`n - 1`) get the diagonal and the off-diagonal of `T`,
/// `A` below its diagonal and `tau` (`n - 1`) the reflectors of `Q`. The block size is 32, or
/// `lwork / n` where the workspace is shorter than `32 n` (the unblocked routine below 2);
/// the last 32 columns or more are always done unblocked.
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

/// `dlansy('M', 'L', n, A, lda)`: the largest absolute value in the lower triangle (a NaN if
/// there is one).
pub fn dlansy_max_lower(n: usize, a: &[f64], lda: usize) -> f64 {
    let mut value = 0.0f64;
    for j in 0..n {
        for i in j..n {
            let s = a[i + j * lda].abs();
            if value < s || s.is_nan() { value = s; }
        }
    }
    value
}

/// `iladlc(m, n, A, lda)`: the number of the last column of `A` that is not all zero.
fn iladlc(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if n == 0 { return 0; }
    if a[(n - 1) * lda] != 0.0 || a[m - 1 + (n - 1) * lda] != 0.0 { return n; }
    for j in (0..n).rev() {
        if (0..m).any(|i| a[i + j * lda] != 0.0) { return j + 1; }
    }
    0
}

/// `dlarf('L', m, n, v, 1, tau, C, ldc, work)`: `C = (I - tau v v') C`.
pub fn dlarf_left(m: usize, n: usize, v: &[f64], tau: f64, c: &mut [f64], ldc: usize) {
    if tau == 0.0 { return; }
    let mut lastv = m;
    while lastv > 0 && v[lastv - 1] == 0.0 { lastv -= 1; }
    if lastv == 0 { return; }
    let lastc = iladlc(lastv, n, c, ldc);
    let mut work = vec![0.0f64; lastc];
    dgemv(b'T', lastv, lastc, 1.0, c, ldc, v, 0.0, &mut work);
    dger(lastv, lastc, -tau, v, &work, c, ldc);
}

/// `dlarft('F', 'C', n, k, V, ldv, tau, T, ldt)`: the triangular factor `T` of the block
/// reflector `I - V T V'` of `k` reflectors of order `n`.
pub fn dlarft_forward_columns(n: usize, k: usize, v: &[f64], ldv: usize, tau: &[f64], t: &mut [f64], ldt: usize) {
    if n == 0 { return; }
    let mut prevlastv = n;
    for i in 0..k {
        // i counts from 0; the original's I is i + 1
        prevlastv = prevlastv.max(i + 1);
        if tau[i] == 0.0 {
            for j in 0..=i { t[j + i * ldt] = 0.0; }
        } else {
            let mut lastv = n;
            while lastv > i + 1 && v[lastv - 1 + i * ldv] == 0.0 { lastv -= 1; }
            for j in 0..i { t[j + i * ldt] = -tau[i] * v[i + j * ldv]; }
            let jj = lastv.min(prevlastv);
            let (tl, ti) = t.split_at_mut(i * ldt);
            dgemv(b'T', jj - (i + 1), i, -tau[i], &v[i + 1..], ldv, &v[i + 1 + i * ldv..], 1.0, &mut ti[..i]);
            dtrmv(b'U', b'N', b'N', i, tl, ldt, &mut ti[..i]);
            ti[i] = tau[i];
            prevlastv = if i > 0 { prevlastv.max(lastv) } else { lastv };
        }
    }
}

/// `dlarfb('L', 'N', 'F', 'C', m, n, k, V, ldv, T, ldt, C, ldc, work, ldwork)`:
/// `C = (I - V T V') C` with `V` of `m` rows and `k` columns, unit lower trapezoidal.
#[allow(clippy::too_many_arguments)]
pub fn dlarfb_left_notrans(m: usize, n: usize, k: usize, v: &[f64], ldv: usize, t: &[f64], ldt: usize, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 { return; }
    let ldw = n;
    let mut work = vec![0.0f64; ldw * k];
    for j in 0..k { for i in 0..n { work[i + j * ldw] = c[j + i * ldc]; } }
    dtrmm_right(b'L', b'N', b'U', n, k, 1.0, v, ldv, &mut work, ldw);
    if m > k { dgemm(b'T', b'N', n, k, m - k, 1.0, &c[k..], ldc, &v[k..], ldv, 1.0, &mut work, ldw); }
    dtrmm_right(b'U', b'T', b'N', n, k, 1.0, t, ldt, &mut work, ldw);
    if m > k { dgemm(b'N', b'T', m - k, n, k, -1.0, &v[k..], ldv, &work, ldw, 1.0, &mut c[k..], ldc); }
    dtrmm_right(b'L', b'T', b'U', n, k, 1.0, v, ldv, &mut work, ldw);
    for j in 0..k { for i in 0..n { c[j + i * ldc] -= work[i + j * ldw]; } }
}

/// `dorm2r('L', 'N', m, n, k, A, lda, tau, C, ldc, work)`: `C = Q C`, one reflector at a time.
#[allow(clippy::too_many_arguments)]
pub fn dorm2r_left_notrans(m: usize, n: usize, k: usize, a: &[f64], lda: usize, tau: &[f64], c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 || k == 0 { return; }
    for i in (0..k).rev() {
        let mi = m - i;
        let mut v = a[i + i * lda..i + i * lda + mi].to_vec();
        v[0] = 1.0;
        dlarf_left(mi, n, &v, tau[i], &mut c[i..], ldc);
    }
}

/// `dormqr('L', 'N', m, n, k, A, lda, tau, C, ldc, work, lwork)`: `C = Q C` where `Q` is the
/// product of the `k` reflectors in the columns of `A`. Blocks of 32 reflectors, or of
/// `(lwork - 4160) / n` where the workspace is shorter than `32 n + 4160`; one reflector at a
/// time where that is below 2 or not below `k`.
#[allow(clippy::too_many_arguments)]
pub fn dormqr_left_notrans(m: usize, n: usize, k: usize, a: &[f64], lda: usize, tau: &[f64], c: &mut [f64], ldc: usize, lwork: usize) {
    const NBMAX: usize = 64;
    const LDT: usize = NBMAX + 1;
    const TSIZE: usize = LDT * NBMAX;
    if m == 0 || n == 0 || k == 0 { return; }
    let nw = n;
    let mut nb = 32i64;
    if nb > 1 && nb < k as i64 && lwork < nw * 32 + TSIZE {
        nb = (lwork as i64 - TSIZE as i64) / nw as i64;
    }
    if nb < 2 || nb >= k as i64 {
        dorm2r_left_notrans(m, n, k, a, lda, tau, c, ldc);
        return;
    }
    let nb = nb as usize;
    let mut t = vec![0.0f64; LDT * NBMAX];
    let mut i = ((k - 1) / nb) * nb;
    loop {
        let ib = nb.min(k - i);
        dlarft_forward_columns(m - i, ib, &a[i + i * lda..], lda, &tau[i..], &mut t, LDT);
        dlarfb_left_notrans(m - i, n, ib, &a[i + i * lda..], lda, &t, LDT, &mut c[i..], ldc);
        if i == 0 { break; }
        i -= nb;
    }
}

/// `dormtr('L', 'L', 'N', m, n, A, lda, tau, C, ldc, work, lwork)`: `C = Q C` with the `Q` of
/// [`dsytrd_lower`] (`A` and `tau` as it left them); `C` has `m` rows and `n` columns.
#[allow(clippy::too_many_arguments)]
pub fn dormtr_left_lower_notrans(m: usize, n: usize, a: &[f64], lda: usize, tau: &[f64], c: &mut [f64], ldc: usize, lwork: usize) {
    if m == 0 || n == 0 || m == 1 { return; }
    dormqr_left_notrans(m - 1, n, m - 1, &a[1..], lda, tau, &mut c[1..], ldc, lwork);
}
