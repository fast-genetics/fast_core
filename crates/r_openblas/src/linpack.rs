// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! R's LINPACK QR (src/appl/dqrdc2.f, dqrsl.f, dqrls.f, dqrutl.f of R 4.5.2), with the level-1
//! BLAS of OpenBLAS 0.3.34 where the Fortran calls `ddot`, `daxpy`, `dscal` and `dnrm2`.
use crate::Matrix;
use fast_openblas::v0334::{daxpy, ddot, dnrm2, dscal};

/// dqrdc2: Householder QR of the n x p matrix x (leading dimension ldx), moving a column
/// whose norm has become negligible (below `tol` times its original norm) to the right end.
/// `jpvt` holds the column numbers (from 1) and is permuted with the columns. Returns the rank.
pub fn dqrdc2(x: &mut [f64], ldx: usize, n: usize, p: usize, tol: f64, qraux: &mut [f64], jpvt: &mut [usize]) -> usize {
    let mut work1 = vec![0.0f64; p];
    let mut work2 = vec![0.0f64; p];
    for j in 0..p {
        qraux[j] = dnrm2(n, &x[j * ldx..], 1);
        work1[j] = qraux[j];
        work2[j] = qraux[j];
        if work2[j] == 0.0 { work2[j] = 1.0; }
    }
    let lup = n.min(p);
    let mut k = p + 1;
    for l in 1..=lup {                      // l, k count from 1 as in the Fortran
        while l < k && !(qraux[l - 1] >= work2[l - 1] * tol) {
            for i in 0..n {
                let t = x[i + (l - 1) * ldx];
                for j in l..p { x[i + (j - 1) * ldx] = x[i + j * ldx]; }
                x[i + (p - 1) * ldx] = t;
            }
            let i = jpvt[l - 1];
            let t = qraux[l - 1];
            let tt = work1[l - 1];
            let ttt = work2[l - 1];
            for j in l..p {
                jpvt[j - 1] = jpvt[j];
                qraux[j - 1] = qraux[j];
                work1[j - 1] = work1[j];
                work2[j - 1] = work2[j];
            }
            jpvt[p - 1] = i;
            qraux[p - 1] = t;
            work1[p - 1] = tt;
            work2[p - 1] = ttt;
            k -= 1;
        }
        if l == n { continue; }
        let len = n - l + 1;
        let ll = (l - 1) + (l - 1) * ldx;
        let mut nrmxl = dnrm2(len, &x[ll..], 1);
        if nrmxl == 0.0 { continue; }
        if x[ll] != 0.0 { nrmxl = nrmxl.abs().copysign(x[ll]); }
        dscal(len, 1.0 / nrmxl, &mut x[ll..], 1);
        x[ll] += 1.0;
        for j in l + 1..=p {
            let lj = (l - 1) + (j - 1) * ldx;
            let (left, right) = x.split_at_mut(lj);
            let v = &left[ll..ll + len];
            let col = &mut right[..len];
            let t = -ddot(len, v, 1, col, 1) / v[0];
            daxpy(len, t, v, 1, col, 1);
            if qraux[j - 1] == 0.0 { continue; }
            let r = col[0].abs() / qraux[j - 1];
            let tt = (1.0 - r * r).max(0.0);
            let t = tt;
            if t.abs() < 1e-6 {
                qraux[j - 1] = dnrm2(len - 1, &col[1..], 1);
                work1[j - 1] = qraux[j - 1];
            } else {
                qraux[j - 1] *= t.sqrt();
            }
        }
        qraux[l - 1] = x[ll];
        x[ll] = -nrmxl;
    }
    (k - 1).min(n)
}

/// One Householder transformation of dqrsl applied to v(j..n): the vector is column j of x
/// from the diagonal down, with qraux(j) in place of the diagonal element.
#[inline]
fn house(x: &[f64], ldx: usize, n: usize, j: usize, qraux_j: f64, v: &mut [f64], h: &mut Vec<f64>) {
    h.clear();
    h.extend_from_slice(&x[j + j * ldx..n + j * ldx]);
    h[0] = qraux_j;
    let t = -ddot(n - j, h, 1, &v[j..n], 1) / h[0];
    daxpy(n - j, t, h, 1, &mut v[j..n], 1);
}

/// dqrsl with job 1110, as dqrls calls it: from the QR of dqrdc2 (rank k) and y, the effects
/// Q'y, the coefficients b (k of them) and the residuals.
pub fn dqrsl_1110(x: &[f64], ldx: usize, n: usize, k: usize, qraux: &[f64], y: &[f64], qty: &mut [f64], b: &mut [f64], rsd: &mut [f64]) -> usize {
    let mut info = 0;
    let ju = k.min(n - 1);
    if ju == 0 {
        qty[0] = y[0];
        if x[0] != 0.0 { b[0] = y[0] / x[0]; } else { info = 1; }
        rsd[0] = 0.0;
        return info;
    }
    let mut h = Vec::with_capacity(n);
    qty[..n].copy_from_slice(&y[..n]);
    for j in 0..ju { if qraux[j] != 0.0 { house(x, ldx, n, j, qraux[j], qty, &mut h); } }
    b[..k].copy_from_slice(&qty[..k]);
    if k < n { rsd[k..n].copy_from_slice(&qty[k..n]); }
    for v in rsd[..k].iter_mut() { *v = 0.0; }
    for j in (0..k).rev() {
        if x[j + j * ldx] == 0.0 { info = j + 1; break; }
        b[j] /= x[j + j * ldx];
        if j != 0 {
            let t = -b[j];
            daxpy(j, t, &x[j * ldx..], 1, b, 1);
        }
    }
    for j in (0..ju).rev() { if qraux[j] != 0.0 { house(x, ldx, n, j, qraux[j], rsd, &mut h); } }
    info
}

/// dqrsl with job 10000, as dqrqy calls it: qy = Q y.
pub fn dqrsl_qy(x: &[f64], ldx: usize, n: usize, k: usize, qraux: &[f64], y: &[f64], qy: &mut [f64]) {
    let ju = k.min(n - 1);
    if ju == 0 { qy[0] = y[0]; return; }
    let mut h = Vec::with_capacity(n);
    qy[..n].copy_from_slice(&y[..n]);
    for j in (0..ju).rev() { if qraux[j] != 0.0 { house(x, ldx, n, j, qraux[j], qy, &mut h); } }
}

/// What dqrls (through `Cdqrls`) returns for one response.
#[derive(Clone, Debug, PartialEq)]
pub struct Dqrls {
    pub qr: Matrix,
    /// In the pivoted order; zero beyond the rank.
    pub coefficients: Vec<f64>,
    pub residuals: Vec<f64>,
    pub effects: Vec<f64>,
    pub rank: usize,
    /// The column of x (counted from 0) at each position.
    pub pivot: Vec<usize>,
    pub qraux: Vec<f64>,
}

/// dqrls: reduce x, then solve the least squares problem truncated at the rank.
pub fn dqrls(x: &Matrix, y: &[f64], tol: f64) -> Dqrls {
    let (n, p) = (x.nrow, x.ncol);
    let mut qr = x.clone();
    let mut b = vec![0.0f64; p];
    let mut rsd = y.to_vec();
    let mut qty = y.to_vec();
    let mut qraux = vec![0.0f64; p];
    let mut jpvt: Vec<usize> = (1..=p).collect();
    let k = dqrdc2(&mut qr.data, n, n, p, tol, &mut qraux, &mut jpvt);
    if k > 0 {
        dqrsl_1110(&qr.data, n, n, k, &qraux, y, &mut qty, &mut b, &mut rsd);
    } else {
        rsd.copy_from_slice(y);
    }
    for v in b[k..].iter_mut() { *v = 0.0; }
    Dqrls { qr, coefficients: b, residuals: rsd, effects: qty, rank: k, pivot: jpvt.iter().map(|&j| j - 1).collect(), qraux }
}
