// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `dsterf` of LAPACK 3.9.0: the eigenvalues of a symmetric tridiagonal matrix by the
//! Pal-Walker-Kahan variant of the QL or QR algorithm.
use super::auxil::{dlae2, dlanst_m, dlapy2, dlascl_g, dlasrt};
use super::{EPS_E, M, SAFMIN};

/// `DSTERF(N, D, E, INFO)` (dsterf.f): all eigenvalues of the symmetric tridiagonal matrix
/// with the diagonal `d` and the off-diagonal `e` (`n - 1` numbers), without square roots
/// in the inner loop. `d` receives the eigenvalues in ascending order; `e` is destroyed.
/// Returns `INFO`: 0, or the number of off-diagonal elements that had not converged to
/// zero within `30 * n` iterations.
pub fn dsterf(n: usize, d: &mut [f64], e: &mut [f64]) -> i32 {
    const MAXIT: i32 = 30;
    let n = n as i32;
    let (mut d, mut e) = (M(d), M(e));
    // quick return if possible
    if n <= 1 { return 0; }
    // determine the unit roundoff for this environment
    let eps = EPS_E;
    let eps2 = eps * eps;
    let safmin = SAFMIN;
    let safmax = 1.0 / safmin;
    let ssfmax = safmax.sqrt() / 3.0;
    let ssfmin = safmin.sqrt() / eps2;
    // compute the eigenvalues of the tridiagonal matrix
    let nmaxit = n * MAXIT;
    let mut jtot = 0;
    // determine where the matrix splits and choose QL or QR iteration for each block,
    // according to whether top or bottom diagonal element is smaller
    let mut l1 = 1;
    loop {
        // 10
        if l1 > n {
            // 170: sort eigenvalues in increasing order
            dlasrt(b'I', n, d.0);
            return 0;
        }
        if l1 > 1 { e[l1 - 1] = 0.0; }
        let mut m = l1;
        while m <= n - 1 {
            if e[m].abs() <= (d[m].abs().sqrt() * d[m + 1].abs().sqrt()) * eps {
                e[m] = 0.0;
                break;
            }
            m += 1;
        }
        // 30
        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;
        if lend == l { continue; }
        // scale submatrix in rows and columns l to lend
        let anorm = dlanst_m(lend - l + 1, d.s(l), e.s(l));
        let mut iscale = 0;
        if anorm == 0.0 { continue; }
        if anorm > ssfmax {
            iscale = 1;
            dlascl_g(anorm, ssfmax, lend - l + 1, d.m(l));
            dlascl_g(anorm, ssfmax, lend - l, e.m(l));
        } else if anorm < ssfmin {
            iscale = 2;
            dlascl_g(anorm, ssfmin, lend - l + 1, d.m(l));
            dlascl_g(anorm, ssfmin, lend - l, e.m(l));
        }
        for i in l..=lend - 1 { e[i] = e[i] * e[i]; }
        // choose between QL and QR iteration
        if d[lend].abs() < d[l].abs() {
            lend = lsv;
            l = lendsv;
        }
        if lend >= l {
            // QL iteration: look for small subdiagonal element
            loop {
                // 50
                if l != lend {
                    m = l;
                    while m <= lend - 1 {
                        if e[m].abs() <= eps2 * (d[m] * d[m + 1]).abs() { break; }
                        m += 1;
                    }
                } else {
                    m = lend;
                }
                // 70
                if m < lend { e[m] = 0.0; }
                let mut p = d[l];
                if m == l {
                    // 90: eigenvalue found
                    d[l] = p;
                    l += 1;
                    if l <= lend { continue; }
                    break;
                }
                // if remaining matrix is 2 by 2, use dlae2 to compute its eigenvalues
                if m == l + 1 {
                    let rte = e[l].sqrt();
                    let (rt1, rt2) = dlae2(d[l], rte, d[l + 1]);
                    d[l] = rt1;
                    d[l + 1] = rt2;
                    e[l] = 0.0;
                    l += 2;
                    if l <= lend { continue; }
                    break;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                // form shift
                let rte = e[l].sqrt();
                let mut sigma = (d[l + 1] - p) / (2.0 * rte);
                let mut r = dlapy2(sigma, 1.0);
                sigma = p - (rte / (sigma + r.abs().copysign(sigma)));
                let mut c = 1.0;
                let mut s = 0.0;
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
                // inner loop
                for i in (l..=m - 1).rev() {
                    let bb = e[i];
                    r = p + bb;
                    if i != m - 1 { e[i + 1] = s * r; }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha = d[i];
                    gamma = c * (alpha - sigma) - s * oldgam;
                    d[i + 1] = oldgam + (alpha - gamma);
                    if c != 0.0 { p = (gamma * gamma) / c; } else { p = oldc * bb; }
                }
                e[l] = s * p;
                d[l] = sigma + gamma;
            }
        } else {
            // QR iteration: look for small superdiagonal element
            loop {
                // 100
                m = l;
                while m >= lend + 1 {
                    if e[m - 1].abs() <= eps2 * (d[m] * d[m - 1]).abs() { break; }
                    m -= 1;
                }
                // 120
                if m > lend { e[m - 1] = 0.0; }
                let mut p = d[l];
                if m == l {
                    // 140: eigenvalue found
                    d[l] = p;
                    l -= 1;
                    if l >= lend { continue; }
                    break;
                }
                // if remaining matrix is 2 by 2, use dlae2 to compute its eigenvalues
                if m == l - 1 {
                    let rte = e[l - 1].sqrt();
                    let (rt1, rt2) = dlae2(d[l], rte, d[l - 1]);
                    d[l] = rt1;
                    d[l - 1] = rt2;
                    e[l - 1] = 0.0;
                    l -= 2;
                    if l >= lend { continue; }
                    break;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                // form shift
                let rte = e[l - 1].sqrt();
                let mut sigma = (d[l - 1] - p) / (2.0 * rte);
                let mut r = dlapy2(sigma, 1.0);
                sigma = p - (rte / (sigma + r.abs().copysign(sigma)));
                let mut c = 1.0;
                let mut s = 0.0;
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
                // inner loop
                for i in m..=l - 1 {
                    let bb = e[i];
                    r = p + bb;
                    if i != m { e[i - 1] = s * r; }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha = d[i + 1];
                    gamma = c * (alpha - sigma) - s * oldgam;
                    d[i] = oldgam + (alpha - gamma);
                    if c != 0.0 { p = (gamma * gamma) / c; } else { p = oldc * bb; }
                }
                e[l - 1] = s * p;
                d[l] = sigma + gamma;
            }
        }
        // 150: undo scaling if necessary
        if iscale == 1 { dlascl_g(ssfmax, anorm, lendsv - lsv + 1, d.m(lsv)); }
        if iscale == 2 { dlascl_g(ssfmin, anorm, lendsv - lsv + 1, d.m(lsv)); }
        // check for no convergence to an eigenvalue after a total of n*maxit iterations
        if jtot < nmaxit { continue; }
        let mut info = 0;
        for i in 1..=n - 1 {
            if e[i] != 0.0 { info += 1; }
        }
        return info;
    }
}
