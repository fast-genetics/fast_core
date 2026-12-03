// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.11.0's LU factorization and solve, line for line: DLASWP (INCX = 1), DGETRF2
//! (recursive), DGETRF (blocked with ILAENV's block size 64), DGETRS ('N'), DGESV.
use super::blas::*;
use super::f::{dlamch, A, I, ONE, ZERO};

const NB_GETRF: isize = 64;

/// DLASWP with INCX = 1: the row interchanges ipiv(k1..k2) applied to n columns of A.
pub fn dlaswp(n: isize, a: A, lda: isize, k1: isize, k2: isize, ipiv: I) {
    for i in k1..=k2 {
        let ip = ipiv.g(i);
        if ip != i {
            for k in 1..=n {
                let t = a.g2(i, k, lda);
                a.s2(i, k, lda, a.g2(ip, k, lda));
                a.s2(ip, k, lda, t);
            }
        }
    }
}

/// DGETRF2: recursive LU factorization with partial pivoting. Returns INFO.
pub fn dgetrf2(m: isize, n: isize, a: A, lda: isize, ipiv: I) -> isize {
    let mut info = 0;
    if m == 0 || n == 0 { return 0; }
    if m == 1 {
        ipiv.s(1, 1);
        if a.g(1) == ZERO { info = 1; }
    } else if n == 1 {
        let sfmin = dlamch(b'S');
        let i = idamax(m, a, 1);
        ipiv.s(1, i);
        if a.g(i) != ZERO {
            if i != 1 { let t = a.g(1); a.s(1, a.g(i)); a.s(i, t); }
            if a.g(1).abs() >= sfmin {
                dscal(m - 1, ONE / a.g(1), a.at(2), 1);
            } else {
                for i in 1..m { a.s(1 + i, a.g(1 + i) / a.g(1)); }
            }
        } else {
            info = 1;
        }
    } else {
        let n1 = m.min(n) / 2;
        let n2 = n - n1;
        let iinfo = dgetrf2(m, n1, a, lda, ipiv);
        if info == 0 && iinfo > 0 { info = iinfo; }
        dlaswp(n2, a.at2(1, n1 + 1, lda), lda, 1, n1, ipiv);
        dtrsm(b'L', b'L', b'N', b'U', n1, n2, ONE, a, lda, a.at2(1, n1 + 1, lda), lda);
        dgemm(b'N', b'N', m - n1, n2, n1, -ONE, a.at2(n1 + 1, 1, lda), lda, a.at2(1, n1 + 1, lda), lda, ONE, a.at2(n1 + 1, n1 + 1, lda), lda);
        let iinfo = dgetrf2(m - n1, n2, a.at2(n1 + 1, n1 + 1, lda), lda, ipiv.at(n1 + 1));
        if info == 0 && iinfo > 0 { info = iinfo + n1; }
        for i in n1 + 1..=m.min(n) { ipiv.s(i, ipiv.g(i) + n1); }
        dlaswp(n1, a, lda, n1 + 1, m.min(n), ipiv);
    }
    info
}

/// DGETRF: LU factorization, blocked when min(m, n) > 64. Returns INFO.
pub fn dgetrf(m: isize, n: isize, a: A, lda: isize, ipiv: I) -> isize {
    if m == 0 || n == 0 { return 0; }
    let nb = NB_GETRF;
    let mn = m.min(n);
    if nb <= 1 || nb >= mn { return dgetrf2(m, n, a, lda, ipiv); }
    let mut info = 0;
    let mut j = 1;
    while j <= mn {
        let jb = (mn - j + 1).min(nb);
        let iinfo = dgetrf2(m - j + 1, jb, a.at2(j, j, lda), lda, ipiv.at(j));
        if info == 0 && iinfo > 0 { info = iinfo + j - 1; }
        for i in j..=m.min(j + jb - 1) { ipiv.s(i, j - 1 + ipiv.g(i)); }
        dlaswp(j - 1, a, lda, j, j + jb - 1, ipiv);
        if j + jb <= n {
            dlaswp(n - j - jb + 1, a.at2(1, j + jb, lda), lda, j, j + jb - 1, ipiv);
            dtrsm(b'L', b'L', b'N', b'U', jb, n - j - jb + 1, ONE, a.at2(j, j, lda), lda, a.at2(j, j + jb, lda), lda);
            if j + jb <= m {
                dgemm(b'N', b'N', m - j - jb + 1, n - j - jb + 1, jb, -ONE, a.at2(j + jb, j, lda), lda, a.at2(j, j + jb, lda), lda, ONE, a.at2(j + jb, j + jb, lda), lda);
            }
        }
        j += nb;
    }
    info
}

/// DGETRS('N'): solves A X = B with the factors of DGETRF.
pub fn dgetrs(n: isize, nrhs: isize, a: A, lda: isize, ipiv: I, b: A, ldb: isize) {
    if n == 0 || nrhs == 0 { return; }
    dlaswp(nrhs, b, ldb, 1, n, ipiv);
    dtrsm(b'L', b'L', b'N', b'U', n, nrhs, ONE, a, lda, b, ldb);
    dtrsm(b'L', b'U', b'N', b'N', n, nrhs, ONE, a, lda, b, ldb);
}

/// DGESV: A is overwritten by its factors and B by the solution, unless a pivot is exactly
/// zero (INFO > 0), when B is left as it was. Returns INFO.
pub fn dgesv(n: isize, nrhs: isize, a: A, lda: isize, ipiv: I, b: A, ldb: isize) -> isize {
    let info = dgetrf(n, n, a, lda, ipiv);
    if info == 0 { dgetrs(n, nrhs, a, lda, ipiv, b, ldb); }
    info
}
