// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.11.0's QR factorization, bidiagonal reduction and the multiplication by their
//! orthogonal matrices, line for line: DGEQR2, DGEQRF, DORM2R, DORMQR, DORML2, DORMLQ, DORMBR,
//! DGEBD2, DLABRD, DGEBRD. The block sizes are those ILAENV of the reference build returns (32
//! for all of these, crossover 128, minimum block 2); the workspace length decides the block
//! size where the original lets it, so the callers pass the length numpy passes.
use super::auxil::*;
use super::blas::*;
use super::f::{A, ONE, ZERO};

const NB_QRF: isize = 32; // ILAENV(1, 'DGEQRF' / 'DGELQF' / 'DGEBRD' / 'DORMQR' / 'DORMLQ')
const NX_QRF: isize = 128; // ILAENV(3, 'DGEQRF' / 'DGEBRD')
const NBMIN: isize = 2; // ILAENV(2, ...)

/// DGEQR2: unblocked QR factorization.
pub fn dgeqr2(m: isize, n: isize, a: A, lda: isize, tau: A, work: A) {
    let k = m.min(n);
    for i in 1..=k {
        let t = dlarfg(m - i + 1, a.at2(i, i, lda), a.at2((i + 1).min(m), i, lda), 1);
        tau.s(i, t);
        if i < n {
            let aii = a.g2(i, i, lda);
            a.s2(i, i, lda, ONE);
            dlarf(b'L', m - i + 1, n - i, a.at2(i, i, lda), 1, tau.g(i), a.at2(i, i + 1, lda), lda, work);
            a.s2(i, i, lda, aii);
        }
    }
}

/// The optimal workspace DGEQRF reports for LWORK = -1.
pub fn dgeqrf_query(m: isize, n: isize) -> isize { if m.min(n) == 0 { 1 } else { n * NB_QRF } }

/// DGEQRF: blocked QR factorization (blocked when min(m, n) > 128).
pub fn dgeqrf(m: isize, n: isize, a: A, lda: isize, tau: A, work: A, lwork: isize) {
    let k = m.min(n);
    if k == 0 { return; }
    let mut nb = NB_QRF;
    let mut nbmin = 2;
    let mut nx = 0;
    let mut ldwork = n;
    if nb > 1 && nb < k {
        nx = NX_QRF.max(0);
        if nx < k {
            ldwork = n;
            let iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = NBMIN.max(2);
            }
        }
    }
    let mut i = 1;
    if nb >= nbmin && nb < k && nx < k {
        while i <= k - nx {
            let ib = (k - i + 1).min(nb);
            dgeqr2(m - i + 1, ib, a.at2(i, i, lda), lda, tau.at(i), work);
            if i + ib <= n {
                dlarft(b'F', b'C', m - i + 1, ib, a.at2(i, i, lda), lda, tau.at(i), work, ldwork);
                dlarfb(b'L', b'T', b'F', b'C', m - i + 1, n - i - ib + 1, ib, a.at2(i, i, lda), lda, work, ldwork, a.at2(i, i + ib, lda), lda, work.at(ib + 1), ldwork);
            }
            i += nb;
        }
    }
    if i <= k { dgeqr2(m - i + 1, n - i + 1, a.at2(i, i, lda), lda, tau.at(i), work); }
}

/// DORM2R: C := Q C, Q' C, C Q or C Q' with Q from DGEQRF, one reflector at a time.
pub fn dorm2r(side: u8, trans: u8, m: isize, n: isize, k: isize, a: A, lda: isize, tau: A, c: A, ldc: isize, work: A) {
    let left = side == b'L';
    let notran = trans == b'N';
    if m == 0 || n == 0 || k == 0 { return; }
    let order: Vec<isize> = if (left && !notran) || (!left && notran) { (1..=k).collect() } else { (1..=k).rev().collect() };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
    for i in order {
        if left { mi = m - i + 1; ic = i; } else { ni = n - i + 1; jc = i; }
        let aii = a.g2(i, i, lda);
        a.s2(i, i, lda, ONE);
        dlarf(side, mi, ni, a.at2(i, i, lda), 1, tau.g(i), c.at2(ic, jc, ldc), ldc, work);
        a.s2(i, i, lda, aii);
    }
}

const NBMAX: isize = 64;
const LDT: isize = NBMAX + 1;
const TSIZE: isize = LDT * NBMAX;

/// The optimal workspace DORMQR (and DORMLQ) reports for LWORK = -1.
pub fn dormqr_query(side: u8, m: isize, n: isize) -> isize {
    let nw = if side == b'L' { n.max(1) } else { m.max(1) };
    nw * NBMAX.min(NB_QRF) + TSIZE
}

fn dorm_blocks(left: bool, forward: bool, m: isize, n: isize, k: isize, lwork: isize) -> (isize, isize, isize, isize, Vec<isize>) {
    let nw = if left { n.max(1) } else { m.max(1) };
    let mut nb = NBMAX.min(NB_QRF);
    let lwkopt = nw * nb + TSIZE;
    let mut nbmin = 2;
    let ldwork = nw;
    if nb > 1 && nb < k && lwork < lwkopt {
        nb = (lwork - TSIZE) / ldwork;
        nbmin = NBMIN.max(2);
    }
    let order: Vec<isize> = if nb < nbmin || nb >= k { vec![] } else if forward {
        (1..=k).step_by(nb as usize).collect()
    } else {
        let i1 = ((k - 1) / nb) * nb + 1;
        let mut v = vec![]; let mut i = i1; while i >= 1 { v.push(i); i -= nb; } v
    };
    (nw, nb, nbmin, ldwork, order)
}

/// DORMQR: C := Q C, Q' C, C Q or C Q' with Q from DGEQRF (blocked when k > the block size
/// that the workspace allows).
pub fn dormqr(side: u8, trans: u8, m: isize, n: isize, k: isize, a: A, lda: isize, tau: A, c: A, ldc: isize, work: A, lwork: isize) {
    let left = side == b'L';
    let notran = trans == b'N';
    let nq = if left { m } else { n };
    if m == 0 || n == 0 || k == 0 { return; }
    let (nw, nb, nbmin, ldwork, order) = dorm_blocks(left, (left && !notran) || (!left && notran), m, n, k, lwork);
    if nb < nbmin || nb >= k {
        dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work);
    } else {
        let iwt = 1 + nw * nb;
        let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
        for i in order {
            let ib = nb.min(k - i + 1);
            dlarft(b'F', b'C', nq - i + 1, ib, a.at2(i, i, lda), lda, tau.at(i), work.at(iwt), LDT);
            if left { mi = m - i + 1; ic = i; } else { ni = n - i + 1; jc = i; }
            dlarfb(side, trans, b'F', b'C', mi, ni, ib, a.at2(i, i, lda), lda, work.at(iwt), LDT, c.at2(ic, jc, ldc), ldc, work, ldwork);
        }
    }
}

/// DORML2: C := Q C, Q' C, C Q or C Q' with Q from DGELQF (reflectors stored by rows).
pub fn dorml2(side: u8, trans: u8, m: isize, n: isize, k: isize, a: A, lda: isize, tau: A, c: A, ldc: isize, work: A) {
    let left = side == b'L';
    let notran = trans == b'N';
    if m == 0 || n == 0 || k == 0 { return; }
    let order: Vec<isize> = if (left && notran) || (!left && !notran) { (1..=k).collect() } else { (1..=k).rev().collect() };
    let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
    for i in order {
        if left { mi = m - i + 1; ic = i; } else { ni = n - i + 1; jc = i; }
        let aii = a.g2(i, i, lda);
        a.s2(i, i, lda, ONE);
        dlarf(side, mi, ni, a.at2(i, i, lda), lda, tau.g(i), c.at2(ic, jc, ldc), ldc, work);
        a.s2(i, i, lda, aii);
    }
}

/// DORMLQ: as DORMQR for the reflectors of DGELQF (or the P of DGEBRD).
pub fn dormlq(side: u8, trans: u8, m: isize, n: isize, k: isize, a: A, lda: isize, tau: A, c: A, ldc: isize, work: A, lwork: isize) {
    let left = side == b'L';
    let notran = trans == b'N';
    let nq = if left { m } else { n };
    if m == 0 || n == 0 || k == 0 { return; }
    let (nw, nb, nbmin, ldwork, order) = dorm_blocks(left, (left && notran) || (!left && !notran), m, n, k, lwork);
    if nb < nbmin || nb >= k {
        dorml2(side, trans, m, n, k, a, lda, tau, c, ldc, work);
    } else {
        let iwt = 1 + nw * nb;
        let transt = if notran { b'T' } else { b'N' };
        let (mut mi, mut ni, mut ic, mut jc) = (m, n, 1, 1);
        for i in order {
            let ib = nb.min(k - i + 1);
            dlarft(b'F', b'R', nq - i + 1, ib, a.at2(i, i, lda), lda, tau.at(i), work.at(iwt), LDT);
            if left { mi = m - i + 1; ic = i; } else { ni = n - i + 1; jc = i; }
            dlarfb(side, transt, b'F', b'R', mi, ni, ib, a.at2(i, i, lda), lda, work.at(iwt), LDT, c.at2(ic, jc, ldc), ldc, work, ldwork);
        }
    }
}

/// DORMBR: multiplication by the Q ('Q') or the P ('P') of DGEBRD.
pub fn dormbr(vect: u8, side: u8, trans: u8, m: isize, n: isize, k: isize, a: A, lda: isize, tau: A, c: A, ldc: isize, work: A, lwork: isize) {
    let applyq = vect == b'Q';
    let left = side == b'L';
    let notran = trans == b'N';
    let nq = if left { m } else { n };
    if m == 0 || n == 0 { return; }
    let (mi, ni, i1, i2) = if left { (m - 1, n, 2, 1) } else { (m, n - 1, 1, 2) };
    if applyq {
        if nq >= k {
            dormqr(side, trans, m, n, k, a, lda, tau, c, ldc, work, lwork);
        } else if nq > 1 {
            dormqr(side, trans, mi, ni, nq - 1, a.at2(2, 1, lda), lda, tau, c.at2(i1, i2, ldc), ldc, work, lwork);
        }
    } else {
        let transt = if notran { b'T' } else { b'N' };
        if nq > k {
            dormlq(side, transt, m, n, k, a, lda, tau, c, ldc, work, lwork);
        } else if nq > 1 {
            dormlq(side, transt, mi, ni, nq - 1, a.at2(1, 2, lda), lda, tau, c.at2(i1, i2, ldc), ldc, work, lwork);
        }
    }
}

/// DGEBD2: unblocked reduction to bidiagonal form (upper when m >= n).
pub fn dgebd2(m: isize, n: isize, a: A, lda: isize, d: A, e: A, tauq: A, taup: A, work: A) {
    if m >= n {
        for i in 1..=n {
            tauq.s(i, dlarfg(m - i + 1, a.at2(i, i, lda), a.at2((i + 1).min(m), i, lda), 1));
            d.s(i, a.g2(i, i, lda));
            a.s2(i, i, lda, ONE);
            if i < n { dlarf(b'L', m - i + 1, n - i, a.at2(i, i, lda), 1, tauq.g(i), a.at2(i, i + 1, lda), lda, work); }
            a.s2(i, i, lda, d.g(i));
            if i < n {
                taup.s(i, dlarfg(n - i, a.at2(i, i + 1, lda), a.at2(i, (i + 2).min(n), lda), lda));
                e.s(i, a.g2(i, i + 1, lda));
                a.s2(i, i + 1, lda, ONE);
                dlarf(b'R', m - i, n - i, a.at2(i, i + 1, lda), lda, taup.g(i), a.at2(i + 1, i + 1, lda), lda, work);
                a.s2(i, i + 1, lda, e.g(i));
            } else {
                taup.s(i, ZERO);
            }
        }
    } else {
        for i in 1..=m {
            taup.s(i, dlarfg(n - i + 1, a.at2(i, i, lda), a.at2(i, (i + 1).min(n), lda), lda));
            d.s(i, a.g2(i, i, lda));
            a.s2(i, i, lda, ONE);
            if i < m { dlarf(b'R', m - i, n - i + 1, a.at2(i, i, lda), lda, taup.g(i), a.at2(i + 1, i, lda), lda, work); }
            a.s2(i, i, lda, d.g(i));
            if i < m {
                tauq.s(i, dlarfg(m - i, a.at2(i + 1, i, lda), a.at2((i + 2).min(m), i, lda), 1));
                e.s(i, a.g2(i + 1, i, lda));
                a.s2(i + 1, i, lda, ONE);
                dlarf(b'L', m - i, n - i, a.at2(i + 1, i, lda), 1, tauq.g(i), a.at2(i + 1, i + 1, lda), lda, work);
                a.s2(i + 1, i, lda, e.g(i));
            } else {
                tauq.s(i, ZERO);
            }
        }
    }
}

/// DLABRD: reduces the first nb rows and columns and returns X and Y for the update of the
/// rest (the blocked DGEBRD).
pub fn dlabrd(m: isize, n: isize, nb: isize, a: A, lda: isize, d: A, e: A, tauq: A, taup: A, x: A, ldx: isize, y: A, ldy: isize) {
    if m <= 0 || n <= 0 { return; }
    let at = |i, j| a.at2(i, j, lda);
    let xt = |i, j| x.at2(i, j, ldx);
    let yt = |i, j| y.at2(i, j, ldy);
    if m >= n {
        for i in 1..=nb {
            dgemv(b'N', m - i + 1, i - 1, -ONE, at(i, 1), lda, yt(i, 1), ldy, ONE, at(i, i), 1);
            dgemv(b'N', m - i + 1, i - 1, -ONE, xt(i, 1), ldx, at(1, i), 1, ONE, at(i, i), 1);
            tauq.s(i, dlarfg(m - i + 1, at(i, i), at((i + 1).min(m), i), 1));
            d.s(i, a.g2(i, i, lda));
            if i < n {
                a.s2(i, i, lda, ONE);
                dgemv(b'T', m - i + 1, n - i, ONE, at(i, i + 1), lda, at(i, i), 1, ZERO, yt(i + 1, i), 1);
                dgemv(b'T', m - i + 1, i - 1, ONE, at(i, 1), lda, at(i, i), 1, ZERO, yt(1, i), 1);
                dgemv(b'N', n - i, i - 1, -ONE, yt(i + 1, 1), ldy, yt(1, i), 1, ONE, yt(i + 1, i), 1);
                dgemv(b'T', m - i + 1, i - 1, ONE, xt(i, 1), ldx, at(i, i), 1, ZERO, yt(1, i), 1);
                dgemv(b'T', i - 1, n - i, -ONE, at(1, i + 1), lda, yt(1, i), 1, ONE, yt(i + 1, i), 1);
                dscal(n - i, tauq.g(i), yt(i + 1, i), 1);
                dgemv(b'N', n - i, i, -ONE, yt(i + 1, 1), ldy, at(i, 1), lda, ONE, at(i, i + 1), lda);
                dgemv(b'T', i - 1, n - i, -ONE, at(1, i + 1), lda, xt(i, 1), ldx, ONE, at(i, i + 1), lda);
                taup.s(i, dlarfg(n - i, at(i, i + 1), at(i, (i + 2).min(n)), lda));
                e.s(i, a.g2(i, i + 1, lda));
                a.s2(i, i + 1, lda, ONE);
                dgemv(b'N', m - i, n - i, ONE, at(i + 1, i + 1), lda, at(i, i + 1), lda, ZERO, xt(i + 1, i), 1);
                dgemv(b'T', n - i, i, ONE, yt(i + 1, 1), ldy, at(i, i + 1), lda, ZERO, xt(1, i), 1);
                dgemv(b'N', m - i, i, -ONE, at(i + 1, 1), lda, xt(1, i), 1, ONE, xt(i + 1, i), 1);
                dgemv(b'N', i - 1, n - i, ONE, at(1, i + 1), lda, at(i, i + 1), lda, ZERO, xt(1, i), 1);
                dgemv(b'N', m - i, i - 1, -ONE, xt(i + 1, 1), ldx, xt(1, i), 1, ONE, xt(i + 1, i), 1);
                dscal(m - i, taup.g(i), xt(i + 1, i), 1);
            }
        }
    } else {
        for i in 1..=nb {
            dgemv(b'N', n - i + 1, i - 1, -ONE, yt(i, 1), ldy, at(i, 1), lda, ONE, at(i, i), lda);
            dgemv(b'T', i - 1, n - i + 1, -ONE, at(1, i), lda, xt(i, 1), ldx, ONE, at(i, i), lda);
            taup.s(i, dlarfg(n - i + 1, at(i, i), at(i, (i + 1).min(n)), lda));
            d.s(i, a.g2(i, i, lda));
            if i < m {
                a.s2(i, i, lda, ONE);
                dgemv(b'N', m - i, n - i + 1, ONE, at(i + 1, i), lda, at(i, i), lda, ZERO, xt(i + 1, i), 1);
                dgemv(b'T', n - i + 1, i - 1, ONE, yt(i, 1), ldy, at(i, i), lda, ZERO, xt(1, i), 1);
                dgemv(b'N', m - i, i - 1, -ONE, at(i + 1, 1), lda, xt(1, i), 1, ONE, xt(i + 1, i), 1);
                dgemv(b'N', i - 1, n - i + 1, ONE, at(1, i), lda, at(i, i), lda, ZERO, xt(1, i), 1);
                dgemv(b'N', m - i, i - 1, -ONE, xt(i + 1, 1), ldx, xt(1, i), 1, ONE, xt(i + 1, i), 1);
                dscal(m - i, taup.g(i), xt(i + 1, i), 1);
                dgemv(b'N', m - i, i - 1, -ONE, at(i + 1, 1), lda, yt(i, 1), ldy, ONE, at(i + 1, i), 1);
                dgemv(b'N', m - i, i, -ONE, xt(i + 1, 1), ldx, at(1, i), 1, ONE, at(i + 1, i), 1);
                tauq.s(i, dlarfg(m - i, at(i + 1, i), at((i + 2).min(m), i), 1));
                e.s(i, a.g2(i + 1, i, lda));
                a.s2(i + 1, i, lda, ONE);
                dgemv(b'T', m - i, n - i, ONE, at(i + 1, i + 1), lda, at(i + 1, i), 1, ZERO, yt(i + 1, i), 1);
                dgemv(b'T', m - i, i - 1, ONE, at(i + 1, 1), lda, at(i + 1, i), 1, ZERO, yt(1, i), 1);
                dgemv(b'N', n - i, i - 1, -ONE, yt(i + 1, 1), ldy, yt(1, i), 1, ONE, yt(i + 1, i), 1);
                dgemv(b'T', m - i, i, ONE, xt(i + 1, 1), ldx, at(i + 1, i), 1, ZERO, yt(1, i), 1);
                dgemv(b'T', i, n - i, -ONE, at(1, i + 1), lda, yt(1, i), 1, ONE, yt(i + 1, i), 1);
                dscal(n - i, tauq.g(i), yt(i + 1, i), 1);
            }
        }
    }
}

/// The optimal workspace DGEBRD reports for LWORK = -1.
pub fn dgebrd_query(m: isize, n: isize) -> isize { (m + n) * NB_QRF.max(1) }

/// DGEBRD: blocked reduction to bidiagonal form (blocked when min(m, n) > 128).
pub fn dgebrd(m: isize, n: isize, a: A, lda: isize, d: A, e: A, tauq: A, taup: A, work: A, lwork: isize) {
    let mut nb = NB_QRF.max(1);
    let minmn = m.min(n);
    if minmn == 0 { return; }
    let ldwrkx = m;
    let ldwrky = n;
    let mut nx;
    if nb > 1 && nb < minmn {
        nx = nb.max(NX_QRF);
        if nx < minmn {
            let ws = (m + n) * nb;
            if lwork < ws {
                let nbmin = NBMIN;
                if lwork >= (m + n) * nbmin { nb = lwork / (m + n); } else { nb = 1; nx = minmn; }
            }
        }
    } else {
        nx = minmn;
    }
    let mut i = 1;
    while i <= minmn - nx {
        dlabrd(m - i + 1, n - i + 1, nb, a.at2(i, i, lda), lda, d.at(i), e.at(i), tauq.at(i), taup.at(i), work, ldwrkx, work.at(ldwrkx * nb + 1), ldwrky);
        dgemm(b'N', b'T', m - i - nb + 1, n - i - nb + 1, nb, -ONE, a.at2(i + nb, i, lda), lda, work.at(ldwrkx * nb + nb + 1), ldwrky, ONE, a.at2(i + nb, i + nb, lda), lda);
        dgemm(b'N', b'N', m - i - nb + 1, n - i - nb + 1, nb, -ONE, work.at(nb + 1), ldwrkx, a.at2(i, i + nb, lda), lda, ONE, a.at2(i + nb, i + nb, lda), lda);
        if m >= n {
            for j in i..=i + nb - 1 { a.s2(j, j, lda, d.g(j)); a.s2(j, j + 1, lda, e.g(j)); }
        } else {
            for j in i..=i + nb - 1 { a.s2(j, j, lda, d.g(j)); a.s2(j + 1, j, lda, e.g(j)); }
        }
        i += nb;
    }
    dgebd2(m - i + 1, n - i + 1, a.at2(i, i, lda), lda, d.at(i), e.at(i), tauq.at(i), taup.at(i), work);
}
