// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.11.0's DGELSD (m >= n) and DLALSD, line for line, with the workspace length that
//! numpy passes (DGELSD's own answer to the query LWORK = -1, which decides the block sizes of
//! DORMQR and DORMLQ).
use super::auxil::*;
use super::blas::*;
use super::dc::{dlalsa, dlasda};
use super::f::{dlamch, sign, A, I, ONE, ZERO};
use super::qr::*;
use super::svd::dlasdq;
use fast_libm::Glibc;

/// ILAENV(9, ...): the size of the smallest subproblem of divide and conquer.
pub const SMLSIZ: isize = 25;

/// NLVL as DGELSD computes it for the workspace (never negative).
fn nlvl_of(minmn: isize) -> isize {
    let v = (((minmn as f64) / ((SMLSIZ + 1) as f64)).glibc_ln() / 2.0f64.glibc_ln()) as isize + 1;
    v.max(0)
}

/// ILAENV(6, 'DGELSD', ...): INT(REAL(MIN(M, N)) * 1.6E0), in single precision.
pub fn mnthr(m: isize, n: isize) -> isize { ((m.min(n) as f32) * 1.6f32) as isize }

/// DGELSD's answer to the workspace query (WORK(1), IWORK(1)) for m >= n.
pub fn dgelsd_query(m: isize, n: isize, nrhs: isize) -> (isize, isize) {
    assert!(m >= n);
    let minmn = m.min(n).max(1);
    let nlvl = nlvl_of(minmn);
    let liwork = 3 * minmn * nlvl + 11 * minmn;
    let nb = 32; // ILAENV(1, ...) of DGEQRF, DORMQR, DGEBRD, DORMBR
    let mut maxwrk = 0isize;
    let mut mm = m;
    if m >= mnthr(m, n) {
        mm = n;
        maxwrk = maxwrk.max(n + n * nb);
        maxwrk = maxwrk.max(n + nrhs * nb);
    }
    maxwrk = maxwrk.max(3 * n + (mm + n) * nb);
    maxwrk = maxwrk.max(3 * n + nrhs * nb);
    maxwrk = maxwrk.max(3 * n + (n - 1) * nb);
    let wlalsd = 9 * n + 2 * n * SMLSIZ + 8 * n * nlvl + n * nrhs + (SMLSIZ + 1) * (SMLSIZ + 1);
    maxwrk = maxwrk.max(3 * n + wlalsd);
    let minwrk = (3 * n + mm).max(3 * n + nrhs).max(3 * n + wlalsd);
    let _ = minwrk.min(maxwrk);
    (maxwrk, liwork)
}

/// DGELSD for m >= n: the minimum-norm least-squares solution through the SVD by divide and
/// conquer. A (m x n) is destroyed; B (ldb x nrhs) holds the solution in its first n rows.
/// Returns (INFO, RANK).
pub fn dgelsd(m: isize, n: isize, nrhs: isize, a: A, lda: isize, b: A, ldb: isize, s: A, rcond: f64, work: A, lwork: isize, iwork: I) -> (isize, isize) {
    assert!(m >= n);
    let minmn = m.min(n).max(1);
    let mnthr = mnthr(m, n);
    if m == 0 || n == 0 { return (0, 0); }
    let eps = dlamch(b'P');
    let sfmin = dlamch(b'S');
    let smlnum = sfmin / eps;
    let bignum = ONE / smlnum;
    let anrm = dlange_m(m, n, a, lda);
    let mut iascl = 0;
    if anrm > ZERO && anrm < smlnum {
        dlascl(b'G', 0, 0, anrm, smlnum, m, n, a, lda);
        iascl = 1;
    } else if anrm > bignum {
        dlascl(b'G', 0, 0, anrm, bignum, m, n, a, lda);
        iascl = 2;
    } else if anrm == ZERO {
        dlaset(b'F', m.max(n), nrhs, ZERO, ZERO, b, ldb);
        dlaset(b'F', minmn, 1, ZERO, ZERO, s, 1);
        return (0, 0);
    }
    let bnrm = dlange_m(m, nrhs, b, ldb);
    let mut ibscl = 0;
    if bnrm > ZERO && bnrm < smlnum {
        dlascl(b'G', 0, 0, bnrm, smlnum, m, nrhs, b, ldb);
        ibscl = 1;
    } else if bnrm > bignum {
        dlascl(b'G', 0, 0, bnrm, bignum, m, nrhs, b, ldb);
        ibscl = 2;
    }
    let mut mm = m;
    if m >= mnthr {
        mm = n;
        let itau = 1;
        let nwork = itau + n;
        dgeqrf(m, n, a, lda, work.at(itau), work.at(nwork), lwork - nwork + 1);
        dormqr(b'L', b'T', m, nrhs, n, a, lda, work.at(itau), b, ldb, work.at(nwork), lwork - nwork + 1);
        if n > 1 { dlaset(b'L', n - 1, n - 1, ZERO, ZERO, a.at2(2, 1, lda), lda); }
    }
    let ie = 1;
    let itauq = ie + n;
    let itaup = itauq + n;
    let nwork = itaup + n;
    dgebrd(mm, n, a, lda, s, work.at(ie), work.at(itauq), work.at(itaup), work.at(nwork), lwork - nwork + 1);
    dormbr(b'Q', b'L', b'T', mm, nrhs, n, a, lda, work.at(itauq), b, ldb, work.at(nwork), lwork - nwork + 1);
    let (info, rank) = dlalsd(b'U', SMLSIZ, n, nrhs, s, work.at(ie), b, ldb, rcond, work.at(nwork), iwork);
    if info != 0 { return (info, rank); }
    dormbr(b'P', b'L', b'N', n, nrhs, n, a, lda, work.at(itaup), b, ldb, work.at(nwork), lwork - nwork + 1);
    if iascl == 1 {
        dlascl(b'G', 0, 0, anrm, smlnum, n, nrhs, b, ldb);
        dlascl(b'G', 0, 0, smlnum, anrm, minmn, 1, s, minmn);
    } else if iascl == 2 {
        dlascl(b'G', 0, 0, anrm, bignum, n, nrhs, b, ldb);
        dlascl(b'G', 0, 0, bignum, anrm, minmn, 1, s, minmn);
    }
    if ibscl == 1 {
        dlascl(b'G', 0, 0, smlnum, bnrm, n, nrhs, b, ldb);
    } else if ibscl == 2 {
        dlascl(b'G', 0, 0, bignum, bnrm, n, nrhs, b, ldb);
    }
    (0, rank)
}

/// DLALSD: the least-squares solution with the bidiagonal matrix (d, e), by DLASDQ for
/// n <= SMLSIZ and by divide and conquer (DLASDA, DLALSA) above. Returns (INFO, RANK).
pub fn dlalsd(uplo: u8, smlsiz: isize, n: isize, nrhs: isize, d: A, e: A, b: A, ldb: isize, rcond: f64, work: A, iwork: I) -> (isize, isize) {
    let eps = dlamch(b'E');
    let rcnd = if rcond <= ZERO || rcond >= ONE { eps } else { rcond };
    let mut rank = 0;
    if n == 0 { return (0, 0); }
    if n == 1 {
        if d.g(1) == ZERO {
            dlaset(b'A', 1, nrhs, ZERO, ZERO, b, ldb);
        } else {
            rank = 1;
            dlascl(b'G', 0, 0, d.g(1), ONE, 1, nrhs, b, ldb);
            d.s(1, d.g(1).abs());
        }
        return (0, rank);
    }
    if uplo == b'L' {
        for i in 1..n {
            let (cs, sn, r) = dlartg(d.g(i), e.g(i));
            d.s(i, r);
            e.s(i, sn * d.g(i + 1));
            d.s(i + 1, cs * d.g(i + 1));
            if nrhs == 1 {
                drot(1, b.at2(i, 1, ldb), 1, b.at2(i + 1, 1, ldb), 1, cs, sn);
            } else {
                work.s(i * 2 - 1, cs);
                work.s(i * 2, sn);
            }
        }
        if nrhs > 1 {
            for i in 1..=nrhs { for j in 1..n {
                let cs = work.g(j * 2 - 1);
                let sn = work.g(j * 2);
                drot(1, b.at2(j, i, ldb), 1, b.at2(j + 1, i, ldb), 1, cs, sn);
            } }
        }
    }
    let nm1 = n - 1;
    let orgnrm = dlanst_m(n, d, e);
    if orgnrm == ZERO {
        dlaset(b'A', n, nrhs, ZERO, ZERO, b, ldb);
        return (0, 0);
    }
    dlascl(b'G', 0, 0, orgnrm, ONE, n, 1, d, n);
    dlascl(b'G', 0, 0, orgnrm, ONE, nm1, 1, e, nm1);
    if n <= smlsiz {
        let nwork = 1 + n * n;
        dlaset(b'A', n, n, ZERO, ONE, work, n);
        let info = dlasdq(b'U', 0, n, n, 0, nrhs, d, e, work, n, work, n, b, ldb, work.at(nwork));
        if info != 0 { return (info, rank); }
        let tol = rcnd * d.g(idamax(n, d, 1)).abs();
        for i in 1..=n {
            if d.g(i) <= tol {
                dlaset(b'A', 1, nrhs, ZERO, ZERO, b.at2(i, 1, ldb), ldb);
            } else {
                dlascl(b'G', 0, 0, d.g(i), ONE, 1, nrhs, b.at2(i, 1, ldb), ldb);
                rank += 1;
            }
        }
        dgemm(b'T', b'N', n, nrhs, n, ONE, work, n, b, ldb, ZERO, work.at(nwork), n);
        dlacpy(b'A', n, nrhs, work.at(nwork), n, b, ldb);
        dlascl(b'G', 0, 0, ONE, orgnrm, n, 1, d, n);
        dlasrt(b'D', n, d);
        dlascl(b'G', 0, 0, orgnrm, ONE, n, nrhs, b, ldb);
        return (0, rank);
    }
    let nlvl = (((n as f64) / ((smlsiz + 1) as f64)).glibc_ln() / 2.0f64.glibc_ln()) as isize + 1;
    let smlszp = smlsiz + 1;
    let u = 1;
    let vt = 1 + smlsiz * n;
    let difl = vt + smlszp * n;
    let difr = difl + nlvl * n;
    let z = difr + nlvl * n * 2;
    let c = z + nlvl * n;
    let s = c + n;
    let poles = s + n;
    let givnum = poles + 2 * nlvl * n;
    let bx = givnum + 2 * nlvl * n;
    let nwork = bx + n * nrhs;
    let sizei = 1 + n;
    let k = sizei + n;
    let givptr = k + n;
    let perm = givptr + n;
    let givcol = perm + nlvl * n;
    let iwk = givcol + nlvl * n * 2;
    let mut st = 1;
    let sqre = 0;
    let icmpq1 = 1;
    let mut icmpq2 = 0;
    let mut nsub = 0;
    for i in 1..=n {
        if d.g(i).abs() < eps { d.s(i, sign(eps, d.g(i))); }
    }
    for i in 1..=nm1 {
        if e.g(i).abs() < eps || i == nm1 {
            nsub += 1;
            iwork.s(nsub, st);
            let nsize;
            if i < nm1 {
                nsize = i - st + 1;
                iwork.s(sizei + nsub - 1, nsize);
            } else if e.g(i).abs() >= eps {
                nsize = n - st + 1;
                iwork.s(sizei + nsub - 1, nsize);
            } else {
                nsize = i - st + 1;
                iwork.s(sizei + nsub - 1, nsize);
                nsub += 1;
                iwork.s(nsub, n);
                iwork.s(sizei + nsub - 1, 1);
                dcopy(nrhs, b.at2(n, 1, ldb), ldb, work.at(bx + nm1), n);
            }
            let st1 = st - 1;
            if nsize == 1 {
                dcopy(nrhs, b.at2(st, 1, ldb), ldb, work.at(bx + st1), n);
            } else if nsize <= smlsiz {
                dlaset(b'A', nsize, nsize, ZERO, ONE, work.at(vt + st1), n);
                let info = dlasdq(b'U', 0, nsize, nsize, 0, nrhs, d.at(st), e.at(st), work.at(vt + st1), n, work.at(nwork), n, b.at2(st, 1, ldb), ldb, work.at(nwork));
                if info != 0 { return (info, rank); }
                dlacpy(b'A', nsize, nrhs, b.at2(st, 1, ldb), ldb, work.at(bx + st1), n);
            } else {
                let info = dlasda(icmpq1, smlsiz, nsize, sqre, d.at(st), e.at(st), work.at(u + st1), n, work.at(vt + st1), iwork.at(k + st1), work.at(difl + st1), work.at(difr + st1), work.at(z + st1), work.at(poles + st1), iwork.at(givptr + st1), iwork.at(givcol + st1), n, iwork.at(perm + st1), work.at(givnum + st1), work.at(c + st1), work.at(s + st1), work.at(nwork), iwork.at(iwk));
                if info != 0 { return (info, rank); }
                let bxst = bx + st1;
                let info = dlalsa(icmpq2, smlsiz, nsize, nrhs, b.at2(st, 1, ldb), ldb, work.at(bxst), n, work.at(u + st1), n, work.at(vt + st1), iwork.at(k + st1), work.at(difl + st1), work.at(difr + st1), work.at(z + st1), work.at(poles + st1), iwork.at(givptr + st1), iwork.at(givcol + st1), n, iwork.at(perm + st1), work.at(givnum + st1), work.at(c + st1), work.at(s + st1), work.at(nwork), iwork.at(iwk));
                if info != 0 { return (info, rank); }
            }
            st = i + 1;
        }
    }
    let tol = rcnd * d.g(idamax(n, d, 1)).abs();
    for i in 1..=n {
        if d.g(i).abs() <= tol {
            dlaset(b'A', 1, nrhs, ZERO, ZERO, work.at(bx + i - 1), n);
        } else {
            rank += 1;
            dlascl(b'G', 0, 0, d.g(i), ONE, 1, nrhs, work.at(bx + i - 1), n);
        }
        d.s(i, d.g(i).abs());
    }
    icmpq2 = 1;
    for i in 1..=nsub {
        let st = iwork.g(i);
        let st1 = st - 1;
        let nsize = iwork.g(sizei + i - 1);
        let bxst = bx + st1;
        if nsize == 1 {
            dcopy(nrhs, work.at(bxst), n, b.at2(st, 1, ldb), ldb);
        } else if nsize <= smlsiz {
            dgemm(b'T', b'N', nsize, nrhs, nsize, ONE, work.at(vt + st1), n, work.at(bxst), n, ZERO, b.at2(st, 1, ldb), ldb);
        } else {
            let info = dlalsa(icmpq2, smlsiz, nsize, nrhs, work.at(bxst), n, b.at2(st, 1, ldb), ldb, work.at(u + st1), n, work.at(vt + st1), iwork.at(k + st1), work.at(difl + st1), work.at(difr + st1), work.at(z + st1), work.at(poles + st1), iwork.at(givptr + st1), iwork.at(givcol + st1), n, iwork.at(perm + st1), work.at(givnum + st1), work.at(c + st1), work.at(s + st1), work.at(nwork), iwork.at(iwk));
            if info != 0 { return (info, rank); }
        }
    }
    dlascl(b'G', 0, 0, ONE, orgnrm, n, 1, d, n);
    dlasrt(b'D', n, d);
    dlascl(b'G', 0, 0, orgnrm, ONE, n, nrhs, b, ldb);
    (0, rank)
}
