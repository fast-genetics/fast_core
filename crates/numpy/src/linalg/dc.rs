// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The divide-and-conquer SVD of a bidiagonal matrix and its use for least squares, as
//! LAPACK 3.11.0 writes them, line for line: DLASDT, DLASDA (ICOMPQ = 1), DLASD6, DLASD7,
//! DLASD8, DLASD4, DLASD5, DLAED6, DLALSA, DLALS0. The singular vectors are kept in the
//! compact form that DLALSD needs.
use super::auxil::*;
use super::blas::*;
use super::f::{dlamch, fmax, fmin, sign, A, I, ONE, TWO, ZERO};
use super::svd::dlasdq;
use fast_libm::Glibc;

const THREE: f64 = 3.0;
const FOUR: f64 = 4.0;
const EIGHT: f64 = 8.0;
const TEN: f64 = 10.0;

/// DLAMC3: a + b (a function in the original, so that the compiler cannot simplify).
#[inline(always)]
fn dlamc3(a: f64, b: f64) -> f64 { a + b }

/// DLASDT: the tree of subproblems. Returns (LVL, ND).
pub fn dlasdt(n: isize, inode: I, ndiml: I, ndimr: I, msub: isize) -> (isize, isize) {
    let maxn = n.max(1);
    let temp = ((maxn as f64) / ((msub + 1) as f64)).glibc_ln() / TWO.glibc_ln();
    let lvl = (temp as isize) + 1;
    let i = n / 2;
    inode.s(1, i + 1);
    ndiml.s(1, i);
    ndimr.s(1, n - i - 1);
    let mut il = 0;
    let mut ir = 1;
    let mut llst = 1;
    for _nlvl in 1..lvl {
        for i in 0..llst {
            il += 2;
            ir += 2;
            let ncrnt = llst + i;
            ndiml.s(il, ndiml.g(ncrnt) / 2);
            ndimr.s(il, ndiml.g(ncrnt) - ndiml.g(il) - 1);
            inode.s(il, inode.g(ncrnt) - ndimr.g(il) - 1);
            ndiml.s(ir, ndimr.g(ncrnt) / 2);
            ndimr.s(ir, ndimr.g(ncrnt) - ndiml.g(ir) - 1);
            inode.s(ir, inode.g(ncrnt) + ndiml.g(ir) + 1);
        }
        llst *= 2;
    }
    (lvl, llst * 2 - 1)
}

/// DLASDA with ICOMPQ = 1: the SVD of an upper bidiagonal matrix in compact form. Returns INFO.
pub fn dlasda(icompq: isize, smlsiz: isize, n: isize, sqre: isize, d: A, e: A, u: A, ldu: isize, vt: A, k: I, difl: A, difr: A, z: A, poles: A, givptr: I, givcol: I, ldgcol: isize, perm: I, givnum: A, c: A, s: A, work: A, iwork: I) -> isize {
    assert_eq!(icompq, 1, "dlasda: only ICOMPQ = 1 is ported");
    let m = n + sqre;
    if n <= smlsiz {
        return dlasdq(b'U', sqre, n, m, n, 0, d, e, vt, ldu, u, ldu, u, ldu, work);
    }
    let inode = 1;
    let ndiml = inode + n;
    let ndimr = ndiml + n;
    let idxq = ndimr + n;
    let iwk = idxq + n;
    let ncc = 0;
    let smlszp = smlsiz + 1;
    let _ = smlszp;
    let vf = 1;
    let vl = vf + m;
    let nwork1 = vl + m;
    let (nlvl, nd) = dlasdt(n, iwork.at(inode), iwork.at(ndiml), iwork.at(ndimr), smlsiz);
    let ndb1 = (nd + 1) / 2;
    for i in ndb1..=nd {
        let i1 = i - 1;
        let ic = iwork.g(inode + i1);
        let nl = iwork.g(ndiml + i1);
        let nlp1 = nl + 1;
        let nr = iwork.g(ndimr + i1);
        let nlf = ic - nl;
        let nrf = ic + 1;
        let mut idxqi = idxq + nlf - 2;
        let mut vfi = vf + nlf - 1;
        let mut vli = vl + nlf - 1;
        let mut sqrei = 1;
        dlaset(b'A', nl, nl, ZERO, ONE, u.at2(nlf, 1, ldu), ldu);
        dlaset(b'A', nlp1, nlp1, ZERO, ONE, vt.at2(nlf, 1, ldu), ldu);
        let info = dlasdq(b'U', sqrei, nl, nlp1, nl, ncc, d.at(nlf), e.at(nlf), vt.at2(nlf, 1, ldu), ldu, u.at2(nlf, 1, ldu), ldu, u.at2(nlf, 1, ldu), ldu, work.at(nwork1));
        dcopy(nlp1, vt.at2(nlf, 1, ldu), 1, work.at(vfi), 1);
        dcopy(nlp1, vt.at2(nlf, nlp1, ldu), 1, work.at(vli), 1);
        if info != 0 { return info; }
        for j in 1..=nl { iwork.s(idxqi + j, j); }
        sqrei = if i == nd && sqre == 0 { 0 } else { 1 };
        idxqi += nlp1;
        vfi += nlp1;
        vli += nlp1;
        let nrp1 = nr + sqrei;
        dlaset(b'A', nr, nr, ZERO, ONE, u.at2(nrf, 1, ldu), ldu);
        dlaset(b'A', nrp1, nrp1, ZERO, ONE, vt.at2(nrf, 1, ldu), ldu);
        let info = dlasdq(b'U', sqrei, nr, nrp1, nr, ncc, d.at(nrf), e.at(nrf), vt.at2(nrf, 1, ldu), ldu, u.at2(nrf, 1, ldu), ldu, u.at2(nrf, 1, ldu), ldu, work.at(nwork1));
        dcopy(nrp1, vt.at2(nrf, 1, ldu), 1, work.at(vfi), 1);
        dcopy(nrp1, vt.at2(nrf, nrp1, ldu), 1, work.at(vli), 1);
        if info != 0 { return info; }
        for j in 1..=nr { iwork.s(idxqi + j, j); }
    }
    let mut j: isize = 1 << nlvl;
    for lvl in (1..=nlvl).rev() {
        let lvl2 = lvl * 2 - 1;
        let (lf, ll) = if lvl == 1 { (1, 1) } else { let lf = 1 << (lvl - 1); (lf, 2 * lf - 1) };
        for i in lf..=ll {
            let im1 = i - 1;
            let ic = iwork.g(inode + im1);
            let nl = iwork.g(ndiml + im1);
            let nr = iwork.g(ndimr + im1);
            let nlf = ic - nl;
            let sqrei = if i == ll { sqre } else { 1 };
            let vfi = vf + nlf - 1;
            let vli = vl + nlf - 1;
            let idxqi = idxq + nlf - 1;
            let alpha = d.g(ic);
            let beta = e.g(ic);
            j -= 1;
            let info = dlasd6(icompq, nl, nr, sqrei, d.at(nlf), work.at(vfi), work.at(vli), alpha, beta, iwork.at(idxqi), perm.at2(nlf, lvl, ldgcol), givptr.at(j), givcol.at2(nlf, lvl2, ldgcol), ldgcol, givnum.at2(nlf, lvl2, ldu), ldu, poles.at2(nlf, lvl2, ldu), difl.at2(nlf, lvl, ldu), difr.at2(nlf, lvl2, ldu), z.at2(nlf, lvl, ldu), k.at(j), c.at(j), s.at(j), work.at(nwork1), iwork.at(iwk));
            if info != 0 { return info; }
        }
    }
    0
}

/// DLASD6: merges two adjacent subproblems (one level of the tree). Returns INFO.
pub fn dlasd6(icompq: isize, nl: isize, nr: isize, sqre: isize, d: A, vf: A, vl: A, alpha: f64, beta: f64, idxq: I, perm: I, givptr: I, givcol: I, ldgcol: isize, givnum: A, ldgnum: isize, poles: A, difl: A, difr: A, z: A, k: I, c: A, s: A, work: A, iwork: I) -> isize {
    let n = nl + nr + 1;
    let m = n + sqre;
    let isigma = 1;
    let iw = isigma + n;
    let ivfw = iw + m;
    let ivlw = ivfw + m;
    let idx = 1;
    let idxc = idx + n;
    let idxp = idxc + n;
    let mut orgnrm = fmax(alpha.abs(), beta.abs());
    d.s(nl + 1, ZERO);
    for i in 1..=n {
        if d.g(i).abs() > orgnrm { orgnrm = d.g(i).abs(); }
    }
    dlascl(b'G', 0, 0, orgnrm, ONE, n, 1, d, n);
    let alpha = alpha / orgnrm;
    let beta = beta / orgnrm;
    let (kk, gp, cc, ss) = dlasd7(icompq, nl, nr, sqre, d, z, work.at(iw), vf, work.at(ivfw), vl, work.at(ivlw), alpha, beta, work.at(isigma), iwork.at(idx), iwork.at(idxp), idxq, perm, givcol, ldgcol, givnum, ldgnum);
    k.s(1, kk);
    givptr.s(1, gp);
    c.s(1, cc);
    s.s(1, ss);
    let info = dlasd8(icompq, kk, d, z, vf, vl, difl, difr, ldgnum, work.at(isigma), work.at(iw));
    if info != 0 { return info; }
    if icompq == 1 {
        dcopy(kk, d, 1, poles.at2(1, 1, ldgnum), 1);
        dcopy(kk, work.at(isigma), 1, poles.at2(1, 2, ldgnum), 1);
    }
    dlascl(b'G', 0, 0, ONE, orgnrm, n, 1, d, n);
    let n1 = kk;
    let n2 = n - kk;
    dlamrg(n1, n2, d, 1, -1, idxq);
    0
}

/// DLASD7: deflation of the merged problem. Returns (K, GIVPTR, C, S).
pub fn dlasd7(icompq: isize, nl: isize, nr: isize, sqre: isize, d: A, z: A, zw: A, vf: A, vfw: A, vl: A, vlw: A, alpha: f64, beta: f64, dsigma: A, idx: I, idxp: I, idxq: I, perm: I, givcol: I, ldgcol: isize, givnum: A, ldgnum: isize) -> (isize, isize, f64, f64) {
    let n = nl + nr + 1;
    let m = n + sqre;
    let nlp1 = nl + 1;
    let nlp2 = nl + 2;
    let mut givptr = 0;
    let (mut c, mut s) = (ZERO, ZERO);
    let z1 = alpha * vl.g(nlp1);
    vl.s(nlp1, ZERO);
    let tau = vf.g(nlp1);
    for i in (1..=nl).rev() {
        z.s(i + 1, alpha * vl.g(i));
        vl.s(i, ZERO);
        vf.s(i + 1, vf.g(i));
        d.s(i + 1, d.g(i));
        idxq.s(i + 1, idxq.g(i) + 1);
    }
    vf.s(1, tau);
    for i in nlp2..=m {
        z.s(i, beta * vf.g(i));
        vf.s(i, ZERO);
    }
    for i in nlp2..=n { idxq.s(i, idxq.g(i) + nlp1); }
    for i in 2..=n {
        dsigma.s(i, d.g(idxq.g(i)));
        zw.s(i, z.g(idxq.g(i)));
        vfw.s(i, vf.g(idxq.g(i)));
        vlw.s(i, vl.g(idxq.g(i)));
    }
    dlamrg(nl, nr, dsigma.at(2), 1, 1, idx.at(2));
    for i in 2..=n {
        let idxi = 1 + idx.g(i);
        d.s(i, dsigma.g(idxi));
        z.s(i, zw.g(idxi));
        vf.s(i, vfw.g(idxi));
        vl.s(i, vlw.g(idxi));
    }
    let eps = dlamch(b'E');
    let tol = fmax(alpha.abs(), beta.abs());
    let tol = EIGHT * EIGHT * eps * fmax(d.g(n).abs(), tol);
    let mut k = 1;
    let mut k2 = n + 1;
    let mut jprev = 0;
    let mut all_deflated = false;
    let mut found = false;
    for j in 2..=n {
        if z.g(j).abs() <= tol {
            k2 -= 1;
            idxp.s(k2, j);
            if j == n { all_deflated = true; break; }
        } else {
            jprev = j;
            found = true;
            break;
        }
    }
    if !all_deflated {
        assert!(found);
        let mut j = jprev;
        loop {
            j += 1;
            if j > n { break; }
            if z.g(j).abs() <= tol {
                k2 -= 1;
                idxp.s(k2, j);
            } else if (d.g(j) - d.g(jprev)).abs() <= tol {
                s = z.g(jprev);
                c = z.g(j);
                let tau = dlapy2(c, s);
                z.s(j, tau);
                z.s(jprev, ZERO);
                c /= tau;
                s = -s / tau;
                if icompq == 1 {
                    givptr += 1;
                    let mut idxjp = idxq.g(idx.g(jprev) + 1);
                    let mut idxj = idxq.g(idx.g(j) + 1);
                    if idxjp <= nlp1 { idxjp -= 1; }
                    if idxj <= nlp1 { idxj -= 1; }
                    givcol.s2(givptr, 2, ldgcol, idxjp);
                    givcol.s2(givptr, 1, ldgcol, idxj);
                    givnum.s2(givptr, 2, ldgnum, c);
                    givnum.s2(givptr, 1, ldgnum, s);
                }
                drot(1, vf.at(jprev), 1, vf.at(j), 1, c, s);
                drot(1, vl.at(jprev), 1, vl.at(j), 1, c, s);
                k2 -= 1;
                idxp.s(k2, jprev);
                jprev = j;
            } else {
                k += 1;
                zw.s(k, z.g(jprev));
                dsigma.s(k, d.g(jprev));
                idxp.s(k, jprev);
                jprev = j;
            }
        }
        // label 90
        k += 1;
        zw.s(k, z.g(jprev));
        dsigma.s(k, d.g(jprev));
        idxp.s(k, jprev);
    }
    // label 100
    for j in 2..=n {
        let jp = idxp.g(j);
        dsigma.s(j, d.g(jp));
        vfw.s(j, vf.g(jp));
        vlw.s(j, vl.g(jp));
    }
    if icompq == 1 {
        for j in 2..=n {
            let jp = idxp.g(j);
            perm.s(j, idxq.g(idx.g(jp) + 1));
            if perm.g(j) <= nlp1 { perm.s(j, perm.g(j) - 1); }
        }
    }
    dcopy(n - k, dsigma.at(k + 1), 1, d.at(k + 1), 1);
    dsigma.s(1, ZERO);
    let hlftol = tol / TWO;
    if dsigma.g(2).abs() <= hlftol { dsigma.s(2, hlftol); }
    if m > n {
        z.s(1, dlapy2(z1, z.g(m)));
        if z.g(1) <= tol {
            c = ONE;
            s = ZERO;
            z.s(1, tol);
        } else {
            c = z1 / z.g(1);
            s = -z.g(m) / z.g(1);
        }
        drot(1, vf.at(m), 1, vf.at(1), 1, c, s);
        drot(1, vl.at(m), 1, vl.at(1), 1, c, s);
    } else if z1.abs() <= tol {
        z.s(1, tol);
    } else {
        z.s(1, z1);
    }
    dcopy(k - 1, zw.at(2), 1, z.at(2), 1);
    dcopy(n - 1, vfw.at(2), 1, vf.at(2), 1);
    dcopy(n - 1, vlw.at(2), 1, vl.at(2), 1);
    (k, givptr, c, s)
}

/// DLASD8: the singular values of the deflated secular equation and the updated vectors.
/// Returns INFO.
pub fn dlasd8(icompq: isize, k: isize, d: A, z: A, vf: A, vl: A, difl: A, difr: A, lddifr: isize, dsigma: A, work: A) -> isize {
    if k == 1 {
        d.s(1, z.g(1).abs());
        difl.s(1, d.g(1));
        if icompq == 1 {
            difl.s(2, ONE);
            difr.s2(1, 2, lddifr, ONE);
        }
        return 0;
    }
    for i in 1..=k { dsigma.s(i, dlamc3(dsigma.g(i), dsigma.g(i)) - dsigma.g(i)); }
    let iwk1 = 1;
    let iwk2 = iwk1 + k;
    let iwk3 = iwk2 + k;
    let iwk2i = iwk2 - 1;
    let iwk3i = iwk3 - 1;
    let mut rho = dnrm2(k, z, 1);
    dlascl(b'G', 0, 0, rho, ONE, k, 1, z, k);
    rho *= rho;
    dlaset(b'A', k, 1, ONE, ONE, work.at(iwk3), k);
    for j in 1..=k {
        let (info, sig) = dlasd4(k, j, dsigma, z, work.at(iwk1), rho, work.at(iwk2));
        d.s(j, sig);
        if info != 0 { return info; }
        work.s(iwk3i + j, work.g(iwk3i + j) * work.g(j) * work.g(iwk2i + j));
        difl.s(j, -work.g(j));
        difr.s2(j, 1, lddifr, -work.g(j + 1));
        for i in (1..j).chain(j + 1..=k) {
            work.s(iwk3i + i, work.g(iwk3i + i) * work.g(i) * work.g(iwk2i + i) / (dsigma.g(i) - dsigma.g(j)) / (dsigma.g(i) + dsigma.g(j)));
        }
    }
    for i in 1..=k { z.s(i, sign(work.g(iwk3i + i).abs().sqrt(), z.g(i))); }
    for j in 1..=k {
        let diflj = difl.g(j);
        let dj = d.g(j);
        let dsigj = -dsigma.g(j);
        let (mut difrj, mut dsigjp) = (ZERO, ZERO);
        if j < k {
            difrj = -difr.g2(j, 1, lddifr);
            dsigjp = -dsigma.g(j + 1);
        }
        work.s(j, -z.g(j) / diflj / (dsigma.g(j) + dj));
        for i in 1..j {
            work.s(i, z.g(i) / (dlamc3(dsigma.g(i), dsigj) - diflj) / (dsigma.g(i) + dj));
        }
        for i in j + 1..=k {
            work.s(i, z.g(i) / (dlamc3(dsigma.g(i), dsigjp) + difrj) / (dsigma.g(i) + dj));
        }
        let temp = dnrm2(k, work, 1);
        work.s(iwk2i + j, ddot(k, work, 1, vf, 1) / temp);
        work.s(iwk3i + j, ddot(k, work, 1, vl, 1) / temp);
        if icompq == 1 { difr.s2(j, 2, lddifr, temp); }
    }
    dcopy(k, work.at(iwk2), 1, vf, 1);
    dcopy(k, work.at(iwk3), 1, vl, 1);
    0
}

/// DLASD5: the i-th square root of the 2 x 2 secular equation. Returns SIGMA.
pub fn dlasd5(i: isize, d: A, z: A, delta: A, rho: f64, work: A) -> f64 {
    let del = d.g(2) - d.g(1);
    let delsq = del * (d.g(2) + d.g(1));
    let dsigma;
    if i == 1 {
        let w = ONE + FOUR * rho * (z.g(2) * z.g(2) / (d.g(1) + THREE * d.g(2)) - z.g(1) * z.g(1) / (THREE * d.g(1) + d.g(2))) / del;
        if w > ZERO {
            let b = delsq + rho * (z.g(1) * z.g(1) + z.g(2) * z.g(2));
            let c = rho * z.g(1) * z.g(1) * delsq;
            let mut tau = TWO * c / (b + (b * b - FOUR * c).abs().sqrt());
            tau /= d.g(1) + (d.g(1) * d.g(1) + tau).sqrt();
            dsigma = d.g(1) + tau;
            delta.s(1, -tau);
            delta.s(2, del - tau);
            work.s(1, TWO * d.g(1) + tau);
            work.s(2, (d.g(1) + tau) + d.g(2));
        } else {
            let b = -delsq + rho * (z.g(1) * z.g(1) + z.g(2) * z.g(2));
            let c = rho * z.g(2) * z.g(2) * delsq;
            let mut tau = if b > ZERO { -(TWO * c / (b + (b * b + FOUR * c).sqrt())) } else { (b - (b * b + FOUR * c).sqrt()) / TWO };
            tau /= d.g(2) + (d.g(2) * d.g(2) + tau).abs().sqrt();
            dsigma = d.g(2) + tau;
            delta.s(1, -(del + tau));
            delta.s(2, -tau);
            work.s(1, d.g(1) + tau + d.g(2));
            work.s(2, TWO * d.g(2) + tau);
        }
    } else {
        let b = -delsq + rho * (z.g(1) * z.g(1) + z.g(2) * z.g(2));
        let c = rho * z.g(2) * z.g(2) * delsq;
        let mut tau = if b > ZERO { (b + (b * b + FOUR * c).sqrt()) / TWO } else { TWO * c / (-b + (b * b + FOUR * c).sqrt()) };
        tau /= d.g(2) + (d.g(2) * d.g(2) + tau).sqrt();
        dsigma = d.g(2) + tau;
        delta.s(1, -(del + tau));
        delta.s(2, -tau);
        work.s(1, d.g(1) + tau + d.g(2));
        work.s(2, TWO * d.g(2) + tau);
    }
    dsigma
}

/// The sums of DLASD4 over j = 1..iim1 (PSI, DPSI, ERRETM).
#[inline(always)]
fn psi_sums(lo: isize, hi: isize, z: A, work: A, delta: A) -> (f64, f64, f64) {
    let (mut psi, mut dpsi, mut erretm) = (ZERO, ZERO, ZERO);
    for j in lo..=hi {
        let temp = z.g(j) / (work.g(j) * delta.g(j));
        psi += z.g(j) * temp;
        dpsi += temp * temp;
        erretm += psi;
    }
    (psi, dpsi, erretm)
}

/// The quadratic step of DLASD4 when SWTCH3 is false (the 2-pole model).
#[inline(always)]
fn eta_quadratic(a: f64, b: f64, c: f64) -> f64 {
    if a <= ZERO {
        (a - (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c)
    } else {
        TWO * b / (a + (a * a - FOUR * b * c).abs().sqrt())
    }
}

/// DLASD4: the i-th updated singular value of the secular equation. Returns (INFO, SIGMA).
pub fn dlasd4(n: isize, i: isize, d: A, z: A, delta: A, rho: f64, work: A) -> (isize, f64) {
    const MAXIT: isize = 400;
    if n == 1 {
        let sigma = (d.g(1) * d.g(1) + rho * z.g(1) * z.g(1)).sqrt();
        delta.s(1, ONE);
        work.s(1, ONE);
        return (0, sigma);
    }
    if n == 2 {
        return (0, dlasd5(i, d, z, delta, rho, work));
    }
    let eps = dlamch(b'E');
    let rhoinv = ONE / rho;
    let mut tau2;
    let mut sigma;
    if i == n {
        let ii = n - 1;
        let mut niter = 1;
        let temp = rho / TWO;
        let temp1 = temp / (d.g(n) + (d.g(n) * d.g(n) + temp).sqrt());
        for j in 1..=n {
            work.s(j, d.g(j) + d.g(n) + temp1);
            delta.s(j, (d.g(j) - d.g(n)) - temp1);
        }
        let mut psi = ZERO;
        for j in 1..=n - 2 { psi += z.g(j) * z.g(j) / (delta.g(j) * work.g(j)); }
        let c = rhoinv + psi;
        let w = c + z.g(ii) * z.g(ii) / (delta.g(ii) * work.g(ii)) + z.g(n) * z.g(n) / (delta.g(n) * work.g(n));
        let mut tau;
        if w <= ZERO {
            let temp1 = (d.g(n) * d.g(n) + rho).sqrt();
            let temp = z.g(n - 1) * z.g(n - 1) / ((d.g(n - 1) + temp1) * (d.g(n) - d.g(n - 1) + rho / (d.g(n) + temp1))) + z.g(n) * z.g(n) / rho;
            if c <= temp {
                tau = rho;
            } else {
                let delsq = (d.g(n) - d.g(n - 1)) * (d.g(n) + d.g(n - 1));
                let a = -c * delsq + z.g(n - 1) * z.g(n - 1) + z.g(n) * z.g(n);
                let b = z.g(n) * z.g(n) * delsq;
                tau2 = if a < ZERO { TWO * b / ((a * a + FOUR * b * c).sqrt() - a) } else { (a + (a * a + FOUR * b * c).sqrt()) / (TWO * c) };
                tau = tau2 / (d.g(n) + (d.g(n) * d.g(n) + tau2).sqrt());
            }
        } else {
            let delsq = (d.g(n) - d.g(n - 1)) * (d.g(n) + d.g(n - 1));
            let a = -c * delsq + z.g(n - 1) * z.g(n - 1) + z.g(n) * z.g(n);
            let b = z.g(n) * z.g(n) * delsq;
            tau2 = if a < ZERO { TWO * b / ((a * a + FOUR * b * c).sqrt() - a) } else { (a + (a * a + FOUR * b * c).sqrt()) / (TWO * c) };
            tau = tau2 / (d.g(n) + (d.g(n) * d.g(n) + tau2).sqrt());
        }
        sigma = d.g(n) + tau;
        for j in 1..=n {
            delta.s(j, (d.g(j) - d.g(n)) - tau);
            work.s(j, d.g(j) + d.g(n) + tau);
        }
        let mut dpsi = ZERO;
        let mut psi = ZERO;
        let mut erretm = ZERO;
        for j in 1..=ii {
            let temp = z.g(j) / (delta.g(j) * work.g(j));
            psi += z.g(j) * temp;
            dpsi += temp * temp;
            erretm += psi;
        }
        erretm = erretm.abs();
        let temp = z.g(n) / (delta.g(n) * work.g(n));
        let mut phi = z.g(n) * temp;
        let mut dphi = temp * temp;
        erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv;
        let mut w = rhoinv + phi + psi;
        if w.abs() <= eps * erretm { return (0, sigma); }
        niter += 1;
        let dtnsq1 = work.g(n - 1) * delta.g(n - 1);
        let dtnsq = work.g(n) * delta.g(n);
        let mut c = w - dtnsq1 * dpsi - dtnsq * dphi;
        let a = (dtnsq + dtnsq1) * w - dtnsq * dtnsq1 * (dpsi + dphi);
        let b = dtnsq * dtnsq1 * w;
        if c < ZERO { c = c.abs(); }
        let mut eta = if c == ZERO {
            rho - sigma * sigma
        } else if a >= ZERO {
            (a + (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c)
        } else {
            TWO * b / (a - (a * a - FOUR * b * c).abs().sqrt())
        };
        if w * eta > ZERO { eta = -w / (dpsi + dphi); }
        let temp = eta - dtnsq;
        if temp > rho { eta = rho + dtnsq; }
        eta /= sigma + (eta + sigma * sigma).sqrt();
        tau += eta;
        sigma += eta;
        for j in 1..=n {
            delta.s(j, delta.g(j) - eta);
            work.s(j, work.g(j) + eta);
        }
        (psi, dpsi, erretm) = psi_sums(1, ii, z, work, delta);
        erretm = erretm.abs();
        tau2 = work.g(n) * delta.g(n);
        let temp = z.g(n) / tau2;
        phi = z.g(n) * temp;
        dphi = temp * temp;
        erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv;
        w = rhoinv + phi + psi;
        let iter = niter + 1;
        for _niter in iter..=MAXIT {
            if w.abs() <= eps * erretm { return (0, sigma); }
            let dtnsq1 = work.g(n - 1) * delta.g(n - 1);
            let dtnsq = work.g(n) * delta.g(n);
            let c = w - dtnsq1 * dpsi - dtnsq * dphi;
            let a = (dtnsq + dtnsq1) * w - dtnsq1 * dtnsq * (dpsi + dphi);
            let b = dtnsq1 * dtnsq * w;
            let mut eta = if a >= ZERO {
                (a + (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c)
            } else {
                TWO * b / (a - (a * a - FOUR * b * c).abs().sqrt())
            };
            if w * eta > ZERO { eta = -w / (dpsi + dphi); }
            let temp = eta - dtnsq;
            if temp <= ZERO { eta /= TWO; }
            eta /= sigma + (eta + sigma * sigma).sqrt();
            tau += eta;
            sigma += eta;
            for j in 1..=n {
                delta.s(j, delta.g(j) - eta);
                work.s(j, work.g(j) + eta);
            }
            (psi, dpsi, erretm) = psi_sums(1, ii, z, work, delta);
            erretm = erretm.abs();
            tau2 = work.g(n) * delta.g(n);
            let temp = z.g(n) / tau2;
            phi = z.g(n) * temp;
            dphi = temp * temp;
            erretm = EIGHT * (-phi - psi) + erretm - phi + rhoinv;
            w = rhoinv + phi + psi;
        }
        let _ = tau;
        return (1, sigma);
    }
    // 1 <= i < n
    let mut niter = 1;
    let ip1 = i + 1;
    let delsq = (d.g(ip1) - d.g(i)) * (d.g(ip1) + d.g(i));
    let delsq2 = delsq / TWO;
    let sq2 = ((d.g(i) * d.g(i) + d.g(ip1) * d.g(ip1)) / TWO).sqrt();
    let temp = delsq2 / (d.g(i) + sq2);
    for j in 1..=n {
        work.s(j, d.g(j) + d.g(i) + temp);
        delta.s(j, (d.g(j) - d.g(i)) - temp);
    }
    let mut psi = ZERO;
    for j in 1..i { psi += z.g(j) * z.g(j) / (work.g(j) * delta.g(j)); }
    let mut phi = ZERO;
    for j in (i + 2..=n).rev() { phi += z.g(j) * z.g(j) / (work.g(j) * delta.g(j)); }
    let c = rhoinv + psi + phi;
    let w = c + z.g(i) * z.g(i) / (work.g(i) * delta.g(i)) + z.g(ip1) * z.g(ip1) / (work.g(ip1) * delta.g(ip1));
    let mut geomavg = false;
    let orgati;
    let ii;
    let mut sglb;
    let mut sgub;
    let mut tau;
    if w > ZERO {
        orgati = true;
        ii = i;
        sglb = ZERO;
        sgub = delsq2 / (d.g(i) + sq2);
        let a = c * delsq + z.g(i) * z.g(i) + z.g(ip1) * z.g(ip1);
        let b = z.g(i) * z.g(i) * delsq;
        tau2 = if a > ZERO { TWO * b / (a + (a * a - FOUR * b * c).abs().sqrt()) } else { (a - (a * a - FOUR * b * c).abs().sqrt()) / (TWO * c) };
        tau = tau2 / (d.g(i) + (d.g(i) * d.g(i) + tau2).sqrt());
        let temp = eps.sqrt();
        if d.g(i) <= temp * d.g(ip1) && z.g(i).abs() <= temp && d.g(i) > ZERO {
            tau = fmin(TEN * d.g(i), sgub);
            geomavg = true;
        }
    } else {
        orgati = false;
        ii = ip1;
        sglb = -delsq2 / (d.g(ii) + sq2);
        sgub = ZERO;
        let a = c * delsq - z.g(i) * z.g(i) - z.g(ip1) * z.g(ip1);
        let b = z.g(ip1) * z.g(ip1) * delsq;
        tau2 = if a < ZERO { TWO * b / (a - (a * a + FOUR * b * c).abs().sqrt()) } else { -((a + (a * a + FOUR * b * c).abs().sqrt()) / (TWO * c)) };
        tau = tau2 / (d.g(ip1) + (d.g(ip1) * d.g(ip1) + tau2).abs().sqrt());
    }
    sigma = d.g(ii) + tau;
    for j in 1..=n {
        work.s(j, d.g(j) + d.g(ii) + tau);
        delta.s(j, (d.g(j) - d.g(ii)) - tau);
    }
    let iim1 = ii - 1;
    let iip1 = ii + 1;
    let (mut psi, mut dpsi, mut erretm) = psi_sums(1, iim1, z, work, delta);
    erretm = erretm.abs();
    let mut dphi = ZERO;
    let mut phi = ZERO;
    for j in (iip1..=n).rev() {
        let temp = z.g(j) / (work.g(j) * delta.g(j));
        phi += z.g(j) * temp;
        dphi += temp * temp;
        erretm += phi;
    }
    let mut w = rhoinv + phi + psi;
    let mut swtch3 = false;
    if orgati { if w < ZERO { swtch3 = true; } } else if w > ZERO { swtch3 = true; }
    if ii == 1 || ii == n { swtch3 = false; }
    let temp = z.g(ii) / (work.g(ii) * delta.g(ii));
    let mut dw = dpsi + dphi + temp * temp;
    let temp = z.g(ii) * temp;
    w += temp;
    erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs();
    if w.abs() <= eps * erretm { return (0, sigma); }
    if w <= ZERO { sglb = fmax(sglb, tau); } else { sgub = fmin(sgub, tau); }
    niter += 1;
    let mut eta;
    let mut zz = [ZERO; 3];
    let mut dd = [ZERO; 3];
    // the step with the 2-pole model (C, A, B of the original), with or without SWTCH
    let two_pole = |w: f64, dw: f64, dpsi: &mut f64, dphi: &mut f64, swtch: bool| -> f64 {
        let dtipsq = work.g(ip1) * delta.g(ip1);
        let dtisq = work.g(i) * delta.g(i);
        let c;
        if !swtch {
            c = if orgati {
                let q = z.g(i) / dtisq;
                w - dtipsq * dw + delsq * (q * q)
            } else {
                let q = z.g(ip1) / dtipsq;
                w - dtisq * dw - delsq * (q * q)
            };
        } else {
            let temp = z.g(ii) / (work.g(ii) * delta.g(ii));
            if orgati { *dpsi += temp * temp; } else { *dphi += temp * temp; }
            c = w - dtisq * *dpsi - dtipsq * *dphi;
        }
        let mut a = (dtipsq + dtisq) * w - dtipsq * dtisq * dw;
        let b = dtipsq * dtisq * w;
        if c == ZERO {
            if a == ZERO {
                if !swtch {
                    a = if orgati { z.g(i) * z.g(i) + dtipsq * dtipsq * (*dpsi + *dphi) } else { z.g(ip1) * z.g(ip1) + dtisq * dtisq * (*dpsi + *dphi) };
                } else {
                    a = dtisq * dtisq * *dpsi + dtipsq * dtipsq * *dphi;
                }
            }
            b / a
        } else {
            eta_quadratic(a, b, c)
        }
    };
    if !swtch3 {
        eta = two_pole(w, dw, &mut dpsi, &mut dphi, false);
    } else {
        let dtiim = work.g(iim1) * delta.g(iim1);
        let dtiip = work.g(iip1) * delta.g(iip1);
        let temp = rhoinv + psi + phi;
        let c;
        if orgati {
            let mut temp1 = z.g(iim1) / dtiim;
            temp1 *= temp1;
            c = (temp - dtiip * (dpsi + dphi)) - (d.g(iim1) - d.g(iip1)) * (d.g(iim1) + d.g(iip1)) * temp1;
            zz[0] = z.g(iim1) * z.g(iim1);
            zz[2] = if dpsi < temp1 { dtiip * dtiip * dphi } else { dtiip * dtiip * ((dpsi - temp1) + dphi) };
        } else {
            let mut temp1 = z.g(iip1) / dtiip;
            temp1 *= temp1;
            c = (temp - dtiim * (dpsi + dphi)) - (d.g(iip1) - d.g(iim1)) * (d.g(iim1) + d.g(iip1)) * temp1;
            zz[0] = if dphi < temp1 { dtiim * dtiim * dpsi } else { dtiim * dtiim * (dpsi + (dphi - temp1)) };
            zz[2] = z.g(iip1) * z.g(iip1);
        }
        zz[1] = z.g(ii) * z.g(ii);
        dd[0] = dtiim;
        dd[1] = delta.g(ii) * work.g(ii);
        dd[2] = dtiip;
        let (info6, e6) = dlaed6(niter, orgati, c, &dd, &zz, w);
        eta = e6;
        if info6 != 0 {
            swtch3 = false;
            eta = two_pole(w, dw, &mut dpsi, &mut dphi, false);
        }
    }
    if w * eta >= ZERO { eta = -w / dw; }
    eta /= sigma + (sigma * sigma + eta).sqrt();
    let temp = tau + eta;
    if temp > sgub || temp < sglb {
        eta = if w < ZERO { (sgub - tau) / TWO } else { (sglb - tau) / TWO };
        if geomavg {
            if w < ZERO { if tau > ZERO { eta = (sgub * tau).sqrt() - tau; } }
            else if sglb > ZERO { eta = (sglb * tau).sqrt() - tau; }
        }
    }
    let mut prew = w;
    tau += eta;
    sigma += eta;
    for j in 1..=n {
        work.s(j, work.g(j) + eta);
        delta.s(j, delta.g(j) - eta);
    }
    (psi, dpsi, erretm) = psi_sums(1, iim1, z, work, delta);
    erretm = erretm.abs();
    dphi = ZERO;
    phi = ZERO;
    for j in (iip1..=n).rev() {
        let temp = z.g(j) / (work.g(j) * delta.g(j));
        phi += z.g(j) * temp;
        dphi += temp * temp;
        erretm += phi;
    }
    tau2 = work.g(ii) * delta.g(ii);
    let temp = z.g(ii) / tau2;
    dw = dpsi + dphi + temp * temp;
    let temp = z.g(ii) * temp;
    w = rhoinv + phi + psi + temp;
    erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs();
    let mut swtch = false;
    if orgati { if -w > prew.abs() / TEN { swtch = true; } } else if w > prew.abs() / TEN { swtch = true; }
    let iter = niter + 1;
    for niter in iter..=MAXIT {
        if w.abs() <= eps * erretm { return (0, sigma); }
        if w <= ZERO { sglb = fmax(sglb, tau); } else { sgub = fmin(sgub, tau); }
        if !swtch3 {
            eta = two_pole(w, dw, &mut dpsi, &mut dphi, swtch);
        } else {
            let dtiim = work.g(iim1) * delta.g(iim1);
            let dtiip = work.g(iip1) * delta.g(iip1);
            let temp = rhoinv + psi + phi;
            let c;
            if swtch {
                c = temp - dtiim * dpsi - dtiip * dphi;
                zz[0] = dtiim * dtiim * dpsi;
                zz[2] = dtiip * dtiip * dphi;
            } else if orgati {
                let mut temp1 = z.g(iim1) / dtiim;
                temp1 *= temp1;
                let temp2 = (d.g(iim1) - d.g(iip1)) * (d.g(iim1) + d.g(iip1)) * temp1;
                c = temp - dtiip * (dpsi + dphi) - temp2;
                zz[0] = z.g(iim1) * z.g(iim1);
                zz[2] = if dpsi < temp1 { dtiip * dtiip * dphi } else { dtiip * dtiip * ((dpsi - temp1) + dphi) };
            } else {
                let mut temp1 = z.g(iip1) / dtiip;
                temp1 *= temp1;
                let temp2 = (d.g(iip1) - d.g(iim1)) * (d.g(iim1) + d.g(iip1)) * temp1;
                c = temp - dtiim * (dpsi + dphi) - temp2;
                zz[0] = if dphi < temp1 { dtiim * dtiim * dpsi } else { dtiim * dtiim * (dpsi + (dphi - temp1)) };
                zz[2] = z.g(iip1) * z.g(iip1);
            }
            dd[0] = dtiim;
            dd[1] = delta.g(ii) * work.g(ii);
            dd[2] = dtiip;
            let (info6, e6) = dlaed6(niter, orgati, c, &dd, &zz, w);
            eta = e6;
            if info6 != 0 {
                swtch3 = false;
                eta = two_pole(w, dw, &mut dpsi, &mut dphi, swtch);
            }
        }
        if w * eta >= ZERO { eta = -w / dw; }
        eta /= sigma + (sigma * sigma + eta).sqrt();
        let temp = tau + eta;
        if temp > sgub || temp < sglb {
            eta = if w < ZERO { (sgub - tau) / TWO } else { (sglb - tau) / TWO };
            if geomavg {
                if w < ZERO { if tau > ZERO { eta = (sgub * tau).sqrt() - tau; } }
                else if sglb > ZERO { eta = (sglb * tau).sqrt() - tau; }
            }
        }
        prew = w;
        tau += eta;
        sigma += eta;
        for j in 1..=n {
            work.s(j, work.g(j) + eta);
            delta.s(j, delta.g(j) - eta);
        }
        (psi, dpsi, erretm) = psi_sums(1, iim1, z, work, delta);
        erretm = erretm.abs();
        dphi = ZERO;
        phi = ZERO;
        for j in (iip1..=n).rev() {
            let temp = z.g(j) / (work.g(j) * delta.g(j));
            phi += z.g(j) * temp;
            dphi += temp * temp;
            erretm += phi;
        }
        tau2 = work.g(ii) * delta.g(ii);
        let temp = z.g(ii) / tau2;
        dw = dpsi + dphi + temp * temp;
        let temp = z.g(ii) * temp;
        w = rhoinv + phi + psi + temp;
        erretm = EIGHT * (phi - psi) + erretm + TWO * rhoinv + THREE * temp.abs();
        if w * prew > ZERO && w.abs() > prew.abs() / TEN { swtch = !swtch; }
    }
    let _ = tau2;
    (1, sigma)
}

/// DLAED6: one root of the 3-pole rational function (Newton-like). Returns (INFO, TAU).
pub fn dlaed6(kniter: isize, orgati: bool, rho: f64, d: &[f64; 3], z: &[f64; 3], finit: f64) -> (isize, f64) {
    const MAXIT: isize = 40;
    let (mut lbd, mut ubd) = if orgati { (d[1], d[2]) } else { (d[0], d[1]) };
    if finit < ZERO { lbd = ZERO; } else { ubd = ZERO; }
    let mut niter = 1;
    let mut tau = ZERO;
    if kniter == 2 {
        let (mut a, mut b, mut c);
        if orgati {
            let temp = (d[2] - d[1]) / TWO;
            c = rho + z[0] / ((d[0] - d[1]) - temp);
            a = c * (d[1] + d[2]) + z[1] + z[2];
            b = c * d[1] * d[2] + z[1] * d[2] + z[2] * d[1];
        } else {
            let temp = (d[0] - d[1]) / TWO;
            c = rho + z[2] / ((d[2] - d[1]) - temp);
            a = c * (d[0] + d[1]) + z[0] + z[1];
            b = c * d[0] * d[1] + z[0] * d[1] + z[1] * d[0];
        }
        let temp = fmax(fmax(a.abs(), b.abs()), c.abs());
        a /= temp;
        b /= temp;
        c /= temp;
        tau = if c == ZERO { b / a } else { eta_quadratic(a, b, c) };
        if tau < lbd || tau > ubd { tau = (lbd + ubd) / TWO; }
        if d[0] == tau || d[1] == tau || d[2] == tau {
            tau = ZERO;
        } else {
            let temp = finit + tau * z[0] / (d[0] * (d[0] - tau)) + tau * z[1] / (d[1] * (d[1] - tau)) + tau * z[2] / (d[2] * (d[2] - tau));
            if temp <= ZERO { lbd = tau; } else { ubd = tau; }
            if finit.abs() <= temp.abs() { tau = ZERO; }
        }
    }
    let eps = dlamch(b'E');
    let base = dlamch(b'B');
    let e = (dlamch(b'S').glibc_ln() / base.glibc_ln() / THREE) as i32;
    let small1 = super::f::pow2(e); // BASE**e with BASE = 2
    let sminv1 = ONE / small1;
    let small2 = small1 * small1;
    let sminv2 = sminv1 * sminv1;
    let temp = if orgati { fmin((d[1] - tau).abs(), (d[2] - tau).abs()) } else { fmin((d[0] - tau).abs(), (d[1] - tau).abs()) };
    let mut scale = false;
    let mut dscale = [ZERO; 3];
    let mut zscale = [ZERO; 3];
    let mut sclinv = ONE;
    if temp <= small1 {
        scale = true;
        let sclfac;
        if temp <= small2 { sclfac = sminv2; sclinv = small2; } else { sclfac = sminv1; sclinv = small1; }
        for i in 0..3 { dscale[i] = d[i] * sclfac; zscale[i] = z[i] * sclfac; }
        tau *= sclfac;
        lbd *= sclfac;
        ubd *= sclfac;
    } else {
        dscale = *d;
        zscale = *z;
    }
    let mut fc = ZERO;
    let mut df = ZERO;
    let mut ddf = ZERO;
    for i in 0..3 {
        let temp = ONE / (dscale[i] - tau);
        let temp1 = zscale[i] * temp;
        let temp2 = temp1 * temp;
        let temp3 = temp2 * temp;
        fc += temp1 / dscale[i];
        df += temp2;
        ddf += temp3;
    }
    let mut f = finit + tau * fc;
    let mut info = 0;
    'done: {
        if f.abs() <= ZERO { break 'done; }
        if f <= ZERO { lbd = tau; } else { ubd = tau; }
        niter += 1;
        for _niter in niter..=MAXIT {
            let (temp1, temp2) = if orgati { (dscale[1] - tau, dscale[2] - tau) } else { (dscale[0] - tau, dscale[1] - tau) };
            let mut a = (temp1 + temp2) * f - temp1 * temp2 * df;
            let mut b = temp1 * temp2 * f;
            let mut c = f - (temp1 + temp2) * df + temp1 * temp2 * ddf;
            let temp = fmax(fmax(a.abs(), b.abs()), c.abs());
            a /= temp;
            b /= temp;
            c /= temp;
            let mut eta = if c == ZERO { b / a } else { eta_quadratic(a, b, c) };
            if f * eta >= ZERO { eta = -f / df; }
            tau += eta;
            if tau < lbd || tau > ubd { tau = (lbd + ubd) / TWO; }
            fc = ZERO;
            let mut erretm = ZERO;
            df = ZERO;
            ddf = ZERO;
            for i in 0..3 {
                if dscale[i] - tau != ZERO {
                    let temp = ONE / (dscale[i] - tau);
                    let temp1 = zscale[i] * temp;
                    let temp2 = temp1 * temp;
                    let temp3 = temp2 * temp;
                    let temp4 = temp1 / dscale[i];
                    fc += temp4;
                    erretm += temp4.abs();
                    df += temp2;
                    ddf += temp3;
                } else {
                    break 'done;
                }
            }
            f = finit + tau * fc;
            erretm = EIGHT * (finit.abs() + tau.abs() * erretm) + tau.abs() * df;
            if f.abs() <= FOUR * eps * erretm || (ubd - lbd) <= FOUR * eps * tau.abs() { break 'done; }
            if f <= ZERO { lbd = tau; } else { ubd = tau; }
        }
        info = 1;
    }
    if scale { tau *= sclinv; }
    (info, tau)
}

/// DLALSA: applies the compact singular vectors of DLASDA to the right-hand sides, from the
/// left (ICOMPQ = 0) or their transposes (ICOMPQ = 1). Returns INFO.
pub fn dlalsa(icompq: isize, smlsiz: isize, n: isize, nrhs: isize, b: A, ldb: isize, bx: A, ldbx: isize, u: A, ldu: isize, vt: A, k: I, difl: A, difr: A, z: A, poles: A, givptr: I, givcol: I, ldgcol: isize, perm: I, givnum: A, c: A, s: A, work: A, iwork: I) -> isize {
    let inode = 1;
    let ndiml = inode + n;
    let ndimr = ndiml + n;
    let (nlvl, nd) = dlasdt(n, iwork.at(inode), iwork.at(ndiml), iwork.at(ndimr), smlsiz);
    if icompq == 0 {
        let ndb1 = (nd + 1) / 2;
        for i in ndb1..=nd {
            let i1 = i - 1;
            let ic = iwork.g(inode + i1);
            let nl = iwork.g(ndiml + i1);
            let nr = iwork.g(ndimr + i1);
            let nlf = ic - nl;
            let nrf = ic + 1;
            dgemm(b'T', b'N', nl, nrhs, nl, ONE, u.at2(nlf, 1, ldu), ldu, b.at2(nlf, 1, ldb), ldb, ZERO, bx.at2(nlf, 1, ldbx), ldbx);
            dgemm(b'T', b'N', nr, nrhs, nr, ONE, u.at2(nrf, 1, ldu), ldu, b.at2(nrf, 1, ldb), ldb, ZERO, bx.at2(nrf, 1, ldbx), ldbx);
        }
        for i in 1..=nd {
            let ic = iwork.g(inode + i - 1);
            dcopy(nrhs, b.at2(ic, 1, ldb), ldb, bx.at2(ic, 1, ldbx), ldbx);
        }
        let mut j: isize = 1 << nlvl;
        let sqre = 0;
        for lvl in (1..=nlvl).rev() {
            let lvl2 = 2 * lvl - 1;
            let (lf, ll) = if lvl == 1 { (1, 1) } else { let lf = 1 << (lvl - 1); (lf, 2 * lf - 1) };
            for i in lf..=ll {
                let im1 = i - 1;
                let ic = iwork.g(inode + im1);
                let nl = iwork.g(ndiml + im1);
                let nr = iwork.g(ndimr + im1);
                let nlf = ic - nl;
                j -= 1;
                let info = dlals0(icompq, nl, nr, sqre, nrhs, bx.at2(nlf, 1, ldbx), ldbx, b.at2(nlf, 1, ldb), ldb, perm.at2(nlf, lvl, ldgcol), givptr.g(j), givcol.at2(nlf, lvl2, ldgcol), ldgcol, givnum.at2(nlf, lvl2, ldu), ldu, poles.at2(nlf, lvl2, ldu), difl.at2(nlf, lvl, ldu), difr.at2(nlf, lvl2, ldu), z.at2(nlf, lvl, ldu), k.g(j), c.g(j), s.g(j), work);
                if info != 0 { return info; }
            }
        }
        return 0;
    }
    let mut j = 0;
    for lvl in 1..=nlvl {
        let lvl2 = 2 * lvl - 1;
        let (lf, ll) = if lvl == 1 { (1, 1) } else { let lf = 1 << (lvl - 1); (lf, 2 * lf - 1) };
        for i in (lf..=ll).rev() {
            let im1 = i - 1;
            let ic = iwork.g(inode + im1);
            let nl = iwork.g(ndiml + im1);
            let nr = iwork.g(ndimr + im1);
            let nlf = ic - nl;
            let sqre = if i == ll { 0 } else { 1 };
            j += 1;
            let info = dlals0(icompq, nl, nr, sqre, nrhs, b.at2(nlf, 1, ldb), ldb, bx.at2(nlf, 1, ldbx), ldbx, perm.at2(nlf, lvl, ldgcol), givptr.g(j), givcol.at2(nlf, lvl2, ldgcol), ldgcol, givnum.at2(nlf, lvl2, ldu), ldu, poles.at2(nlf, lvl2, ldu), difl.at2(nlf, lvl, ldu), difr.at2(nlf, lvl2, ldu), z.at2(nlf, lvl, ldu), k.g(j), c.g(j), s.g(j), work);
            if info != 0 { return info; }
        }
    }
    let ndb1 = (nd + 1) / 2;
    for i in ndb1..=nd {
        let i1 = i - 1;
        let ic = iwork.g(inode + i1);
        let nl = iwork.g(ndiml + i1);
        let nr = iwork.g(ndimr + i1);
        let nlp1 = nl + 1;
        let nrp1 = if i == nd { nr } else { nr + 1 };
        let nlf = ic - nl;
        let nrf = ic + 1;
        dgemm(b'T', b'N', nlp1, nrhs, nlp1, ONE, vt.at2(nlf, 1, ldu), ldu, b.at2(nlf, 1, ldb), ldb, ZERO, bx.at2(nlf, 1, ldbx), ldbx);
        dgemm(b'T', b'N', nrp1, nrhs, nrp1, ONE, vt.at2(nrf, 1, ldu), ldu, b.at2(nrf, 1, ldb), ldb, ZERO, bx.at2(nrf, 1, ldbx), ldbx);
    }
    0
}

/// DLALS0: applies the singular vector matrices of one merge step. Returns INFO.
pub fn dlals0(icompq: isize, nl: isize, nr: isize, sqre: isize, nrhs: isize, b: A, ldb: isize, bx: A, ldbx: isize, perm: I, givptr: isize, givcol: I, ldgcol: isize, givnum: A, ldgnum: isize, poles: A, difl: A, difr: A, z: A, k: isize, c: f64, s: f64, work: A) -> isize {
    let n = nl + nr + 1;
    let m = n + sqre;
    let nlp1 = nl + 1;
    let pg = |i, j| poles.g2(i, j, ldgnum);
    if icompq == 0 {
        for i in 1..=givptr {
            drot(nrhs, b.at2(givcol.g2(i, 2, ldgcol), 1, ldb), ldb, b.at2(givcol.g2(i, 1, ldgcol), 1, ldb), ldb, givnum.g2(i, 2, ldgnum), givnum.g2(i, 1, ldgnum));
        }
        dcopy(nrhs, b.at2(nlp1, 1, ldb), ldb, bx, ldbx);
        for i in 2..=n { dcopy(nrhs, b.at2(perm.g(i), 1, ldb), ldb, bx.at2(i, 1, ldbx), ldbx); }
        if k == 1 {
            dcopy(nrhs, bx, ldbx, b, ldb);
            if z.g(1) < ZERO { dscal(nrhs, -ONE, b, ldb); }
        } else {
            for j in 1..=k {
                let diflj = difl.g(j);
                let dj = pg(j, 1);
                let dsigj = -pg(j, 2);
                let (mut difrj, mut dsigjp) = (ZERO, ZERO);
                if j < k {
                    difrj = -difr.g2(j, 1, ldgnum);
                    dsigjp = -pg(j + 1, 2);
                }
                if z.g(j) == ZERO || pg(j, 2) == ZERO {
                    work.s(j, ZERO);
                } else {
                    work.s(j, -pg(j, 2) * z.g(j) / diflj / (pg(j, 2) + dj));
                }
                for i in 1..j {
                    if z.g(i) == ZERO || pg(i, 2) == ZERO {
                        work.s(i, ZERO);
                    } else {
                        work.s(i, pg(i, 2) * z.g(i) / (dlamc3(pg(i, 2), dsigj) - diflj) / (pg(i, 2) + dj));
                    }
                }
                for i in j + 1..=k {
                    if z.g(i) == ZERO || pg(i, 2) == ZERO {
                        work.s(i, ZERO);
                    } else {
                        work.s(i, pg(i, 2) * z.g(i) / (dlamc3(pg(i, 2), dsigjp) + difrj) / (pg(i, 2) + dj));
                    }
                }
                work.s(1, -ONE);
                let temp = dnrm2(k, work, 1);
                dgemv(b'T', k, nrhs, ONE, bx, ldbx, work, 1, ZERO, b.at2(j, 1, ldb), ldb);
                dlascl(b'G', 0, 0, temp, ONE, 1, nrhs, b.at2(j, 1, ldb), ldb);
            }
        }
        if k < m.max(n) { dlacpy(b'A', n - k, nrhs, bx.at2(k + 1, 1, ldbx), ldbx, b.at2(k + 1, 1, ldb), ldb); }
    } else {
        if k == 1 {
            dcopy(nrhs, b, ldb, bx, ldbx);
        } else {
            for j in 1..=k {
                let dsigj = pg(j, 2);
                if z.g(j) == ZERO {
                    work.s(j, ZERO);
                } else {
                    work.s(j, -z.g(j) / difl.g(j) / (dsigj + pg(j, 1)) / difr.g2(j, 2, ldgnum));
                }
                for i in 1..j {
                    if z.g(j) == ZERO {
                        work.s(i, ZERO);
                    } else {
                        work.s(i, z.g(j) / (dlamc3(dsigj, -pg(i + 1, 2)) - difr.g2(i, 1, ldgnum)) / (dsigj + pg(i, 1)) / difr.g2(i, 2, ldgnum));
                    }
                }
                for i in j + 1..=k {
                    if z.g(j) == ZERO {
                        work.s(i, ZERO);
                    } else {
                        work.s(i, z.g(j) / (dlamc3(dsigj, -pg(i, 2)) - difl.g(i)) / (dsigj + pg(i, 1)) / difr.g2(i, 2, ldgnum));
                    }
                }
                dgemv(b'T', k, nrhs, ONE, b, ldb, work, 1, ZERO, bx.at2(j, 1, ldbx), ldbx);
            }
        }
        if sqre == 1 {
            dcopy(nrhs, b.at2(m, 1, ldb), ldb, bx.at2(m, 1, ldbx), ldbx);
            drot(nrhs, bx, ldbx, bx.at2(m, 1, ldbx), ldbx, c, s);
        }
        if k < m.max(n) { dlacpy(b'A', n - k, nrhs, b.at2(k + 1, 1, ldb), ldb, bx.at2(k + 1, 1, ldbx), ldbx); }
        dcopy(nrhs, bx, ldbx, b.at2(nlp1, 1, ldb), ldb);
        if sqre == 1 { dcopy(nrhs, bx.at2(m, 1, ldbx), ldbx, b.at2(m, 1, ldb), ldb); }
        for i in 2..=n { dcopy(nrhs, bx.at2(i, 1, ldbx), ldbx, b.at2(perm.g(i), 1, ldb), ldb); }
        for i in (1..=givptr).rev() {
            drot(nrhs, b.at2(givcol.g2(i, 2, ldgcol), 1, ldb), ldb, b.at2(givcol.g2(i, 1, ldgcol), 1, ldb), ldb, givnum.g2(i, 2, ldgnum), -givnum.g2(i, 1, ldgnum));
        }
    }
    0
}
