// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The singular values of a bidiagonal matrix as LAPACK 3.11.0 computes them, line for line:
//! DLAS2, DLASV2, DLASR (pivot 'V'), DBDSQR (implicit zero-shift QR with vectors, dqds without),
//! DLASQ1 to DLASQ6 (dqds), DLASDQ, DBDSDC (COMPQ = 'N') and DGESDD (JOBZ = 'N').
use super::auxil::*;
use super::blas::*;
use super::f::{dlamch, fmax, fmin, sign, A, ONE, TWO, ZERO, HALF};
use fast_libm::Glibc;

/// DLAS2: the singular values (min, max) of [[f, g], [0, h]].
pub fn dlas2(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let fhmn = fmin(fa, ha);
    let fhmx = fmax(fa, ha);
    let (ssmin, ssmax);
    if fhmn == ZERO {
        ssmin = ZERO;
        if fhmx == ZERO {
            ssmax = ga;
        } else {
            let q = fmin(fhmx, ga) / fmax(fhmx, ga);
            ssmax = fmax(fhmx, ga) * (ONE + q * q).sqrt();
        }
    } else if ga < fhmx {
        let as_ = ONE + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let q = ga / fhmx;
        let au = q * q;
        let c = TWO / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        ssmin = fhmn * c;
        ssmax = fhmx / c;
    } else {
        let au = fhmx / ga;
        if au == ZERO {
            ssmin = (fhmn * fhmx) / ga;
            ssmax = ga;
        } else {
            let as_ = ONE + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let p = as_ * au;
            let q = at * au;
            let c = ONE / ((ONE + p * p).sqrt() + (ONE + q * q).sqrt());
            let s = (fhmn * c) * au;
            ssmin = s + s;
            ssmax = ga / (c + c);
        }
    }
    (ssmin, ssmax)
}

/// DLASV2: the SVD of [[f, g], [0, h]]. Returns (ssmin, ssmax, snr, csr, snl, csl).
pub fn dlasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, clt, crt, slt, srt);
    if ga == ZERO {
        ssmin = ha;
        ssmax = fa;
        clt = ONE; crt = ONE; slt = ZERO; srt = ZERO;
    } else {
        let mut gasmal = true;
        let (mut c1, mut c2, mut c3, mut c4) = (ZERO, ZERO, ZERO, ZERO);
        ssmin = ZERO; ssmax = ZERO;
        if ga > fa {
            pmax = 2;
            if (fa / ga) < dlamch(b'E') {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > ONE { fa / (ga / ha) } else { (fa / ga) * ha };
                c1 = ONE;
                c3 = ht / gt;
                c4 = ONE;
                c2 = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { ONE } else { d / fa };
            let m = gt / ft;
            let mut t = TWO - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == ZERO { m.abs() } else { (l * l + mm).sqrt() };
            let a = HALF * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == ZERO {
                if l == ZERO { t = sign(TWO, ft) * sign(ONE, gt); } else { t = gt / sign(d, ft) + m / t; }
            } else {
                t = (m / (s + t) + m / (r + l)) * (ONE + a);
            }
            l = (t * t + 4.0).sqrt();
            c2 = TWO / l;
            c4 = t / l;
            c1 = (c2 + c4 * m) / a;
            c3 = (ht / ft) * c4 / a;
        }
        clt = c1; crt = c2; slt = c3; srt = c4;
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(ONE, csr) * sign(ONE, csl) * sign(ONE, f),
        2 => sign(ONE, snr) * sign(ONE, csl) * sign(ONE, g),
        _ => sign(ONE, snr) * sign(ONE, snl) * sign(ONE, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(ONE, f) * sign(ONE, h));
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// DLASR with PIVOT = 'V': applies the sequence of plane rotations (c, s) to A from the left
/// ('L') or the right ('R'), forward ('F') or backward ('B').
pub fn dlasr(side: u8, pivot: u8, direct: u8, m: isize, n: isize, c: A, s: A, a: A, lda: isize) {
    assert_eq!(pivot, b'V', "dlasr: only PIVOT = 'V' is ported");
    if m == 0 || n == 0 { return; }
    if side == b'L' {
        let js: Vec<isize> = if direct == b'F' { (1..m).collect() } else { (1..m).rev().collect() };
        for j in js {
            let ctemp = c.g(j);
            let stemp = s.g(j);
            if ctemp != ONE || stemp != ZERO {
                for i in 1..=n {
                    let temp = a.g2(j + 1, i, lda);
                    a.s2(j + 1, i, lda, ctemp * temp - stemp * a.g2(j, i, lda));
                    a.s2(j, i, lda, stemp * temp + ctemp * a.g2(j, i, lda));
                }
            }
        }
    } else {
        let js: Vec<isize> = if direct == b'F' { (1..n).collect() } else { (1..n).rev().collect() };
        for j in js {
            let ctemp = c.g(j);
            let stemp = s.g(j);
            if ctemp != ONE || stemp != ZERO {
                for i in 1..=m {
                    let temp = a.g2(i, j + 1, lda);
                    a.s2(i, j + 1, lda, ctemp * temp - stemp * a.g2(i, j, lda));
                    a.s2(i, j, lda, stemp * temp + ctemp * a.g2(i, j, lda));
                }
            }
        }
    }
}

/// DBDSQR: the SVD of an n x n bidiagonal matrix, B = Q S P'; VT := P' VT, U := U Q,
/// C := Q' C. Without vectors it calls the dqds algorithm (DLASQ1). Returns INFO.
pub fn dbdsqr(uplo: u8, n: isize, ncvt: isize, nru: isize, ncc: isize, d: A, e: A, vt: A, ldvt: isize, u: A, ldu: isize, c: A, ldc: isize, work: A) -> isize {
    const MAXITR: isize = 6;
    const HNDRTH: f64 = 0.01;
    const TEN: f64 = 10.0;
    const HNDRD: f64 = 100.0;
    const MEIGTH: f64 = -0.125;
    let lower = uplo == b'L';
    if n == 0 { return 0; }
    let mut info = 0;
    'main: {
        if n == 1 { break 'main; }
        let rotate = ncvt > 0 || nru > 0 || ncc > 0;
        if !rotate {
            info = dlasq1(n, d, e, work);
            if info != 2 { return info; }
            info = 0;
        }
        let nm1 = n - 1;
        let nm12 = nm1 + nm1;
        let nm13 = nm12 + nm1;
        let mut idir = 0;
        let eps = dlamch(b'E');
        let unfl = dlamch(b'S');
        if lower {
            for i in 1..n {
                let (cs, sn, r) = dlartg(d.g(i), e.g(i));
                d.s(i, r);
                e.s(i, sn * d.g(i + 1));
                d.s(i + 1, cs * d.g(i + 1));
                work.s(i, cs);
                work.s(nm1 + i, sn);
            }
            if nru > 0 { dlasr(b'R', b'V', b'F', nru, n, work, work.at(n), u, ldu); }
            if ncc > 0 { dlasr(b'L', b'V', b'F', n, ncc, work, work.at(n), c, ldc); }
        }
        let tolmul = fmax(TEN, fmin(HNDRD, eps.glibc_powf(MEIGTH)));
        let tol = tolmul * eps;
        let mut smax = ZERO;
        for i in 1..=n { smax = fmax(smax, d.g(i).abs()); }
        for i in 1..n { smax = fmax(smax, e.g(i).abs()); }
        let mut sminl = ZERO;
        let thresh;
        let nf = n as f64;
        if tol >= ZERO {
            let mut sminoa = d.g(1).abs();
            if sminoa != ZERO {
                let mut mu = sminoa;
                for i in 2..=n {
                    mu = d.g(i).abs() * (mu / (mu + e.g(i - 1).abs()));
                    sminoa = fmin(sminoa, mu);
                    if sminoa == ZERO { break; }
                }
            }
            sminoa /= nf.sqrt();
            thresh = fmax(tol * sminoa, (MAXITR as f64) * (nf * (nf * unfl)));
        } else {
            thresh = fmax(tol.abs() * smax, (MAXITR as f64) * (nf * (nf * unfl)));
        }
        let maxitdivn = MAXITR * n;
        let mut iterdivn = 0;
        let mut iter: isize = -1;
        let mut oldll: isize = -1;
        let mut oldm: isize = -1;
        let mut m = n;
        // label 60
        loop {
            if m <= 1 { break 'main; }
            if iter >= n {
                iter -= n;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    // label 200: no convergence
                    info = 0;
                    for i in 1..n { if e.g(i) != ZERO { info += 1; } }
                    return info;
                }
            }
            if tol < ZERO && d.g(m).abs() <= thresh { d.s(m, ZERO); }
            smax = d.g(m).abs();
            let mut ll: isize = 0;
            let mut split = false;
            for lll in 1..m {
                ll = m - lll;
                let abss = d.g(ll).abs();
                let abse = e.g(ll).abs();
                if tol < ZERO && abss <= thresh { d.s(ll, ZERO); }
                if abse <= thresh { split = true; break; }
                smax = fmax(fmax(smax, abss), abse);
            }
            if split {
                e.s(ll, ZERO);
                if ll == m - 1 { m -= 1; continue; }
            } else {
                ll = 0;
            }
            ll += 1;
            if ll == m - 1 {
                let (sigmn, sigmx, sinr, cosr, sinl, cosl) = dlasv2(d.g(m - 1), e.g(m - 1), d.g(m));
                d.s(m - 1, sigmx);
                e.s(m - 1, ZERO);
                d.s(m, sigmn);
                if ncvt > 0 { drot(ncvt, vt.at2(m - 1, 1, ldvt), ldvt, vt.at2(m, 1, ldvt), ldvt, cosr, sinr); }
                if nru > 0 { drot(nru, u.at2(1, m - 1, ldu), 1, u.at2(1, m, ldu), 1, cosl, sinl); }
                if ncc > 0 { drot(ncc, c.at2(m - 1, 1, ldc), ldc, c.at2(m, 1, ldc), ldc, cosl, sinl); }
                m -= 2;
                continue;
            }
            if ll > oldm || m < oldll {
                idir = if d.g(ll).abs() >= d.g(m).abs() { 1 } else { 2 };
            }
            if idir == 1 {
                if e.g(m - 1).abs() <= tol.abs() * d.g(m).abs() || (tol < ZERO && e.g(m - 1).abs() <= thresh) {
                    e.s(m - 1, ZERO);
                    continue;
                }
                if tol >= ZERO {
                    let mut mu = d.g(ll).abs();
                    sminl = mu;
                    let mut conv = false;
                    for lll in ll..m {
                        if e.g(lll).abs() <= tol * mu { e.s(lll, ZERO); conv = true; break; }
                        mu = d.g(lll + 1).abs() * (mu / (mu + e.g(lll).abs()));
                        sminl = fmin(sminl, mu);
                    }
                    if conv { continue; }
                }
            } else {
                if e.g(ll).abs() <= tol.abs() * d.g(ll).abs() || (tol < ZERO && e.g(ll).abs() <= thresh) {
                    e.s(ll, ZERO);
                    continue;
                }
                if tol >= ZERO {
                    let mut mu = d.g(m).abs();
                    sminl = mu;
                    let mut conv = false;
                    for lll in (ll..m).rev() {
                        if e.g(lll).abs() <= tol * mu { e.s(lll, ZERO); conv = true; break; }
                        mu = d.g(lll).abs() * (mu / (mu + e.g(lll).abs()));
                        sminl = fmin(sminl, mu);
                    }
                    if conv { continue; }
                }
            }
            oldll = ll;
            oldm = m;
            let mut shift;
            if tol >= ZERO && nf * tol * (sminl / smax) <= fmax(eps, HNDRTH * tol) {
                shift = ZERO;
            } else {
                let sll;
                let r;
                if idir == 1 {
                    sll = d.g(ll).abs();
                    (shift, r) = dlas2(d.g(m - 1), e.g(m - 1), d.g(m));
                } else {
                    sll = d.g(m).abs();
                    (shift, r) = dlas2(d.g(ll), e.g(ll), d.g(ll + 1));
                }
                let _ = r;
                if sll > ZERO {
                    let q = shift / sll;
                    if q * q < eps { shift = ZERO; }
                }
            }
            iter = iter + m - ll;
            if shift == ZERO {
                if idir == 1 {
                    let mut cs = ONE;
                    let mut oldcs = ONE;
                    let mut oldsn = ZERO;
                    for i in ll..m {
                        let (c1, sn, r) = dlartg(d.g(i) * cs, e.g(i));
                        cs = c1;
                        if i > ll { e.s(i - 1, oldsn * r); }
                        let (oc, os, di) = dlartg(oldcs * r, d.g(i + 1) * sn);
                        oldcs = oc; oldsn = os; d.s(i, di);
                        work.s(i - ll + 1, cs);
                        work.s(i - ll + 1 + nm1, sn);
                        work.s(i - ll + 1 + nm12, oldcs);
                        work.s(i - ll + 1 + nm13, oldsn);
                    }
                    let h = d.g(m) * cs;
                    d.s(m, h * oldcs);
                    e.s(m - 1, h * oldsn);
                    if ncvt > 0 { dlasr(b'L', b'V', b'F', m - ll + 1, ncvt, work, work.at(n), vt.at2(ll, 1, ldvt), ldvt); }
                    if nru > 0 { dlasr(b'R', b'V', b'F', nru, m - ll + 1, work.at(nm12 + 1), work.at(nm13 + 1), u.at2(1, ll, ldu), ldu); }
                    if ncc > 0 { dlasr(b'L', b'V', b'F', m - ll + 1, ncc, work.at(nm12 + 1), work.at(nm13 + 1), c.at2(ll, 1, ldc), ldc); }
                    if e.g(m - 1).abs() <= thresh { e.s(m - 1, ZERO); }
                } else {
                    let mut cs = ONE;
                    let mut oldcs = ONE;
                    let mut oldsn = ZERO;
                    for i in (ll + 1..=m).rev() {
                        let (c1, sn, r) = dlartg(d.g(i) * cs, e.g(i - 1));
                        cs = c1;
                        if i < m { e.s(i, oldsn * r); }
                        let (oc, os, di) = dlartg(oldcs * r, d.g(i - 1) * sn);
                        oldcs = oc; oldsn = os; d.s(i, di);
                        work.s(i - ll, cs);
                        work.s(i - ll + nm1, -sn);
                        work.s(i - ll + nm12, oldcs);
                        work.s(i - ll + nm13, -oldsn);
                    }
                    let h = d.g(ll) * cs;
                    d.s(ll, h * oldcs);
                    e.s(ll, h * oldsn);
                    if ncvt > 0 { dlasr(b'L', b'V', b'B', m - ll + 1, ncvt, work.at(nm12 + 1), work.at(nm13 + 1), vt.at2(ll, 1, ldvt), ldvt); }
                    if nru > 0 { dlasr(b'R', b'V', b'B', nru, m - ll + 1, work, work.at(n), u.at2(1, ll, ldu), ldu); }
                    if ncc > 0 { dlasr(b'L', b'V', b'B', m - ll + 1, ncc, work, work.at(n), c.at2(ll, 1, ldc), ldc); }
                    if e.g(ll).abs() <= thresh { e.s(ll, ZERO); }
                }
            } else if idir == 1 {
                let mut f = (d.g(ll).abs() - shift) * (sign(ONE, d.g(ll)) + shift / d.g(ll));
                let mut g = e.g(ll);
                for i in ll..m {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i > ll { e.s(i - 1, r); }
                    f = cosr * d.g(i) + sinr * e.g(i);
                    e.s(i, cosr * e.g(i) - sinr * d.g(i));
                    g = sinr * d.g(i + 1);
                    d.s(i + 1, cosr * d.g(i + 1));
                    let (cosl, sinl, r) = dlartg(f, g);
                    d.s(i, r);
                    f = cosl * e.g(i) + sinl * d.g(i + 1);
                    d.s(i + 1, cosl * d.g(i + 1) - sinl * e.g(i));
                    if i < m - 1 {
                        g = sinl * e.g(i + 1);
                        e.s(i + 1, cosl * e.g(i + 1));
                    }
                    work.s(i - ll + 1, cosr);
                    work.s(i - ll + 1 + nm1, sinr);
                    work.s(i - ll + 1 + nm12, cosl);
                    work.s(i - ll + 1 + nm13, sinl);
                }
                e.s(m - 1, f);
                if ncvt > 0 { dlasr(b'L', b'V', b'F', m - ll + 1, ncvt, work, work.at(n), vt.at2(ll, 1, ldvt), ldvt); }
                if nru > 0 { dlasr(b'R', b'V', b'F', nru, m - ll + 1, work.at(nm12 + 1), work.at(nm13 + 1), u.at2(1, ll, ldu), ldu); }
                if ncc > 0 { dlasr(b'L', b'V', b'F', m - ll + 1, ncc, work.at(nm12 + 1), work.at(nm13 + 1), c.at2(ll, 1, ldc), ldc); }
                if e.g(m - 1).abs() <= thresh { e.s(m - 1, ZERO); }
            } else {
                let mut f = (d.g(m).abs() - shift) * (sign(ONE, d.g(m)) + shift / d.g(m));
                let mut g = e.g(m - 1);
                for i in (ll + 1..=m).rev() {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i < m { e.s(i, r); }
                    f = cosr * d.g(i) + sinr * e.g(i - 1);
                    e.s(i - 1, cosr * e.g(i - 1) - sinr * d.g(i));
                    g = sinr * d.g(i - 1);
                    d.s(i - 1, cosr * d.g(i - 1));
                    let (cosl, sinl, r) = dlartg(f, g);
                    d.s(i, r);
                    f = cosl * e.g(i - 1) + sinl * d.g(i - 1);
                    d.s(i - 1, cosl * d.g(i - 1) - sinl * e.g(i - 1));
                    if i > ll + 1 {
                        g = sinl * e.g(i - 2);
                        e.s(i - 2, cosl * e.g(i - 2));
                    }
                    work.s(i - ll, cosr);
                    work.s(i - ll + nm1, -sinr);
                    work.s(i - ll + nm12, cosl);
                    work.s(i - ll + nm13, -sinl);
                }
                e.s(ll, f);
                if e.g(ll).abs() <= thresh { e.s(ll, ZERO); }
                if ncvt > 0 { dlasr(b'L', b'V', b'B', m - ll + 1, ncvt, work.at(nm12 + 1), work.at(nm13 + 1), vt.at2(ll, 1, ldvt), ldvt); }
                if nru > 0 { dlasr(b'R', b'V', b'B', nru, m - ll + 1, work, work.at(n), u.at2(1, ll, ldu), ldu); }
                if ncc > 0 { dlasr(b'L', b'V', b'B', m - ll + 1, ncc, work, work.at(n), c.at2(ll, 1, ldc), ldc); }
            }
        }
    }
    // label 160: make the singular values positive, sort them into decreasing order
    for i in 1..=n {
        if d.g(i) < ZERO {
            d.s(i, -d.g(i));
            if ncvt > 0 { dscal(ncvt, -ONE, vt.at2(i, 1, ldvt), ldvt); }
        }
    }
    for i in 1..n {
        let mut isub = 1;
        let mut smin = d.g(1);
        for j in 2..=n + 1 - i {
            if d.g(j) <= smin { isub = j; smin = d.g(j); }
        }
        if isub != n + 1 - i {
            d.s(isub, d.g(n + 1 - i));
            d.s(n + 1 - i, smin);
            if ncvt > 0 { dswap(ncvt, vt.at2(isub, 1, ldvt), ldvt, vt.at2(n + 1 - i, 1, ldvt), ldvt); }
            if nru > 0 { dswap(nru, u.at2(1, isub, ldu), 1, u.at2(1, n + 1 - i, ldu), 1); }
            if ncc > 0 { dswap(ncc, c.at2(isub, 1, ldc), ldc, c.at2(n + 1 - i, 1, ldc), ldc); }
        }
    }
    info
}

/// DLASQ1: the singular values of a bidiagonal matrix by dqds. Returns INFO.
pub fn dlasq1(n: isize, d: A, e: A, work: A) -> isize {
    if n <= 0 { return 0; }
    if n == 1 { d.s(1, d.g(1).abs()); return 0; }
    if n == 2 {
        let (sigmn, sigmx) = dlas2(d.g(1), e.g(1), d.g(2));
        d.s(1, sigmx);
        d.s(2, sigmn);
        return 0;
    }
    let mut sigmx = ZERO;
    for i in 1..n {
        d.s(i, d.g(i).abs());
        sigmx = fmax(sigmx, e.g(i).abs());
    }
    d.s(n, d.g(n).abs());
    if sigmx == ZERO { dlasrt(b'D', n, d); return 0; }
    for i in 1..=n { sigmx = fmax(sigmx, d.g(i)); }
    let eps = dlamch(b'P');
    let safmin = dlamch(b'S');
    let scale = (eps / safmin).sqrt();
    dcopy(n, d, 1, work, 2);
    dcopy(n - 1, e, 1, work.at(2), 2);
    dlascl(b'G', 0, 0, sigmx, scale, 2 * n - 1, 1, work, 2 * n - 1);
    for i in 1..=2 * n - 1 { let w = work.g(i); work.s(i, w * w); }
    work.s(2 * n, ZERO);
    let info = dlasq2(n, work);
    if info == 0 {
        for i in 1..=n { d.s(i, work.g(i).sqrt()); }
        dlascl(b'G', 0, 0, scale, sigmx, n, 1, d, n);
    } else if info == 2 {
        for i in 1..=n {
            d.s(i, work.g(2 * i - 1).sqrt());
            e.s(i, work.g(2 * i).sqrt());
        }
        dlascl(b'G', 0, 0, scale, sigmx, n, 1, d, n);
        dlascl(b'G', 0, 0, scale, sigmx, n, 1, e, n);
    }
    info
}

/// The state that DLASQ2 passes to DLASQ3 and on to DLASQ4.
struct Dqds { dmin: f64, sigma: f64, desig: f64, qmax: f64, nfail: isize, iter: isize, ndiv: isize, ttype: isize, dmin1: f64, dmin2: f64, dn: f64, dn1: f64, dn2: f64, g: f64, tau: f64 }

/// DLASQ2: the eigenvalues of the positive definite tridiagonal matrix of the qd array z
/// (length 4n). Returns INFO.
pub fn dlasq2(n: isize, z: A) -> isize {
    const CBIAS: f64 = 1.50;
    const HUNDRD: f64 = 100.0;
    const FOUR: f64 = 4.0;
    let eps = dlamch(b'P');
    let safmin = dlamch(b'S');
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;
    if n < 0 { return -1; }
    if n == 0 { return 0; }
    if n == 1 {
        if z.g(1) < ZERO { return -201; }
        return 0;
    }
    if n == 2 {
        if z.g(1) < ZERO { return -201; } else if z.g(2) < ZERO { return -202; } else if z.g(3) < ZERO { return -203; }
        else if z.g(3) > z.g(1) { let d = z.g(3); z.s(3, z.g(1)); z.s(1, d); }
        z.s(5, z.g(1) + z.g(2) + z.g(3));
        if z.g(2) > z.g(3) * tol2 {
            let t = HALF * ((z.g(1) - z.g(3)) + z.g(2));
            let mut s = z.g(3) * (z.g(2) / t);
            if s <= t {
                s = z.g(3) * (z.g(2) / (t * (ONE + (ONE + s / t).sqrt())));
            } else {
                s = z.g(3) * (z.g(2) / (t + t.sqrt() * (t + s).sqrt()));
            }
            let t = z.g(1) + (s + z.g(2));
            z.s(3, z.g(3) * (z.g(1) / t));
            z.s(1, t);
        }
        z.s(2, z.g(3));
        z.s(6, z.g(2) + z.g(1));
        return 0;
    }
    z.s(2 * n, ZERO);
    let mut emin = z.g(2);
    let mut qmax = ZERO;
    let mut zmax = ZERO;
    let mut d = ZERO;
    let mut e = ZERO;
    let mut k = 1;
    while k <= 2 * (n - 1) {
        if z.g(k) < ZERO { return -(200 + k); } else if z.g(k + 1) < ZERO { return -(200 + k + 1); }
        d += z.g(k);
        e += z.g(k + 1);
        qmax = fmax(qmax, z.g(k));
        emin = fmin(emin, z.g(k + 1));
        zmax = fmax(fmax(qmax, zmax), z.g(k + 1));
        k += 2;
    }
    if z.g(2 * n - 1) < ZERO { return -(200 + 2 * n - 1); }
    d += z.g(2 * n - 1);
    qmax = fmax(qmax, z.g(2 * n - 1));
    let _ = fmax(qmax, zmax);
    if e == ZERO {
        for k in 2..=n { z.s(k, z.g(2 * k - 1)); }
        dlasrt(b'D', n, z);
        z.s(2 * n - 1, d);
        return 0;
    }
    let trace = d + e;
    if trace == ZERO { z.s(2 * n - 1, ZERO); return 0; }
    let ieee = true; // ILAENV(10, 'DLASQ2', ...) = 1 on IEEE hardware
    let mut k = 2 * n;
    while k >= 2 {
        z.s(2 * k, ZERO);
        z.s(2 * k - 1, z.g(k));
        z.s(2 * k - 2, ZERO);
        z.s(2 * k - 3, z.g(k - 1));
        k -= 2;
    }
    let mut i0 = 1;
    let mut n0 = n;
    if CBIAS * z.g(4 * i0 - 3) < z.g(4 * n0 - 3) {
        let ipn4 = 4 * (i0 + n0);
        let mut i4 = 4 * i0;
        while i4 <= 2 * (i0 + n0 - 1) {
            let temp = z.g(i4 - 3); z.s(i4 - 3, z.g(ipn4 - i4 - 3)); z.s(ipn4 - i4 - 3, temp);
            let temp = z.g(i4 - 1); z.s(i4 - 1, z.g(ipn4 - i4 - 5)); z.s(ipn4 - i4 - 5, temp);
            i4 += 4;
        }
    }
    let mut pp = 0;
    for _k in 1..=2 {
        let mut d = z.g(4 * n0 + pp - 3);
        let mut i4 = 4 * (n0 - 1) + pp;
        while i4 >= 4 * i0 + pp {
            if z.g(i4 - 1) <= tol2 * d {
                z.s(i4 - 1, -ZERO);
                d = z.g(i4 - 3);
            } else {
                d = z.g(i4 - 3) * (d / (d + z.g(i4 - 1)));
            }
            i4 -= 4;
        }
        emin = z.g(4 * i0 + pp + 1);
        d = z.g(4 * i0 + pp - 3);
        let mut i4 = 4 * i0 + pp;
        while i4 <= 4 * (n0 - 1) + pp {
            z.s(i4 - 2 * pp - 2, d + z.g(i4 - 1));
            if z.g(i4 - 1) <= tol2 * d {
                z.s(i4 - 1, -ZERO);
                z.s(i4 - 2 * pp - 2, d);
                z.s(i4 - 2 * pp, ZERO);
                d = z.g(i4 + 1);
            } else if safmin * z.g(i4 + 1) < z.g(i4 - 2 * pp - 2) && safmin * z.g(i4 - 2 * pp - 2) < z.g(i4 + 1) {
                let temp = z.g(i4 + 1) / z.g(i4 - 2 * pp - 2);
                z.s(i4 - 2 * pp, z.g(i4 - 1) * temp);
                d *= temp;
            } else {
                z.s(i4 - 2 * pp, z.g(i4 + 1) * (z.g(i4 - 1) / z.g(i4 - 2 * pp - 2)));
                d = z.g(i4 + 1) * (d / z.g(i4 - 2 * pp - 2));
            }
            emin = fmin(emin, z.g(i4 - 2 * pp));
            i4 += 4;
        }
        z.s(4 * n0 - pp - 2, d);
        qmax = z.g(4 * i0 - pp - 2);
        let mut i4 = 4 * i0 - pp + 2;
        while i4 <= 4 * n0 - pp - 2 { qmax = fmax(qmax, z.g(i4)); i4 += 4; }
        pp = 1 - pp;
    }
    let mut st = Dqds { dmin: ZERO, sigma: ZERO, desig: ZERO, qmax, nfail: 0, iter: 2, ndiv: 2 * (n0 - i0), ttype: 0, dmin1: ZERO, dmin2: ZERO, dn: ZERO, dn1: ZERO, dn2: ZERO, g: ZERO, tau: ZERO };
    let mut converged = false;
    'outer: for _iwhila in 1..=n + 1 {
        if n0 < 1 { converged = true; break 'outer; }
        st.desig = ZERO;
        st.sigma = if n0 == n { ZERO } else { -z.g(4 * n0 - 1) };
        if st.sigma < ZERO { return 1; }
        let mut emax = ZERO;
        emin = if n0 > i0 { z.g(4 * n0 - 5).abs() } else { ZERO };
        let mut qmin = z.g(4 * n0 - 3);
        st.qmax = qmin;
        let mut i4 = 4 * n0;
        let mut found = false;
        while i4 >= 8 {
            if z.g(i4 - 5) <= ZERO { found = true; break; }
            if qmin >= FOUR * emax {
                qmin = fmin(qmin, z.g(i4 - 3));
                emax = fmax(emax, z.g(i4 - 5));
            }
            st.qmax = fmax(st.qmax, z.g(i4 - 7) + z.g(i4 - 5));
            emin = fmin(emin, z.g(i4 - 5));
            i4 -= 4;
        }
        if !found { i4 = 4; }
        i0 = i4 / 4;
        pp = 0;
        if n0 - i0 > 1 {
            let mut dee = z.g(4 * i0 - 3);
            let mut deemin = dee;
            let mut kmin = i0;
            let mut i4 = 4 * i0 + 1;
            while i4 <= 4 * n0 - 3 {
                dee = z.g(i4) * (dee / (dee + z.g(i4 - 2)));
                if dee <= deemin { deemin = dee; kmin = (i4 + 3) / 4; }
                i4 += 4;
            }
            if (kmin - i0) * 2 < n0 - kmin && deemin <= HALF * z.g(4 * n0 - 3) {
                let ipn4 = 4 * (i0 + n0);
                pp = 2;
                let mut i4 = 4 * i0;
                while i4 <= 2 * (i0 + n0 - 1) {
                    let t = z.g(i4 - 3); z.s(i4 - 3, z.g(ipn4 - i4 - 3)); z.s(ipn4 - i4 - 3, t);
                    let t = z.g(i4 - 2); z.s(i4 - 2, z.g(ipn4 - i4 - 2)); z.s(ipn4 - i4 - 2, t);
                    let t = z.g(i4 - 1); z.s(i4 - 1, z.g(ipn4 - i4 - 5)); z.s(ipn4 - i4 - 5, t);
                    let t = z.g(i4); z.s(i4, z.g(ipn4 - i4 - 4)); z.s(ipn4 - i4 - 4, t);
                    i4 += 4;
                }
            }
        }
        st.dmin = -fmax(ZERO, qmin - TWO * qmin.sqrt() * emax.sqrt());
        let nbig = 100 * (n0 - i0 + 1);
        let mut done = false;
        for _iwhilb in 1..=nbig {
            if i0 > n0 { done = true; break; }
            dlasq3(i0, &mut n0, z, &mut pp, &mut st, ieee);
            pp = 1 - pp;
            if pp == 0 && n0 - i0 >= 3 && (z.g(4 * n0) <= tol2 * st.qmax || z.g(4 * n0 - 1) <= tol2 * st.sigma) {
                let mut splt = i0 - 1;
                st.qmax = z.g(4 * i0 - 3);
                emin = z.g(4 * i0 - 1);
                let mut oldemn = z.g(4 * i0);
                let mut i4 = 4 * i0;
                while i4 <= 4 * (n0 - 3) {
                    if z.g(i4) <= tol2 * z.g(i4 - 3) || z.g(i4 - 1) <= tol2 * st.sigma {
                        z.s(i4 - 1, -st.sigma);
                        splt = i4 / 4;
                        st.qmax = ZERO;
                        emin = z.g(i4 + 3);
                        oldemn = z.g(i4 + 4);
                    } else {
                        st.qmax = fmax(st.qmax, z.g(i4 + 1));
                        emin = fmin(emin, z.g(i4 - 1));
                        oldemn = fmin(oldemn, z.g(i4));
                    }
                    i4 += 4;
                }
                z.s(4 * n0 - 1, emin);
                z.s(4 * n0, oldemn);
                i0 = splt + 1;
            }
        }
        if done { continue; }
        // no convergence in the inner loop: INFO = 2, with the shifts restored
        let mut i1 = i0;
        let mut n1;
        loop {
            let mut tempq = z.g(4 * i0 - 3);
            z.s(4 * i0 - 3, z.g(4 * i0 - 3) + st.sigma);
            for k in i0 + 1..=n0 {
                let tempe = z.g(4 * k - 5);
                z.s(4 * k - 5, z.g(4 * k - 5) * (tempq / z.g(4 * k - 7)));
                tempq = z.g(4 * k - 3);
                z.s(4 * k - 3, z.g(4 * k - 3) + st.sigma + tempe - z.g(4 * k - 5));
            }
            if i1 > 1 {
                n1 = i1 - 1;
                while i1 >= 2 && z.g(4 * i1 - 5) >= ZERO { i1 -= 1; }
                st.sigma = -z.g(4 * n1 - 1);
            } else {
                break;
            }
        }
        for k in 1..=n {
            z.s(2 * k - 1, z.g(4 * k - 3));
            if k < n0 { z.s(2 * k, z.g(4 * k - 1)); } else { z.s(2 * k, ZERO); }
        }
        return 2;
    }
    if !converged { return 3; }
    for k in 2..=n { z.s(k, z.g(4 * k - 3)); }
    dlasrt(b'D', n, z);
    let mut e = ZERO;
    for k in (1..=n).rev() { e += z.g(k); }
    z.s(2 * n + 1, trace);
    z.s(2 * n + 2, e);
    z.s(2 * n + 3, st.iter as f64);
    z.s(2 * n + 4, (st.ndiv as f64) / ((n * n) as f64));
    z.s(2 * n + 5, HUNDRD * (st.nfail as f64) / (st.iter as f64));
    0
}

/// DLASQ3: checks for deflation, computes a shift and does one dqds transform.
fn dlasq3(i0: isize, n0: &mut isize, z: A, pp: &mut isize, st: &mut Dqds, ieee: bool) {
    const CBIAS: f64 = 1.50;
    const QURTR: f64 = 0.250;
    const HUNDRD: f64 = 100.0;
    let n0in = *n0;
    let eps = dlamch(b'P');
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;
    // label 10: deflation
    loop {
        if *n0 < i0 { return; }
        let nn;
        let mut take_one = *n0 == i0;
        let mut take_two = false;
        if !take_one {
            nn = 4 * *n0 + *pp;
            if *n0 == i0 + 1 {
                take_two = true;
            } else if z.g(nn - 5) > tol2 * (st.sigma + z.g(nn - 3)) && z.g(nn - 2 * *pp - 4) > tol2 * z.g(nn - 7) {
                // label 30
                if z.g(nn - 9) > tol2 * st.sigma && z.g(nn - 2 * *pp - 8) > tol2 * z.g(nn - 11) {
                    break; // label 50
                }
                take_two = true;
            } else {
                take_one = true;
            }
        } else {
            nn = 0;
        }
        if take_one {
            z.s(4 * *n0 - 3, z.g(4 * *n0 + *pp - 3) + st.sigma);
            *n0 -= 1;
            continue;
        }
        if take_two {
            if z.g(nn - 3) > z.g(nn - 7) {
                let s = z.g(nn - 3); z.s(nn - 3, z.g(nn - 7)); z.s(nn - 7, s);
            }
            let t = HALF * ((z.g(nn - 7) - z.g(nn - 3)) + z.g(nn - 5));
            if z.g(nn - 5) > z.g(nn - 3) * tol2 && t != ZERO {
                let mut s = z.g(nn - 3) * (z.g(nn - 5) / t);
                if s <= t {
                    s = z.g(nn - 3) * (z.g(nn - 5) / (t * (ONE + (ONE + s / t).sqrt())));
                } else {
                    s = z.g(nn - 3) * (z.g(nn - 5) / (t + t.sqrt() * (t + s).sqrt()));
                }
                let t = z.g(nn - 7) + (s + z.g(nn - 5));
                z.s(nn - 3, z.g(nn - 3) * (z.g(nn - 7) / t));
                z.s(nn - 7, t);
            }
            z.s(4 * *n0 - 7, z.g(nn - 7) + st.sigma);
            z.s(4 * *n0 - 3, z.g(nn - 3) + st.sigma);
            *n0 -= 2;
            continue;
        }
    }
    // label 50
    if *pp == 2 { *pp = 0; }
    let n0v = *n0;
    let ppv = *pp;
    if st.dmin <= ZERO || n0v < n0in {
        if CBIAS * z.g(4 * i0 + ppv - 3) < z.g(4 * n0v + ppv - 3) {
            let ipn4 = 4 * (i0 + n0v);
            let mut j4 = 4 * i0;
            while j4 <= 2 * (i0 + n0v - 1) {
                let t = z.g(j4 - 3); z.s(j4 - 3, z.g(ipn4 - j4 - 3)); z.s(ipn4 - j4 - 3, t);
                let t = z.g(j4 - 2); z.s(j4 - 2, z.g(ipn4 - j4 - 2)); z.s(ipn4 - j4 - 2, t);
                let t = z.g(j4 - 1); z.s(j4 - 1, z.g(ipn4 - j4 - 5)); z.s(ipn4 - j4 - 5, t);
                let t = z.g(j4); z.s(j4, z.g(ipn4 - j4 - 4)); z.s(ipn4 - j4 - 4, t);
                j4 += 4;
            }
            if n0v - i0 <= 4 {
                z.s(4 * n0v + ppv - 1, z.g(4 * i0 + ppv - 1));
                z.s(4 * n0v - ppv, z.g(4 * i0 - ppv));
            }
            st.dmin2 = fmin(st.dmin2, z.g(4 * n0v + ppv - 1));
            z.s(4 * n0v + ppv - 1, fmin(fmin(z.g(4 * n0v + ppv - 1), z.g(4 * i0 + ppv - 1)), z.g(4 * i0 + ppv + 3)));
            z.s(4 * n0v - ppv, fmin(fmin(z.g(4 * n0v - ppv), z.g(4 * i0 - ppv)), z.g(4 * i0 - ppv + 4)));
            st.qmax = fmax(fmax(st.qmax, z.g(4 * i0 + ppv - 3)), z.g(4 * i0 + ppv + 1));
            st.dmin = -ZERO;
        }
    }
    dlasq4(i0, n0v, z, ppv, n0in, st);
    // label 70
    loop {
        dlasq5(i0, n0v, z, ppv, st, ieee, eps);
        st.ndiv += n0v - i0 + 2;
        st.iter += 1;
        if st.dmin >= ZERO && st.dmin1 >= ZERO {
            break; // label 90
        } else if st.dmin < ZERO && st.dmin1 > ZERO && z.g(4 * (n0v - 1) - ppv) < tol * (st.sigma + st.dn1) && st.dn.abs() < tol * st.sigma {
            z.s(4 * (n0v - 1) - ppv + 2, ZERO);
            st.dmin = ZERO;
            break;
        } else if st.dmin < ZERO {
            st.nfail += 1;
            if st.ttype < -22 {
                st.tau = ZERO;
            } else if st.dmin1 > ZERO {
                st.tau = (st.tau + st.dmin) * (ONE - TWO * eps);
                st.ttype -= 11;
            } else {
                st.tau *= QURTR;
                st.ttype -= 12;
            }
            continue;
        } else if st.dmin.is_nan() {
            if st.tau == ZERO {
                dlasq6_step(i0, n0v, z, ppv, st);
                break;
            } else {
                st.tau = ZERO;
                continue;
            }
        } else {
            dlasq6_step(i0, n0v, z, ppv, st);
            break;
        }
    }
    // label 90
    let t;
    if st.tau < st.sigma {
        st.desig += st.tau;
        t = st.sigma + st.desig;
        st.desig -= t - st.sigma;
    } else {
        t = st.sigma + st.tau;
        st.desig = st.sigma - (t - st.tau) + st.desig;
    }
    st.sigma = t;
}

/// Label 80 of DLASQ3: a dqd transform without shift (DLASQ6).
fn dlasq6_step(i0: isize, n0: isize, z: A, pp: isize, st: &mut Dqds) {
    dlasq6(i0, n0, z, pp, st);
    st.ndiv += n0 - i0 + 2;
    st.iter += 1;
    st.tau = ZERO;
}

/// DLASQ4: the shift. Where the original returns early, TAU keeps its old value.
fn dlasq4(i0: isize, n0: isize, z: A, pp: isize, n0in: isize, st: &mut Dqds) {
    const CNST1: f64 = 0.5630;
    const CNST2: f64 = 1.010;
    const CNST3: f64 = 1.050;
    const QURTR: f64 = 0.250;
    const THIRD: f64 = 0.3330;
    const HUNDRD: f64 = 100.0;
    let dmin = st.dmin;
    let (dmin1, dmin2, dn, dn1, dn2) = (st.dmin1, st.dmin2, st.dn, st.dn1, st.dn2);
    if dmin <= ZERO {
        st.tau = -dmin;
        st.ttype = -1;
        return;
    }
    let nn = 4 * n0 + pp;
    let mut s = ZERO;
    if n0in == n0 {
        if dmin == dn || dmin == dn1 {
            let mut b1 = z.g(nn - 3).sqrt() * z.g(nn - 5).sqrt();
            let mut b2 = z.g(nn - 7).sqrt() * z.g(nn - 9).sqrt();
            let mut a2 = z.g(nn - 7) + z.g(nn - 5);
            if dmin == dn && dmin1 == dn1 {
                let gap2 = dmin2 - a2 - dmin2 * QURTR;
                let gap1 = if gap2 > ZERO && gap2 > b2 { a2 - dn - (b2 / gap2) * b2 } else { a2 - dn - (b1 + b2) };
                if gap1 > ZERO && gap1 > b1 {
                    s = fmax(dn - (b1 / gap1) * b1, HALF * dmin);
                    st.ttype = -2;
                } else {
                    s = ZERO;
                    if dn > b1 { s = dn - b1; }
                    if a2 > (b1 + b2) { s = fmin(s, a2 - (b1 + b2)); }
                    s = fmax(s, THIRD * dmin);
                    st.ttype = -3;
                }
            } else {
                st.ttype = -4;
                s = QURTR * dmin;
                let gam;
                let mut np;
                if dmin == dn {
                    gam = dn;
                    a2 = ZERO;
                    if z.g(nn - 5) > z.g(nn - 7) { return; }
                    b2 = z.g(nn - 5) / z.g(nn - 7);
                    np = nn - 9;
                } else {
                    np = nn - 2 * pp;
                    gam = dn1;
                    if z.g(np - 4) > z.g(np - 2) { return; }
                    a2 = z.g(np - 4) / z.g(np - 2);
                    if z.g(nn - 9) > z.g(nn - 11) { return; }
                    b2 = z.g(nn - 9) / z.g(nn - 11);
                    np = nn - 13;
                }
                a2 += b2;
                let mut i4 = np;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == ZERO { break; }
                    b1 = b2;
                    if z.g(i4) > z.g(i4 - 2) { return; }
                    b2 *= z.g(i4) / z.g(i4 - 2);
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 { break; }
                    i4 -= 4;
                }
                a2 *= CNST3;
                if a2 < CNST1 { s = gam * (ONE - a2.sqrt()) / (ONE + a2); }
            }
        } else if dmin == dn2 {
            st.ttype = -5;
            s = QURTR * dmin;
            let np = nn - 2 * pp;
            let mut b1 = z.g(np - 2);
            let mut b2 = z.g(np - 6);
            let gam = dn2;
            if z.g(np - 8) > b2 || z.g(np - 4) > b1 { return; }
            let mut a2 = (z.g(np - 8) / b2) * (ONE + z.g(np - 4) / b1);
            if n0 - i0 > 2 {
                b2 = z.g(nn - 13) / z.g(nn - 15);
                a2 += b2;
                let mut i4 = nn - 17;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == ZERO { break; }
                    b1 = b2;
                    if z.g(i4) > z.g(i4 - 2) { return; }
                    b2 *= z.g(i4) / z.g(i4 - 2);
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 { break; }
                    i4 -= 4;
                }
                a2 *= CNST3;
            }
            if a2 < CNST1 { s = gam * (ONE - a2.sqrt()) / (ONE + a2); }
        } else {
            if st.ttype == -6 {
                st.g += THIRD * (ONE - st.g);
            } else if st.ttype == -18 {
                st.g = QURTR * THIRD;
            } else {
                st.g = QURTR;
            }
            s = st.g * dmin;
            st.ttype = -6;
        }
    } else if n0in == n0 + 1 {
        if dmin1 == dn1 && dmin2 == dn2 {
            st.ttype = -7;
            s = THIRD * dmin1;
            if z.g(nn - 5) > z.g(nn - 7) { return; }
            let mut b1 = z.g(nn - 5) / z.g(nn - 7);
            let mut b2 = b1;
            if b2 != ZERO {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    let a2 = b1;
                    if z.g(i4) > z.g(i4 - 2) { return; }
                    b1 *= z.g(i4) / z.g(i4 - 2);
                    b2 += b1;
                    if HUNDRD * fmax(b1, a2) < b2 { break; }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin1 / (ONE + b2 * b2);
            let gap2 = HALF * dmin2 - a2;
            if gap2 > ZERO && gap2 > b2 * a2 {
                s = fmax(s, a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (ONE - CNST2 * b2));
                st.ttype = -8;
            }
        } else {
            s = QURTR * dmin1;
            if dmin1 == dn1 { s = HALF * dmin1; }
            st.ttype = -9;
        }
    } else if n0in == n0 + 2 {
        if dmin2 == dn2 && TWO * z.g(nn - 5) < z.g(nn - 7) {
            st.ttype = -10;
            s = THIRD * dmin2;
            if z.g(nn - 5) > z.g(nn - 7) { return; }
            let mut b1 = z.g(nn - 5) / z.g(nn - 7);
            let mut b2 = b1;
            if b2 != ZERO {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    if z.g(i4) > z.g(i4 - 2) { return; }
                    b1 *= z.g(i4) / z.g(i4 - 2);
                    b2 += b1;
                    if HUNDRD * b1 < b2 { break; }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin2 / (ONE + b2 * b2);
            let gap2 = z.g(nn - 7) + z.g(nn - 9) - z.g(nn - 11).sqrt() * z.g(nn - 9).sqrt() - a2;
            if gap2 > ZERO && gap2 > b2 * a2 {
                s = fmax(s, a2 * (ONE - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (ONE - CNST2 * b2));
            }
        } else {
            s = QURTR * dmin2;
            st.ttype = -11;
        }
    } else if n0in > n0 + 2 {
        s = ZERO;
        st.ttype = -12;
    }
    st.tau = s;
}

/// DLASQ5: one dqds transform with shift tau (the IEEE version).
fn dlasq5(i0: isize, n0: isize, z: A, pp: isize, st: &mut Dqds, ieee: bool, eps: f64) {
    assert!(ieee);
    if n0 - i0 - 1 <= 0 { return; }
    let tau = &mut st.tau;
    let sigma = st.sigma;
    let dthresh = eps * (sigma + *tau);
    if *tau < dthresh * HALF { *tau = ZERO; }
    let tau = *tau;
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z.g(j4 + 4);
    let mut d = z.g(j4) - tau;
    let mut dmin = d;
    st.dmin1 = -z.g(j4);
    let thresh = tau != ZERO;
    let clip = |d: f64| if !thresh && d < dthresh { ZERO } else { d };
    j4 = 4 * i0;
    if pp == 0 {
        while j4 <= 4 * (n0 - 3) {
            z.s(j4 - 2, d + z.g(j4 - 1));
            let temp = z.g(j4 + 1) / z.g(j4 - 2);
            d = clip(d * temp - tau);
            dmin = fmin(dmin, d);
            z.s(j4, z.g(j4 - 1) * temp);
            emin = fmin(z.g(j4), emin);
            j4 += 4;
        }
    } else {
        while j4 <= 4 * (n0 - 3) {
            z.s(j4 - 3, d + z.g(j4));
            let temp = z.g(j4 + 2) / z.g(j4 - 3);
            d = clip(d * temp - tau);
            dmin = fmin(dmin, d);
            z.s(j4 - 1, z.g(j4) * temp);
            emin = fmin(z.g(j4 - 1), emin);
            j4 += 4;
        }
    }
    let dnm2 = d;
    st.dmin2 = dmin;
    let mut j4 = 4 * (n0 - 2) - pp;
    let mut j4p2 = j4 + 2 * pp - 1;
    z.s(j4 - 2, dnm2 + z.g(j4p2));
    z.s(j4, z.g(j4p2 + 2) * (z.g(j4p2) / z.g(j4 - 2)));
    let dnm1 = z.g(j4p2 + 2) * (dnm2 / z.g(j4 - 2)) - tau;
    dmin = fmin(dmin, dnm1);
    st.dmin1 = dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    z.s(j4 - 2, dnm1 + z.g(j4p2));
    z.s(j4, z.g(j4p2 + 2) * (z.g(j4p2) / z.g(j4 - 2)));
    let dn = z.g(j4p2 + 2) * (dnm1 / z.g(j4 - 2)) - tau;
    dmin = fmin(dmin, dn);
    z.s(j4 + 2, dn);
    z.s(4 * n0 - pp, emin);
    st.dmin = dmin;
    st.dn = dn;
    st.dn1 = dnm1;
    st.dn2 = dnm2;
}

/// DLASQ6: one dqd transform without shift, guarded against underflow.
fn dlasq6(i0: isize, n0: isize, z: A, pp: isize, st: &mut Dqds) {
    if n0 - i0 - 1 <= 0 { return; }
    let safmin = dlamch(b'S');
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z.g(j4 + 4);
    let mut d = z.g(j4);
    let mut dmin = d;
    j4 = 4 * i0;
    // (o, n): the offsets of the old and new q and e in the ping-pong layout
    while j4 <= 4 * (n0 - 3) {
        let (qn, eo, qo, en) = if pp == 0 { (j4 - 2, j4 - 1, j4 + 1, j4) } else { (j4 - 3, j4, j4 + 2, j4 - 1) };
        z.s(qn, d + z.g(eo));
        if z.g(qn) == ZERO {
            z.s(en, ZERO);
            d = z.g(qo);
            dmin = d;
            emin = ZERO;
        } else if safmin * z.g(qo) < z.g(qn) && safmin * z.g(qn) < z.g(qo) {
            let temp = z.g(qo) / z.g(qn);
            z.s(en, z.g(eo) * temp);
            d *= temp;
        } else {
            z.s(en, z.g(qo) * (z.g(eo) / z.g(qn)));
            d = z.g(qo) * (d / z.g(qn));
        }
        dmin = fmin(dmin, d);
        emin = fmin(emin, z.g(en));
        j4 += 4;
    }
    let dnm2 = d;
    st.dmin2 = dmin;
    let mut j4 = 4 * (n0 - 2) - pp;
    let mut j4p2 = j4 + 2 * pp - 1;
    let step = |j4: isize, j4p2: isize, dprev: f64, dmin: &mut f64, emin: &mut f64| -> f64 {
        z.s(j4 - 2, dprev + z.g(j4p2));
        if z.g(j4 - 2) == ZERO {
            z.s(j4, ZERO);
            let dn = z.g(j4p2 + 2);
            *dmin = dn;
            *emin = ZERO;
            dn
        } else if safmin * z.g(j4p2 + 2) < z.g(j4 - 2) && safmin * z.g(j4 - 2) < z.g(j4p2 + 2) {
            let temp = z.g(j4p2 + 2) / z.g(j4 - 2);
            z.s(j4, z.g(j4p2) * temp);
            dprev * temp
        } else {
            z.s(j4, z.g(j4p2 + 2) * (z.g(j4p2) / z.g(j4 - 2)));
            z.g(j4p2 + 2) * (dprev / z.g(j4 - 2))
        }
    };
    let dnm1 = step(j4, j4p2, dnm2, &mut dmin, &mut emin);
    dmin = fmin(dmin, dnm1);
    st.dmin1 = dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    let dn = step(j4, j4p2, dnm1, &mut dmin, &mut emin);
    dmin = fmin(dmin, dn);
    z.s(j4 + 2, dn);
    z.s(4 * n0 - pp, emin);
    st.dmin = dmin;
    st.dn = dn;
    st.dn1 = dnm1;
    st.dn2 = dnm2;
}

/// DLASDQ: the SVD of a (possibly non-square) bidiagonal matrix through DBDSQR; the singular
/// values come out in increasing order (as the code of 3.11 sorts them). Returns INFO.
pub fn dlasdq(uplo: u8, sqre: isize, n: isize, ncvt: isize, nru: isize, ncc: isize, d: A, e: A, vt: A, ldvt: isize, u: A, ldu: isize, c: A, ldc: isize, work: A) -> isize {
    let mut iuplo = if uplo == b'U' { 1 } else if uplo == b'L' { 2 } else { 0 };
    if n == 0 { return 0; }
    let rotate = ncvt > 0 || nru > 0 || ncc > 0;
    let np1 = n + 1;
    let mut sqre1 = sqre;
    if iuplo == 1 && sqre1 == 1 {
        for i in 1..n {
            let (cs, sn, r) = dlartg(d.g(i), e.g(i));
            d.s(i, r);
            e.s(i, sn * d.g(i + 1));
            d.s(i + 1, cs * d.g(i + 1));
            if rotate { work.s(i, cs); work.s(n + i, sn); }
        }
        let (cs, sn, r) = dlartg(d.g(n), e.g(n));
        d.s(n, r);
        e.s(n, ZERO);
        if rotate { work.s(n, cs); work.s(n + n, sn); }
        iuplo = 2;
        sqre1 = 0;
        if ncvt > 0 { dlasr(b'L', b'V', b'F', np1, ncvt, work, work.at(np1), vt, ldvt); }
    }
    if iuplo == 2 {
        for i in 1..n {
            let (cs, sn, r) = dlartg(d.g(i), e.g(i));
            d.s(i, r);
            e.s(i, sn * d.g(i + 1));
            d.s(i + 1, cs * d.g(i + 1));
            if rotate { work.s(i, cs); work.s(n + i, sn); }
        }
        if sqre1 == 1 {
            let (cs, sn, r) = dlartg(d.g(n), e.g(n));
            d.s(n, r);
            if rotate { work.s(n, cs); work.s(n + n, sn); }
        }
        if nru > 0 {
            if sqre1 == 0 { dlasr(b'R', b'V', b'F', nru, n, work, work.at(np1), u, ldu); }
            else { dlasr(b'R', b'V', b'F', nru, np1, work, work.at(np1), u, ldu); }
        }
        if ncc > 0 {
            if sqre1 == 0 { dlasr(b'L', b'V', b'F', n, ncc, work, work.at(np1), c, ldc); }
            else { dlasr(b'L', b'V', b'F', np1, ncc, work, work.at(np1), c, ldc); }
        }
    }
    let info = dbdsqr(b'U', n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work);
    for i in 1..=n {
        let mut isub = i;
        let mut smin = d.g(i);
        for j in i + 1..=n {
            if d.g(j) < smin { isub = j; smin = d.g(j); }
        }
        if isub != i {
            d.s(isub, d.g(i));
            d.s(i, smin);
            if ncvt > 0 { dswap(ncvt, vt.at2(isub, 1, ldvt), ldvt, vt.at2(i, 1, ldvt), ldvt); }
            if nru > 0 { dswap(nru, u.at2(1, isub, ldu), 1, u.at2(1, i, ldu), 1); }
            if ncc > 0 { dswap(ncc, c.at2(isub, 1, ldc), ldc, c.at2(i, 1, ldc), ldc); }
        }
    }
    info
}

/// DBDSDC with COMPQ = 'N' and UPLO = 'U': the singular values of an upper bidiagonal matrix,
/// in decreasing order. Returns INFO.
pub fn dbdsdc_n(n: isize, d: A, e: A, work: A) -> isize {
    if n == 0 { return 0; }
    if n == 1 { d.s(1, d.g(1).abs()); return 0; }
    let dum: &mut [f64] = &mut [0.0];
    let dum = A::new(dum);
    let info = dlasdq(b'U', 0, n, 0, 0, 0, d, e, dum, 1, dum, 1, dum, 1, work);
    // label 40: sort into decreasing order
    for ii in 2..=n {
        let i = ii - 1;
        let mut kk = i;
        let mut p = d.g(i);
        for j in ii..=n { if d.g(j) > p { kk = j; p = d.g(j); } }
        if kk != i { d.s(kk, d.g(i)); d.s(i, p); }
    }
    info
}

/// The optimal workspace DGESDD with JOBZ = 'N' reports for m >= n.
pub fn dgesdd_n_query(m: isize, n: isize) -> isize {
    let minmn = m.min(n);
    if minmn == 0 { return 1; }
    let mnthr = ((minmn as f64) * 11.0 / 6.0) as isize;
    let bdspac = 7 * n;
    let maxwrk;
    let minwrk;
    if m >= mnthr {
        let mut wrkbl = n + super::qr::dgeqrf_query(m, n);
        wrkbl = wrkbl.max(3 * n + super::qr::dgebrd_query(n, n));
        maxwrk = wrkbl.max(bdspac + n);
        minwrk = bdspac + n;
    } else {
        let wrkbl = 3 * n + super::qr::dgebrd_query(m, n);
        maxwrk = wrkbl.max(3 * n + bdspac);
        minwrk = 3 * n + m.max(bdspac);
    }
    maxwrk.max(minwrk)
}

/// DGESDD with JOBZ = 'N' for m >= n: the singular values of the m x n matrix a (destroyed),
/// in decreasing order, with the workspace length numpy passes (the query's answer).
/// Returns INFO (-4 for a NaN in a, as the original).
pub fn dgesdd_n(m: isize, n: isize, a: A, lda: isize, s: A) -> isize {
    assert!(m >= n);
    let minmn = n;
    if minmn == 0 { return 0; }
    let lwork = dgesdd_n_query(m, n);
    let mut wv = vec![0.0; lwork as usize];
    let work = A::new(&mut wv);
    let mnthr = ((minmn as f64) * 11.0 / 6.0) as isize;
    let eps = dlamch(b'P');
    let smlnum = dlamch(b'S').sqrt() / eps;
    let bignum = ONE / smlnum;
    let anrm = dlange_m(m, n, a, lda);
    if anrm.is_nan() { return -4; }
    let mut iscl = 0;
    if anrm > ZERO && anrm < smlnum {
        iscl = 1;
        dlascl(b'G', 0, 0, anrm, smlnum, m, n, a, lda);
    } else if anrm > bignum {
        iscl = 1;
        dlascl(b'G', 0, 0, anrm, bignum, m, n, a, lda);
    }
    let info;
    if m >= mnthr {
        let itau = 1;
        let nwork = itau + n;
        super::qr::dgeqrf(m, n, a, lda, work.at(itau), work.at(nwork), lwork - nwork + 1);
        dlaset(b'L', n - 1, n - 1, ZERO, ZERO, a.at2(2, 1, lda), lda);
        let ie = 1;
        let itauq = ie + n;
        let itaup = itauq + n;
        let nwork = itaup + n;
        super::qr::dgebrd(n, n, a, lda, s, work.at(ie), work.at(itauq), work.at(itaup), work.at(nwork), lwork - nwork + 1);
        let nwork = ie + n;
        info = dbdsdc_n(n, s, work.at(ie), work.at(nwork));
    } else {
        let ie = 1;
        let itauq = ie + n;
        let itaup = itauq + n;
        let nwork = itaup + n;
        super::qr::dgebrd(m, n, a, lda, s, work.at(ie), work.at(itauq), work.at(itaup), work.at(nwork), lwork - nwork + 1);
        info = dbdsdc_n(n, s, work.at(ie), work.at(nwork));
    }
    if iscl == 1 {
        if anrm > bignum { dlascl(b'G', 0, 0, bignum, anrm, minmn, 1, s, minmn); }
        if anrm < smlnum { dlascl(b'G', 0, 0, smlnum, anrm, minmn, 1, s, minmn); }
    }
    info
}
