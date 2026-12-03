// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.11.0's auxiliary routines (SRC/*.f, dlartg.f90), line for line: DLARTG, DLAPY2,
//! DLASCL, DLASET, DLACPY, DLANGE ('M'), DLANST ('M'), DLASRT, DLAMRG, ILADLC, ILADLR, and the
//! Householder reflectors DLARFG, DLARF, DLARFT and DLARFB (forward direction).
use super::blas::*;
use super::f::{dlamch, sign, A, I, ONE, ZERO};

/// DLARTG of LAPACK 3.10 and later (la_constants: safmin = 2^-1022, safmax = 2^1022): the
/// plane rotation with c f + s g = r, -s f + c g = 0. Returns (c, s, r).
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    let safmin = super::f::pow2(-1022);
    let safmax = super::f::pow2(1022);
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / 2.0).sqrt();
    let f1 = f.abs();
    let g1 = g.abs();
    if g == ZERO {
        (ONE, ZERO, f)
    } else if f == ZERO {
        (ZERO, sign(ONE, g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let c = f1 / d;
        let r = sign(d, f);
        let s = g / r;
        (c, s, r)
    } else {
        let u = safmax.min(safmin.max(f1).max(g1));
        let fs = f / u;
        let gs = g / u;
        let d = (fs * fs + gs * gs).sqrt();
        let c = fs.abs() / d;
        let r = sign(d, f);
        let s = gs / r;
        (c, s, r * u)
    }
}

/// DLAPY2: sqrt(x^2 + y^2) without needless overflow.
pub fn dlapy2(x: f64, y: f64) -> f64 {
    let x_is_nan = x.is_nan();
    let y_is_nan = y.is_nan();
    let mut v = 0.0;
    if x_is_nan { v = x; }
    if y_is_nan { v = y; }
    let hugeval = dlamch(b'O');
    if !(x_is_nan || y_is_nan) {
        let xabs = x.abs();
        let yabs = y.abs();
        let w = xabs.max(yabs);
        let z = xabs.min(yabs);
        if z == ZERO || w > hugeval { v = w; } else { let q = z / w; v = w * (ONE + q * q).sqrt(); }
    }
    v
}

/// DLASCL for TYPE 'G' (full), 'L' (lower), 'U' (upper) and 'H' (upper Hessenberg):
/// multiplies the matrix by cto/cfrom in steps that cannot overflow.
pub fn dlascl(typ: u8, _kl: isize, _ku: isize, cfrom: f64, cto: f64, m: isize, n: isize, a: A, lda: isize) {
    let itype = match typ { b'G' => 0, b'L' => 1, b'U' => 2, b'H' => 3, _ => panic!("dlascl: type not ported") };
    if cfrom == ZERO || cfrom.is_nan() || cto.is_nan() { panic!("dlascl: illegal argument"); }
    if n == 0 || m == 0 { return; }
    let smlnum = dlamch(b'S');
    let bignum = ONE / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;
    loop {
        let cfrom1 = cfromc * smlnum;
        let mul;
        let done;
        if cfrom1 == cfromc {
            // cfromc is an infinity: multiply by a correctly signed zero, a finite or a NaN
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // ctoc is zero or an infinity
                mul = ctoc;
                done = true;
                cfromc = ONE;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != ZERO {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == ONE { return; }
            }
        }
        for j in 1..=n {
            let (lo, hi) = match itype { 0 => (1, m), 1 => (j, m), 2 => (1, j.min(m)), _ => (1, (j + 1).min(m)) };
            for i in lo..=hi { a.s2(i, j, lda, a.g2(i, j, lda) * mul); }
        }
        if done { return; }
    }
}

/// DLASET: alpha off the diagonal (of the part 'U', 'L' or all), beta on it.
pub fn dlaset(uplo: u8, m: isize, n: isize, alpha: f64, beta: f64, a: A, lda: isize) {
    if uplo == b'U' {
        for j in 2..=n { for i in 1..=(j - 1).min(m) { a.s2(i, j, lda, alpha); } }
    } else if uplo == b'L' {
        for j in 1..=m.min(n) { for i in j + 1..=m { a.s2(i, j, lda, alpha); } }
    } else {
        for j in 1..=n { for i in 1..=m { a.s2(i, j, lda, alpha); } }
    }
    for i in 1..=m.min(n) { a.s2(i, i, lda, beta); }
}

/// DLACPY: B := A (the part 'U', 'L' or all).
pub fn dlacpy(uplo: u8, m: isize, n: isize, a: A, lda: isize, b: A, ldb: isize) {
    for j in 1..=n {
        let (lo, hi) = match uplo { b'U' => (1, j.min(m)), b'L' => (j, m), _ => (1, m) };
        for i in lo..=hi { b.s2(i, j, ldb, a.g2(i, j, lda)); }
    }
}

/// DLANGE('M'): the largest absolute value (a NaN wins).
pub fn dlange_m(m: isize, n: isize, a: A, lda: isize) -> f64 {
    if m.min(n) == 0 { return ZERO; }
    let mut value = ZERO;
    for j in 1..=n { for i in 1..=m {
        let temp = a.g2(i, j, lda).abs();
        if value < temp || temp.is_nan() { value = temp; }
    } }
    value
}

/// DLANST('M') of the symmetric tridiagonal (or bidiagonal) matrix with diagonal d and
/// off-diagonal e.
pub fn dlanst_m(n: isize, d: A, e: A) -> f64 {
    if n <= 0 { return ZERO; }
    let mut anorm = d.g(n).abs();
    for i in 1..n {
        let sum = d.g(i).abs();
        if anorm < sum || sum.is_nan() { anorm = sum; }
        let sum = e.g(i).abs();
        if anorm < sum || sum.is_nan() { anorm = sum; }
    }
    anorm
}

/// DLASRT: sorts d into decreasing ('D') or increasing ('I') order (insertion sort for
/// pieces of at most 20, else quicksort with a median of three, as the original).
pub fn dlasrt(id: u8, n: isize, d: A) {
    const SELECT: isize = 20;
    let dir = match id { b'D' => 0, b'I' => 1, _ => panic!("dlasrt") };
    if n <= 1 { return; }
    let mut stack = [[0isize; 2]; 32];
    let mut stkpnt: usize = 1;
    stack[0] = [1, n];
    while stkpnt > 0 {
        let start = stack[stkpnt - 1][0];
        let endd = stack[stkpnt - 1][1];
        stkpnt -= 1;
        if endd - start <= SELECT && endd - start > 0 {
            for i in start + 1..=endd {
                let mut j = i;
                while j >= start + 1 {
                    let swap = if dir == 0 { d.g(j) > d.g(j - 1) } else { d.g(j) < d.g(j - 1) };
                    if swap { let t = d.g(j); d.s(j, d.g(j - 1)); d.s(j - 1, t); } else { break; }
                    j -= 1;
                }
            }
        } else if endd - start > SELECT {
            let d1 = d.g(start);
            let d2 = d.g(endd);
            let i = (start + endd) / 2;
            let d3 = d.g(i);
            let dmnmx = if d1 < d2 {
                if d3 < d1 { d1 } else if d3 < d2 { d3 } else { d2 }
            } else if d3 < d2 { d2 } else if d3 < d1 { d3 } else { d1 };
            let mut i = start - 1;
            let mut j = endd + 1;
            loop {
                if dir == 0 {
                    loop { j -= 1; if !(d.g(j) < dmnmx) { break; } }
                    loop { i += 1; if !(d.g(i) > dmnmx) { break; } }
                } else {
                    loop { j -= 1; if !(d.g(j) > dmnmx) { break; } }
                    loop { i += 1; if !(d.g(i) < dmnmx) { break; } }
                }
                if i < j { let t = d.g(i); d.s(i, d.g(j)); d.s(j, t); } else { break; }
            }
            if j - start > endd - j - 1 {
                stack[stkpnt] = [start, j]; stkpnt += 1;
                stack[stkpnt] = [j + 1, endd]; stkpnt += 1;
            } else {
                stack[stkpnt] = [j + 1, endd]; stkpnt += 1;
                stack[stkpnt] = [start, j]; stkpnt += 1;
            }
        }
    }
}

/// DLAMRG: the permutation that merges two sorted lists of a into one increasing list.
pub fn dlamrg(n1: isize, n2: isize, a: A, dtrd1: isize, dtrd2: isize, index: I) {
    let mut n1sv = n1;
    let mut n2sv = n2;
    let mut ind1 = if dtrd1 > 0 { 1 } else { n1 };
    let mut ind2 = if dtrd2 > 0 { 1 + n1 } else { n1 + n2 };
    let mut i = 1;
    while n1sv > 0 && n2sv > 0 {
        if a.g(ind1) <= a.g(ind2) {
            index.s(i, ind1); i += 1; ind1 += dtrd1; n1sv -= 1;
        } else {
            index.s(i, ind2); i += 1; ind2 += dtrd2; n2sv -= 1;
        }
    }
    if n1sv == 0 {
        for _ in 1..=n2sv { index.s(i, ind2); i += 1; ind2 += dtrd2; }
    } else {
        for _ in 1..=n1sv { index.s(i, ind1); i += 1; ind1 += dtrd1; }
    }
}

/// ILADLC: the last non-zero column (0 if none).
pub fn iladlc(m: isize, n: isize, a: A, lda: isize) -> isize {
    if n == 0 { return n; }
    if a.g2(1, n, lda) != ZERO || a.g2(m, n, lda) != ZERO { return n; }
    for j in (1..=n).rev() { for i in 1..=m { if a.g2(i, j, lda) != ZERO { return j; } } }
    0
}

/// ILADLR: the last non-zero row (0 if none).
pub fn iladlr(m: isize, n: isize, a: A, lda: isize) -> isize {
    if m == 0 { return m; }
    if a.g2(m, 1, lda) != ZERO || a.g2(m, n, lda) != ZERO { return m; }
    let mut r = 0;
    for j in 1..=n {
        let mut i = m;
        while i >= 1 && a.g2(i.max(1), j, lda) == ZERO { i -= 1; }
        r = r.max(i);
    }
    r
}

/// DLARFG: the elementary reflector H with H (alpha; x) = (beta; 0). Returns tau; alpha and
/// x are overwritten (alpha by beta, x by v).
pub fn dlarfg(n: isize, alpha: A, x: A, incx: isize) -> f64 {
    if n <= 1 { return ZERO; }
    let mut xnorm = dnrm2(n - 1, x, incx);
    if xnorm == ZERO { return ZERO; }
    let mut al = alpha.g(1);
    let mut beta = -sign(dlapy2(al, xnorm), al);
    let safmin = dlamch(b'S') / dlamch(b'E');
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = ONE / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            al *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) { break; }
        }
        xnorm = dnrm2(n - 1, x, incx);
        beta = -sign(dlapy2(al, xnorm), al);
    }
    let tau = (beta - al) / beta;
    dscal(n - 1, ONE / (al - beta), x, incx);
    for _ in 1..=knt { beta *= safmin; }
    alpha.s(1, beta);
    tau
}

/// DLARF: applies H = I - tau v v' to C from the left ('L') or the right ('R'), skipping the
/// trailing zeros of v and the zero columns (rows) of C, as LAPACK 3.2 and later do.
pub fn dlarf(side: u8, m: isize, n: isize, v: A, incv: isize, tau: f64, c: A, ldc: isize, work: A) {
    let applyleft = side == b'L';
    let mut lastv = 0;
    let mut lastc = 0;
    if tau != ZERO {
        lastv = if applyleft { m } else { n };
        assert!(incv > 0);
        let mut i = 1 + (lastv - 1) * incv;
        while lastv > 0 && v.g(i) == ZERO { lastv -= 1; i -= incv; }
        lastc = if applyleft { iladlc(lastv, n, c, ldc) } else { iladlr(m, lastv, c, ldc) };
    }
    if lastv > 0 {
        if applyleft {
            dgemv(b'T', lastv, lastc, ONE, c, ldc, v, incv, ZERO, work, 1);
            dger(lastv, lastc, -tau, v, incv, work, 1, c, ldc);
        } else {
            dgemv(b'N', lastc, lastv, ONE, c, ldc, v, incv, ZERO, work, 1);
            dger(lastc, lastv, -tau, work, 1, v, incv, c, ldc);
        }
    }
}

/// DLARFT with DIRECT = 'F': the triangular factor T of a block of k reflectors stored by
/// columns ('C') or rows ('R').
pub fn dlarft(direct: u8, storev: u8, n: isize, k: isize, v: A, ldv: isize, tau: A, t: A, ldt: isize) {
    assert_eq!(direct, b'F', "dlarft: only the forward direction is ported");
    if n == 0 { return; }
    let mut prevlastv = n;
    for i in 1..=k {
        prevlastv = i.max(prevlastv);
        if tau.g(i) == ZERO {
            for j in 1..=i { t.s2(j, i, ldt, ZERO); }
        } else {
            let mut lastv = n;
            if storev == b'C' {
                while lastv >= i + 1 { if v.g2(lastv, i, ldv) != ZERO { break; } lastv -= 1; }
                for j in 1..i { t.s2(j, i, ldt, -tau.g(i) * v.g2(i, j, ldv)); }
                let j = lastv.min(prevlastv);
                dgemv(b'T', j - i, i - 1, -tau.g(i), v.at2(i + 1, 1, ldv), ldv, v.at2(i + 1, i, ldv), 1, ONE, t.at2(1, i, ldt), 1);
            } else {
                while lastv >= i + 1 { if v.g2(i, lastv, ldv) != ZERO { break; } lastv -= 1; }
                for j in 1..i { t.s2(j, i, ldt, -tau.g(i) * v.g2(j, i, ldv)); }
                let j = lastv.min(prevlastv);
                dgemv(b'N', i - 1, j - i, -tau.g(i), v.at2(1, i + 1, ldv), ldv, v.at2(i, i + 1, ldv), ldv, ONE, t.at2(1, i, ldt), 1);
            }
            dtrmv(b'U', b'N', b'N', i - 1, t, ldt, t.at2(1, i, ldt), 1);
            t.s2(i, i, ldt, tau.g(i));
            prevlastv = if i > 1 { prevlastv.max(lastv) } else { lastv };
        }
    }
}

/// DLARFB with DIRECT = 'F': applies the block reflector H or H' to C from the left or the
/// right, the reflectors stored by columns ('C') or rows ('R').
pub fn dlarfb(side: u8, trans: u8, direct: u8, storev: u8, m: isize, n: isize, k: isize, v: A, ldv: isize, t: A, ldt: isize, c: A, ldc: isize, work: A, ldwork: isize) {
    assert_eq!(direct, b'F', "dlarfb: only the forward direction is ported");
    if m <= 0 || n <= 0 { return; }
    let transt = if trans == b'N' { b'T' } else { b'N' };
    if storev == b'C' {
        if side == b'L' {
            for j in 1..=k { dcopy(n, c.at2(j, 1, ldc), ldc, work.at2(1, j, ldwork), 1); }
            dtrmm(b'R', b'L', b'N', b'U', n, k, ONE, v, ldv, work, ldwork);
            if m > k { dgemm(b'T', b'N', n, k, m - k, ONE, c.at2(k + 1, 1, ldc), ldc, v.at2(k + 1, 1, ldv), ldv, ONE, work, ldwork); }
            dtrmm(b'R', b'U', transt, b'N', n, k, ONE, t, ldt, work, ldwork);
            if m > k { dgemm(b'N', b'T', m - k, n, k, -ONE, v.at2(k + 1, 1, ldv), ldv, work, ldwork, ONE, c.at2(k + 1, 1, ldc), ldc); }
            dtrmm(b'R', b'L', b'T', b'U', n, k, ONE, v, ldv, work, ldwork);
            for j in 1..=k { for i in 1..=n { c.s2(j, i, ldc, c.g2(j, i, ldc) - work.g2(i, j, ldwork)); } }
        } else {
            for j in 1..=k { dcopy(m, c.at2(1, j, ldc), 1, work.at2(1, j, ldwork), 1); }
            dtrmm(b'R', b'L', b'N', b'U', m, k, ONE, v, ldv, work, ldwork);
            if n > k { dgemm(b'N', b'N', m, k, n - k, ONE, c.at2(1, k + 1, ldc), ldc, v.at2(k + 1, 1, ldv), ldv, ONE, work, ldwork); }
            dtrmm(b'R', b'U', trans, b'N', m, k, ONE, t, ldt, work, ldwork);
            if n > k { dgemm(b'N', b'T', m, n - k, k, -ONE, work, ldwork, v.at2(k + 1, 1, ldv), ldv, ONE, c.at2(1, k + 1, ldc), ldc); }
            dtrmm(b'R', b'L', b'T', b'U', m, k, ONE, v, ldv, work, ldwork);
            for j in 1..=k { for i in 1..=m { c.s2(i, j, ldc, c.g2(i, j, ldc) - work.g2(i, j, ldwork)); } }
        }
    } else if side == b'L' {
        for j in 1..=k { dcopy(n, c.at2(j, 1, ldc), ldc, work.at2(1, j, ldwork), 1); }
        dtrmm(b'R', b'U', b'T', b'U', n, k, ONE, v, ldv, work, ldwork);
        if m > k { dgemm(b'T', b'T', n, k, m - k, ONE, c.at2(k + 1, 1, ldc), ldc, v.at2(1, k + 1, ldv), ldv, ONE, work, ldwork); }
        dtrmm(b'R', b'U', transt, b'N', n, k, ONE, t, ldt, work, ldwork);
        if m > k { dgemm(b'T', b'T', m - k, n, k, -ONE, v.at2(1, k + 1, ldv), ldv, work, ldwork, ONE, c.at2(k + 1, 1, ldc), ldc); }
        dtrmm(b'R', b'U', b'N', b'U', n, k, ONE, v, ldv, work, ldwork);
        for j in 1..=k { for i in 1..=n { c.s2(j, i, ldc, c.g2(j, i, ldc) - work.g2(i, j, ldwork)); } }
    } else {
        for j in 1..=k { dcopy(m, c.at2(1, j, ldc), 1, work.at2(1, j, ldwork), 1); }
        dtrmm(b'R', b'U', b'T', b'U', m, k, ONE, v, ldv, work, ldwork);
        if n > k { dgemm(b'N', b'T', m, k, n - k, ONE, c.at2(1, k + 1, ldc), ldc, v.at2(1, k + 1, ldv), ldv, ONE, work, ldwork); }
        dtrmm(b'R', b'U', trans, b'N', m, k, ONE, t, ldt, work, ldwork);
        if n > k { dgemm(b'N', b'N', m, n - k, k, -ONE, work, ldwork, v.at2(1, k + 1, ldv), ldv, ONE, c.at2(1, k + 1, ldc), ldc); }
        dtrmm(b'R', b'U', b'N', b'U', m, k, ONE, v, ldv, work, ldwork);
        for j in 1..=k { for i in 1..=m { c.s2(i, j, ldc, c.g2(i, j, ldc) - work.g2(i, j, ldwork)); } }
    }
}
