// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.9.0's `dsyev` as OpenBLAS 0.3.9 bundles it (the reference Fortran, compiled
//! without contraction), for the call GEMMA makes with `-eigen`: all eigenvalues and
//! eigenvectors (`JOBZ = 'V'`) from the lower triangle (`UPLO = 'L'`), with a workspace of
//! `3 N` doubles.
//!
//! What it runs: `dlansy` and, for a matrix whose largest element is outside
//! `[RMIN, RMAX]`, `dlascl`; `dsytrd` ([`super::dense`]); `dorgtr`, which forms the
//! orthogonal matrix of the reduction (`dorgqr`, `dorg2r`, and above order 129 with a
//! workspace that allows it `dlarft` and `dlarfb`); `dsteqr`, the implicit QL and QR
//! iteration on the tridiagonal matrix with the rotations applied to that matrix (`dlartg`,
//! `dlasr`, `dlaev2`, `dlapy2`, `dlanst`, `dlascl`); and `dscal` to scale the eigenvalues
//! back. None of these is replaced by a routine of OpenBLAS's own: all are the Fortran of
//! `lapack-netlib`, over the BLAS kernels.
//!
//! The size of the workspace is part of the result. With `LWORK = 3 N`, `dsytrd` and
//! `dorgtr` are given `N` doubles, and both take their unblocked path at every `N`
//! (`dsytd2`, `dorg2r`). With the size the routine names in answer to a query, `34 N`
//! ([`dsyev_lwork`]), `dsytrd` works in blocks of 32 columns above order 32 and `dorgqr` in
//! blocks of 32 reflectors above order 129, and the last digits are others.
//!
//! A NaN in the matrix. Which results are NaNs is the original's, and so is `INFO` (the
//! iteration does not converge). The sign of a NaN is the original's in everything this file
//! adds: `dsteqr`, `dlaev2`, `dlartg` and `dlasr` take the operands of a sum or product of
//! two NaNs in the order of the compiled original (`fast_base::x86`), on every processor,
//! and their keys hold NaNs of both signs. It is not in `dsyev` as a whole when the
//! reduction meets the NaN inside the kernels (`dsytrd` of this module leaves NaNs of other
//! signs than the original's there): the key compares those cases without the sign of the
//! NaNs.
//!
//! The answer key is `tests/fixtures/v039_dsyev.txt` with `v039_dlartg.txt`,
//! `v039_dlaev2.txt`, `v039_dlasr.txt`, `v039_dsteqr.txt` and `v039_dorgtr.txt`, made from
//! the binary by `validation/openblas/make_key_v039_syev.sh`; `tests/v039_syev.rs` compares
//! every bit.
use super::dense::{dlansy_max_lower, dlarf_left, dlarfb_left_notrans, dlarft_forward_columns, dsytrd_lower};
use super::stemr::{dlanst_m, dlapy2, dlascl_g, fmax, EPS, EPS_E, SAFMIN};
use fast_base::x86;

/// `SAFMN2` of `dlartg`: `DLAMCH('B')**INT(LOG(SAFMIN / EPS) / LOG(DLAMCH('B')) / TWO)`,
/// which is 2**-484 (the quotient of the logarithms is -969 to within rounding, and `INT`
/// of its half is -484).
const SAFMN2: f64 = f64::from_bits((1023 - 484) << 52);
/// `SAFMX2` of `dlartg`: `ONE / SAFMN2`.
const SAFMX2: f64 = f64::from_bits((1023 + 484) << 52);

/// `DLARTG(F, G, CS, SN, R)` (dlartg.f of LAPACK 3.9.0, the form with the scaling loops):
/// the plane rotation with `cs f + sn g = r` and `-sn f + cs g = 0`. Returns `(cs, sn, r)`.
/// As in the original, an infinite `f` or `g` beside a number that is not zero never
/// returns.
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 { return (1.0, 0.0, f); }
    if f == 0.0 { return (0.0, 1.0, g); }
    let mut f1 = f;
    let mut g1 = g;
    let mut scale = fmax(f1.abs(), g1.abs());
    let (mut cs, mut sn, mut r);
    if scale >= SAFMX2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMN2;
            g1 *= SAFMN2;
            scale = fmax(f1.abs(), g1.abs());
            if !(scale >= SAFMX2) { break; }
        }
        r = x86::add(f1 * f1, g1 * g1).sqrt();
        cs = x86::div(f1, r);
        sn = x86::div(g1, r);
        for _ in 0..count { r *= SAFMX2; }
    } else if scale <= SAFMN2 {
        let mut count = 0;
        loop {
            count += 1;
            f1 *= SAFMX2;
            g1 *= SAFMX2;
            scale = fmax(f1.abs(), g1.abs());
            if !(scale <= SAFMN2) { break; }
        }
        r = x86::add(f1 * f1, g1 * g1).sqrt();
        cs = x86::div(f1, r);
        sn = x86::div(g1, r);
        for _ in 0..count { r *= SAFMN2; }
    } else {
        r = x86::add(f1 * f1, g1 * g1).sqrt();
        cs = x86::div(f1, r);
        sn = x86::div(g1, r);
    }
    if f.abs() > g.abs() && cs < 0.0 {
        cs = -cs;
        sn = -sn;
        r = -r;
    }
    (cs, sn, r)
}

/// `DLAEV2(A, B, C, RT1, RT2, CS1, SN1)` (dlaev2.f) as the binary computes it: the
/// eigenvalues of `[a b; b c]` and the unit eigenvector `(cs1, sn1)` of `rt1`. Returns
/// `(rt1, rt2, cs1, sn1)`. For numbers it is [`super::stemr::dlaev2`]; with a NaN among the
/// three the signs of the NaNs it returns are the binary's, which changes the sign of a
/// quotient after it has squared it and takes `rt2` as `-rt1` where the sum is not a number.
pub fn dlaev2(a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
    let sm = x86::add(a, c);
    let df = x86::sub(a, c);
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab { let q = ab / adf; adf * (1.0 + q * q).sqrt() }
        else if adf < ab { let q = adf / ab; ab * (1.0 + q * q).sqrt() }
        else { x86::mul(2.0f64.sqrt(), ab) };
    let (rt1, rt2, sgn1);
    if sm < 0.0 {
        rt1 = x86::mul(x86::sub(sm, rt), 0.5);
        sgn1 = -1;
        rt2 = x86::sub(x86::mul(x86::div(acmx, rt1), acmn), x86::mul(b, x86::div(b, rt1)));
    } else if sm > 0.0 {
        rt1 = x86::mul(x86::add(sm, rt), 0.5);
        sgn1 = 1;
        rt2 = x86::sub(x86::mul(x86::div(acmx, rt1), acmn), x86::mul(b, x86::div(b, rt1)));
    } else {
        rt1 = x86::mul(0.5, rt);
        rt2 = -rt1;
        sgn1 = 1;
    }
    let (cs, sgn2) = if df >= 0.0 { (x86::add(rt, df), 1) } else { (x86::sub(df, rt), -1) };
    let acs = cs.abs();
    let (mut cs1, mut sn1);
    if acs > ab {
        let q = x86::div(tb, cs);
        sn1 = x86::div(1.0, x86::add(x86::mul(q, q), 1.0).sqrt());
        cs1 = x86::mul(-q, sn1);
    } else if ab == 0.0 {
        cs1 = 1.0;
        sn1 = 0.0;
    } else {
        let q = x86::div(cs, tb);
        cs1 = x86::div(1.0, x86::add(x86::mul(q, q), 1.0).sqrt());
        sn1 = x86::mul(-q, cs1);
    }
    if sgn1 == sgn2 {
        let tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }
    (rt1, rt2, cs1, sn1)
}

/// `DLASR('R', 'V', DIRECT, M, N, C, S, A, LDA)` (dlasr.f): the `n - 1` plane rotations
/// `(c[j], s[j])` of the columns `j` and `j + 1` applied to `A` (`m` rows, `n` columns) from
/// the right, from the first to the last (`forward`) or from the last to the first.
///
/// Where a rotation or the rows it meets hold a NaN, the products and sums are taken with
/// their operands in the order of the binary (`c t - a s` and `t s + a c` for the elements
/// `a` and `t` of the two columns), which decides the sign of the NaN that comes out when two
/// meet; elsewhere the order of the operands changes nothing.
#[allow(clippy::too_many_arguments)]
pub fn dlasr_right_variable(forward: bool, m: usize, n: usize, c: &[f64], s: &[f64], a: &mut [f64], lda: usize) {
    const ROWS: usize = 128;
    if m == 0 || n == 0 { return; }
    for k in 0..n - 1 {
        let j = if forward { k } else { n - 2 - k };
        let ctemp = c[j];
        let stemp = s[j];
        if ctemp != 1.0 || stemp != 0.0 {
            let (left, right) = a[j * lda..].split_at_mut(lda);
            let rot_nan = ctemp.is_nan() || stemp.is_nan();
            for (lc, rc) in left[..m].chunks_mut(ROWS).zip(right[..m].chunks_mut(ROWS)) {
                let mut nan = rot_nan;
                if !nan { for (l, r) in lc.iter().zip(rc.iter()) { nan |= l.is_nan() | r.is_nan(); } }
                if nan {
                    for (l, r) in lc.iter_mut().zip(rc.iter_mut()) {
                        let temp = *r;
                        *r = x86::sub(x86::mul(ctemp, temp), x86::mul(*l, stemp));
                        *l = x86::add(x86::mul(temp, stemp), x86::mul(*l, ctemp));
                    }
                } else {
                    for (l, r) in lc.iter_mut().zip(rc.iter_mut()) {
                        let temp = *r;
                        *r = ctemp * temp - stemp * *l;
                        *l = stemp * temp + ctemp * *l;
                    }
                }
            }
        }
    }
}

/// `DSTEQR('V', N, D, E, Z, LDZ, WORK, INFO)` (dsteqr.f): the eigenvalues of the symmetric
/// tridiagonal matrix with the diagonal `d` (`n`) and the off-diagonal `e` (`n - 1`) by the
/// implicit QL or QR iteration, and the eigenvectors of the matrix that was reduced to it:
/// `z` (`ldz` by `n`, by columns) holds the orthogonal matrix of the reduction on entry and
/// the eigenvectors on return, `d` the eigenvalues in ascending order; `e` is destroyed. The
/// value is `INFO`: 0, or the number of off-diagonal elements that had not become zero after
/// `30 n` iterations (then `d` and `z` are not sorted).
pub fn dsteqr_v(n: usize, d: &mut [f64], e: &mut [f64], z: &mut [f64], ldz: usize) -> i32 {
    const MAXIT: usize = 30;
    if n <= 1 { return 0; }
    let eps = EPS_E;
    let eps2 = eps * eps;
    let safmin = SAFMIN;
    let safmax = 1.0 / safmin;
    let ssfmax = safmax.sqrt() / 3.0;
    let ssfmin = safmin.sqrt() / eps2;
    let nmaxit = n * MAXIT;
    let mut jtot = 0usize;
    // the cosines are work[i - 1], the sines work[n - 1 + i - 1], as in the original
    let mut work = vec![0.0f64; 2 * (n - 1)];
    // indexes count from 1 below, as in the source
    let mut l1 = 1usize;
    let nm1 = n - 1;
    loop {
        if l1 > n { break; }
        if l1 > 1 { e[l1 - 2] = 0.0; }
        let mut m = n;
        if l1 <= nm1 {
            for mm in l1..=nm1 {
                let tst = e[mm - 1].abs();
                if tst == 0.0 { m = mm; break; }
                if tst <= (d[mm - 1].abs().sqrt() * d[mm].abs().sqrt()) * eps {
                    e[mm - 1] = 0.0;
                    m = mm;
                    break;
                }
            }
        }
        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;
        if lend == l { continue; }
        let anorm = dlanst_m((lend - l + 1) as i32, &d[l - 1..], &e[l - 1..]);
        let mut iscale = 0;
        if anorm == 0.0 { continue; }
        if anorm > ssfmax {
            iscale = 1;
            dlascl_g(anorm, ssfmax, (lend - l + 1) as i32, &mut d[l - 1..]);
            dlascl_g(anorm, ssfmax, (lend - l) as i32, &mut e[l - 1..]);
        } else if anorm < ssfmin {
            iscale = 2;
            dlascl_g(anorm, ssfmin, (lend - l + 1) as i32, &mut d[l - 1..]);
            dlascl_g(anorm, ssfmin, (lend - l) as i32, &mut e[l - 1..]);
        }
        if d[lend - 1].abs() < d[l - 1].abs() {
            lend = lsv;
            l = lendsv;
        }
        if lend > l {
            // QL iteration: look for a small subdiagonal element
            loop {
                let mut m = lend;
                if l != lend {
                    for mm in l..lend {
                        let t = e[mm - 1].abs();
                        let tst = t * t;
                        if tst <= (eps2 * d[mm - 1].abs()) * d[mm].abs() + safmin { m = mm; break; }
                    }
                }
                if m < lend { e[m - 1] = 0.0; }
                let mut p = d[l - 1];
                if m == l {
                    // an eigenvalue is found
                    d[l - 1] = p;
                    l += 1;
                    if l <= lend { continue; }
                    break;
                }
                if m == l + 1 {
                    // a 2 by 2 block
                    let (rt1, rt2, c, s) = dlaev2(d[l - 1], e[l - 1], d[l]);
                    work[l - 1] = c;
                    work[n - 1 + l - 1] = s;
                    dlasr_right_variable(false, n, 2, &[c], &[s], &mut z[(l - 1) * ldz..], ldz);
                    d[l - 1] = rt1;
                    d[l] = rt2;
                    e[l - 1] = 0.0;
                    l += 2;
                    if l <= lend { continue; }
                    break;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                // the shift
                let mut g = x86::div(x86::sub(d[l], p), e[l - 1] + e[l - 1]);
                let mut r = dlapy2(g, 1.0);
                g = x86::add(x86::div(e[l - 1], x86::add(g, r.copysign(g))), x86::sub(d[m - 1], p));
                let mut s = 1.0;
                let mut c = 1.0;
                p = 0.0;
                for i in (l..m).rev() {
                    let f = x86::mul(s, e[i - 1]);
                    let b = x86::mul(e[i - 1], c);
                    (c, s, r) = dlartg(g, f);
                    if i != m - 1 { e[i] = r; }
                    g = x86::sub(d[i], p);
                    r = x86::add(x86::mul(x86::sub(d[i - 1], g), s), x86::mul(c + c, b));
                    p = x86::mul(s, r);
                    d[i] = x86::add(g, p);
                    g = x86::sub(x86::mul(r, c), b);
                    work[i - 1] = c;
                    work[n - 1 + i - 1] = -s;
                }
                let mm = m - l + 1;
                let (wc, ws) = work.split_at(n - 1);
                dlasr_right_variable(false, n, mm, &wc[l - 1..], &ws[l - 1..], &mut z[(l - 1) * ldz..], ldz);
                d[l - 1] = x86::sub(d[l - 1], p);
                e[l - 1] = g;
            }
        } else {
            // QR iteration: look for a small superdiagonal element
            loop {
                let mut m = lend;
                if l != lend {
                    for mm in (lend + 1..=l).rev() {
                        let t = e[mm - 2].abs();
                        let tst = t * t;
                        if tst <= (eps2 * d[mm - 1].abs()) * d[mm - 2].abs() + safmin { m = mm; break; }
                    }
                }
                if m > lend { e[m - 2] = 0.0; }
                let mut p = d[l - 1];
                if m == l {
                    d[l - 1] = p;
                    if l == 1 { break; }
                    l -= 1;
                    if l >= lend { continue; }
                    break;
                }
                if m == l - 1 {
                    let (rt1, rt2, c, s) = dlaev2(d[l - 2], e[l - 2], d[l - 1]);
                    work[m - 1] = c;
                    work[n - 1 + m - 1] = s;
                    dlasr_right_variable(true, n, 2, &[c], &[s], &mut z[(l - 2) * ldz..], ldz);
                    d[l - 2] = rt1;
                    d[l - 1] = rt2;
                    e[l - 2] = 0.0;
                    if l < lend + 2 { break; }
                    l -= 2;
                    continue;
                }
                if jtot == nmaxit { break; }
                jtot += 1;
                let mut g = x86::div(x86::sub(d[l - 2], p), e[l - 2] + e[l - 2]);
                let mut r = dlapy2(g, 1.0);
                g = x86::add(x86::sub(d[m - 1], p), x86::div(e[l - 2], x86::add(g, r.copysign(g))));
                let mut s = 1.0;
                let mut c = 1.0;
                p = 0.0;
                for i in m..l {
                    let f = x86::mul(s, e[i - 1]);
                    let b = x86::mul(e[i - 1], c);
                    (c, s, r) = dlartg(g, f);
                    if i != m { e[i - 2] = r; }
                    g = x86::sub(d[i - 1], p);
                    r = x86::add(x86::mul(x86::sub(d[i], g), s), x86::mul(c + c, b));
                    p = x86::mul(s, r);
                    d[i - 1] = x86::add(g, p);
                    g = x86::sub(x86::mul(r, c), b);
                    work[i - 1] = c;
                    work[n - 1 + i - 1] = s;
                }
                let mm = l - m + 1;
                let (wc, ws) = work.split_at(n - 1);
                dlasr_right_variable(true, n, mm, &wc[m - 1..], &ws[m - 1..], &mut z[(m - 1) * ldz..], ldz);
                d[l - 1] = x86::sub(d[l - 1], p);
                e[l - 2] = g;
            }
        }
        // undo the scaling
        if iscale == 1 {
            dlascl_g(ssfmax, anorm, (lendsv - lsv + 1) as i32, &mut d[lsv - 1..]);
            dlascl_g(ssfmax, anorm, (lendsv - lsv) as i32, &mut e[lsv - 1..]);
        } else if iscale == 2 {
            dlascl_g(ssfmin, anorm, (lendsv - lsv + 1) as i32, &mut d[lsv - 1..]);
            dlascl_g(ssfmin, anorm, (lendsv - lsv) as i32, &mut e[lsv - 1..]);
        }
        if jtot < nmaxit { continue; }
        // not converged after 30 n iterations
        return e[..n - 1].iter().filter(|&&x| x != 0.0).count() as i32;
    }
    // the eigenvalues in ascending order by selection, the vectors with them
    for i in 0..n - 1 {
        let mut k = i;
        let mut p = d[i];
        for j in i + 1..n {
            if d[j] < p { k = j; p = d[j]; }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            for r in 0..n { z.swap(r + i * ldz, r + k * ldz); }
        }
    }
    0
}

/// `DORG2R(M, N, K, A, LDA, TAU, WORK, INFO)` (dorg2r.f): the first `n` columns of the
/// product of the `k` reflectors that the columns of `A` hold below the diagonal, one
/// reflector at a time; `A` (`m` rows) becomes that matrix.
pub fn dorg2r(m: usize, n: usize, k: usize, a: &mut [f64], lda: usize, tau: &[f64]) {
    if n == 0 { return; }
    for j in k..n {
        for l in 0..m { a[l + j * lda] = 0.0; }
        a[j + j * lda] = 1.0;
    }
    for i in (0..k).rev() {
        if i + 1 < n {
            a[i + i * lda] = 1.0;
            let v: Vec<f64> = a[i + i * lda..i * lda + m].to_vec();
            dlarf_left(m - i, n - i - 1, &v, tau[i], &mut a[i + (i + 1) * lda..], lda);
        }
        if i + 1 < m { super::dscal(m - i - 1, -tau[i], &mut a[i + 1 + i * lda..i * lda + m], 1); }
        a[i + i * lda] = 1.0 - tau[i];
        for l in 0..i { a[l + i * lda] = 0.0; }
    }
}

/// `DORGQR(M, N, K, A, LDA, TAU, WORK, LWORK, INFO)` (dorgqr.f): as [`dorg2r`], in blocks of
/// 32 reflectors where `k` is above 128 and the workspace allows a block of at least 2
/// (`lwork / n`, where `lwork` is below `32 n`); the last block and every other case go
/// through `dorg2r`.
pub fn dorgqr(m: usize, n: usize, k: usize, a: &mut [f64], lda: usize, tau: &[f64], lwork: usize) {
    if n == 0 { return; }
    let mut nb = 32usize;
    let nbmin = 2usize;
    let mut nx = 0usize;
    if nb > 1 && nb < k {
        nx = 128;
        if nx < k {
            let ldwork = n;
            if lwork < ldwork * nb { nb = lwork / ldwork; }
        }
    }
    let (mut ki, mut kk) = (0usize, 0usize);
    if nb >= nbmin && nb < k && nx < k {
        ki = ((k - nx - 1) / nb) * nb;
        kk = k.min(ki + nb);
        for j in kk..n { for i in 0..kk { a[i + j * lda] = 0.0; } }
    }
    if kk < n { dorg2r(m - kk, n - kk, k - kk, &mut a[kk + kk * lda..], lda, &tau[kk..]); }
    if kk > 0 {
        let mut t = vec![0.0f64; nb * nb];
        let mut i = ki;
        loop {
            let ib = nb.min(k - i);
            if i + ib < n {
                let rows = m - i;
                // the reflectors of the block, apart from the columns they are applied to
                let mut v = vec![0.0f64; rows * ib];
                for j in 0..ib { v[j * rows..(j + 1) * rows].copy_from_slice(&a[i + (i + j) * lda..(i + j) * lda + m]); }
                dlarft_forward_columns(rows, ib, &v, rows, &tau[i..], &mut t, nb);
                dlarfb_left_notrans(rows, n - i - ib, ib, &v, rows, &t, nb, &mut a[i + (i + ib) * lda..], lda);
            }
            dorg2r(m - i, ib, ib, &mut a[i + i * lda..], lda, &tau[i..]);
            for j in i..i + ib { for l in 0..i { a[l + j * lda] = 0.0; } }
            if i == 0 { break; }
            i -= nb;
        }
    }
}

/// `DORGTR('L', N, A, LDA, TAU, WORK, LWORK, INFO)` (dorgtr.f): the orthogonal matrix `Q` of
/// [`dsytrd_lower`], from `A` and `tau` as it left them; `A` becomes `Q`. The reflectors are
/// moved one column to the right, the first row and column become those of the unit matrix,
/// and [`dorgqr`] forms the rest with the workspace `lwork`.
pub fn dorgtr_lower(n: usize, a: &mut [f64], lda: usize, tau: &[f64], lwork: usize) {
    if n == 0 { return; }
    for j in (1..n).rev() {
        a[j * lda] = 0.0;
        for i in j + 1..n { a[i + j * lda] = a[i + (j - 1) * lda]; }
    }
    a[0] = 1.0;
    for i in 1..n { a[i] = 0.0; }
    if n > 1 { dorgqr(n - 1, n - 1, n - 1, &mut a[1 + lda..], lda, tau, lwork); }
}

/// `DLASCL('L', 0, 0, CFROM, CTO, N, N, A, LDA, INFO)` (dlascl.f): the lower triangle of `A`
/// times `cto / cfrom`, in steps that neither overflow nor underflow. Nothing is done where
/// `cfrom` is zero or a NaN or `cto` a NaN, as in the original.
pub fn dlascl_lower(cfrom: f64, cto: f64, n: usize, a: &mut [f64], lda: usize) {
    if cfrom == 0.0 || cfrom.is_nan() || cto.is_nan() || n == 0 { return; }
    let smlnum = SAFMIN;
    let bignum = 1.0 / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;
    loop {
        let cfrom1 = cfromc * smlnum;
        let (mul, done);
        if cfrom1 == cfromc {
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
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
            }
        }
        for j in 0..n { for x in a[j + j * lda..j * lda + n].iter_mut() { *x *= mul; } }
        if done { break; }
    }
}

/// The size of `WORK` that `dsyev` names in answer to a query (`LWORK = -1`): `(NB + 2) N`
/// with the block size 32 of `dsytrd`. GEMMA does not ask and gives `3 N`.
pub fn dsyev_lwork(n: usize) -> usize { (34 * n).max(1) }

/// `DSYEV('V', 'L', N, A, LDA, W, WORK, LWORK, INFO)` (dsyev.f). `a` (`lda` by `n`, by
/// columns) holds the symmetric matrix in its lower triangle; on return it holds the
/// eigenvectors as columns and `w` the `n` eigenvalues in ascending order. `lwork` is the
/// size of the workspace the caller would give, at least `3 n - 1` (GEMMA gives `3 n`; see
/// [`dsyev_lwork`] and the module's text for what it changes); the workspace itself is made
/// here. The value is `INFO`: 0; -8 for an `lwork` below `3 n - 1` (nothing is done then);
/// or, when `dsteqr` did not converge, the number of off-diagonal elements of the
/// tridiagonal matrix that did not become zero (`w` and `a` are then what the iteration
/// left, not sorted; a matrix with a NaN ends so, see the module's text for the signs of its
/// NaNs).
///
/// The steps: the lower triangle is scaled by `dlascl` when the largest absolute element is
/// outside `[RMIN, RMAX]`; `dsytrd` reduces it to tridiagonal form and `dorgtr` forms the
/// orthogonal matrix, both with the workspace `lwork - 2 n`; `dsteqr` finds the eigenvalues
/// and turns that matrix into the eigenvectors; the eigenvalues are scaled back by `dscal`
/// (the first `INFO - 1` of them when `dsteqr` failed).
pub fn dsyev_lower(n: usize, a: &mut [f64], lda: usize, w: &mut [f64], lwork: usize) -> i32 {
    if lwork < (3 * n).saturating_sub(1).max(1) { return -8; }
    if n == 0 { return 0; }
    if n == 1 {
        w[0] = a[0];
        a[0] = 1.0;
        return 0;
    }
    let safmin = SAFMIN;
    let eps = EPS;
    let smlnum = safmin / eps;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = bignum.sqrt();
    let anrm = dlansy_max_lower(n, a, lda);
    let mut scaled = false;
    let mut sigma = 0.0;
    if anrm > 0.0 && anrm < rmin {
        scaled = true;
        sigma = rmin / anrm;
    } else if anrm > rmax {
        scaled = true;
        sigma = rmax / anrm;
    }
    if scaled { dlascl_lower(1.0, sigma, n, a, lda); }
    let llwork = lwork - 2 * n;
    let (mut e, mut tau) = (vec![0.0f64; n], vec![0.0f64; n]);
    dsytrd_lower(n, a, lda, w, &mut e, &mut tau, llwork);
    dorgtr_lower(n, a, lda, &tau, llwork);
    let info = dsteqr_v(n, w, &mut e, a, lda);
    if scaled {
        let imax = if info == 0 { n } else { (info - 1) as usize };
        super::dscal(imax, 1.0 / sigma, w, 1);
    }
    info
}
