// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `dgesdd` with `jobz = 'S'` of a square matrix of order up to 25, as the LAPACK that
//! OpenBLAS 0.3.34 bundles computes it on the library's Haswell kernels (one thread), and the
//! routines under it: `dlange`, `dlascl`, `dgebd2` (with `dlarfg` and `dlarf1f` on both sides),
//! `dbdsdc` for `compq = 'I'` up to its `SMLSIZ` of 25, where it takes `dlasdq` and `dbdsqr`
//! (with `dlartg`, `dlas2`, `dlasv2`, `dlasr` and the library's `drot`, `dscal`, `dswap`), and
//! `dormbr`, which applies the reflectors through `dorm2r` and `dorml2`. The Fortran is
//! compiled without contraction; the library's `drot` uses fused multiply-adds with any step.
use super::{dgeqrf, dger, dgemv_n_xstride, dlarf1f_left, dlarfg_inc, dorgqr};
use crate::v0334::{daxpy, dgemm, dscal};
use fast_libm::Glibc;

/// `DLAMCH('Epsilon')`: 2^-53.
const EPS: f64 = 1.1102230246251565e-16;
/// `DLAMCH('Precision')`: 2^-52.
const PREC: f64 = 2.220446049250313e-16;
/// `DLAMCH('Safe minimum')`: 2^-1022.
const SAFMIN: f64 = f64::MIN_POSITIVE;
/// `ILAENV(9, 'DBDSDC', ...)`: the largest order that `dbdsdc` hands to `dlasdq` whole.
pub const SMLSIZ: usize = 25;

/// Fortran's `MAX` and `MIN` of two numbers (neither is a NaN where they are used here).
#[inline(always)]
fn fmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
#[inline(always)]
fn fmin(a: f64, b: f64) -> f64 { if a < b { a } else { b } }
/// Fortran's `SIGN(a, b)`.
#[inline(always)]
fn sign(a: f64, b: f64) -> f64 { a.abs().copysign(b) }

/// `DLANGE('M', m, n, A, lda)`: the largest absolute value, a NaN if there is one.
fn dlange_max(m: usize, n: usize, a: &[f64], lda: usize) -> f64 {
    if m.min(n) == 0 { return 0.0; }
    let mut value = 0.0f64;
    for j in 0..n {
        for i in 0..m {
            let temp = a[i + j * lda].abs();
            if value < temp || temp.is_nan() { value = temp; }
        }
    }
    value
}

/// `DLASCL('G', 0, 0, cfrom, cto, m, n, A, lda)`: `A` times `cto / cfrom`, in steps that do
/// not overflow (`cfrom` is neither zero nor a NaN, `cto` is not a NaN).
fn dlascl_g(cfrom: f64, cto: f64, m: usize, n: usize, a: &mut [f64], lda: usize) {
    if n == 0 || m == 0 { return; }
    let smlnum = SAFMIN;
    let bignum = 1.0 / smlnum;
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    loop {
        let cfrom1 = cfromc * smlnum;
        let mul;
        let done;
        if cfrom1 == cfromc {
            // an infinity: a correctly signed zero for a finite `cto`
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
                if mul == 1.0 { return; }
            }
        }
        for j in 0..n {
            for i in 0..m { a[i + j * lda] = fast_base::x86::mul(a[i + j * lda], mul); }
        }
        if done { return; }
    }
}

/// `ILADLR(m, n, A, lda)`: the number of the last row of `A` with an element that is not
/// zero (a NaN is not zero), 0 if there is none.
fn iladlr(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if m == 0 { return 0; }
    if a[m - 1] != 0.0 || a[m - 1 + (n - 1) * lda] != 0.0 { return m; }
    let mut r = 0;
    for j in 0..n {
        let mut i = m;
        while i >= 1 && a[i - 1 + j * lda] == 0.0 { i -= 1; }
        r = r.max(i);
    }
    r
}

/// `dlarf1f('R', m, n, v, incv, tau, C, ldc, work)` (dlarf1f.f) for `v` a row of a matrix
/// (`incv` the leading dimension, above 1): `C = C (I - tau v v')` for the `m x n` matrix `C`,
/// where the first element of `v` is taken to be 1 and not read. `v` holds the elements the
/// routine is given (copied, `v[k]` for its `V(1 + k incv)`). Trailing zeros of `v` and
/// trailing zero rows of `C` are left out; with `v` of one element `C`'s first column is
/// scaled by `1 - tau`; otherwise `w = C(:, 2:) v(2:)` (`dgemv` with that step in `x`:
/// [`dgemv_n_xstride`] after setting `w` to zero), `w += C(:, 1)`, `C(:, 1) -= tau w`
/// ([`daxpy`]) and `C(:, 2:) -= tau w v(2:)'` (`dger`). `work` holds at least `m` elements.
#[allow(clippy::too_many_arguments)]
fn dlarf1f_right(m: usize, n: usize, v: &[f64], tau: f64, c: &mut [f64], ldc: usize, work: &mut [f64]) {
    let mut lastv = 1usize;
    let mut lastc = 0usize;
    if tau != 0.0 {
        lastv = n;
        while lastv > 1 && v[lastv - 1] == 0.0 { lastv -= 1; }
        lastc = iladlr(m, lastv, c, ldc);
    }
    if lastc == 0 { return; }
    if lastv == 1 {
        dscal(lastc, 1.0 - tau, c, 1);
        return;
    }
    let w = &mut work[..lastc];
    // the interface sets y to zero for beta = 0, then the kernel adds A x
    for x in w.iter_mut() { *x = 0.0; }
    dgemv_n_xstride(lastc, lastv - 1, 1.0, &c[ldc..], ldc, &v[1..lastv], w);
    daxpy(lastc, 1.0, c, 1, w, 1);
    daxpy(lastc, -tau, w, 1, c, 1);
    dger(lastc, lastv - 1, -tau, w, &v[1..lastv], &mut c[ldc..], ldc);
}

/// `dgebd2(m, n, A, lda, d, e, tauq, taup, work)` (dgebd2.f) for `m >= n`: `A = Q B P'` with
/// `B` upper bidiagonal (`d`, `e`), the reflectors of `Q` below the diagonal (factors `tauq`)
/// and those of `P` right of the superdiagonal (factors `taup`, the last one 0). Each column's
/// reflector by [`dlarfg_inc`], applied from the left by [`dlarf1f_left`]; each row's
/// reflector by [`dlarfg_inc`] along the row (step `lda`), applied from the right by
/// [`dlarf1f_right`]. This is what `dgebrd` does for fewer than 32 columns (its block size).
#[allow(clippy::too_many_arguments)]
fn dgebd2_upper(m: usize, n: usize, a: &mut [f64], lda: usize, d: &mut [f64], e: &mut [f64], tauq: &mut [f64], taup: &mut [f64], work: &mut [f64]) {
    let mut v = vec![0.0f64; n];
    for i in 0..n {
        {
            let col = &mut a[i * lda..];
            let (head, tail) = col.split_at_mut(i + 1);
            tauq[i] = dlarfg_inc(m - i, &mut head[i], tail, 1);
        }
        d[i] = a[i + i * lda];
        if i + 1 < n {
            {
                let (left, right) = a.split_at_mut((i + 1) * lda);
                dlarf1f_left(m - i, n - i - 1, &left[i + i * lda..], 1, tauq[i], &mut right[i..], lda, work);
            }
            let k = n - i - 1;
            taup[i] = if k > 1 {
                let (head, tail) = a.split_at_mut(i + (i + 2) * lda);
                dlarfg_inc(k, &mut head[i + (i + 1) * lda], tail, lda)
            } else {
                0.0
            };
            e[i] = a[i + (i + 1) * lda];
            for (kk, x) in v[..k].iter_mut().enumerate() { *x = a[i + (i + 1 + kk) * lda]; }
            dlarf1f_right(m - i - 1, k, &v[..k], taup[i], &mut a[i + 1 + (i + 1) * lda..], lda, work);
        } else {
            taup[i] = 0.0;
        }
    }
}

/// `dorm2r('L', 'N', m, n, k, A, lda, tau, C, ldc, work)`: `C = Q C` with `Q = H(1) ... H(k)`,
/// the reflectors in the columns of `A` below the diagonal, applied from the last.
#[allow(clippy::too_many_arguments)]
fn dorm2r_ln(m: usize, n: usize, k: usize, a: &[f64], lda: usize, tau: &[f64], c: &mut [f64], ldc: usize, work: &mut [f64]) {
    if m == 0 || n == 0 || k == 0 { return; }
    for i in (0..k).rev() {
        dlarf1f_left(m - i, n, &a[i + i * lda..], 1, tau[i], &mut c[i..], ldc, work);
    }
}

/// `dorml2('R', 'N', m, n, k, A, lda, tau, C, ldc, work)`: `C = C Q` with `Q = H(k) ... H(1)`,
/// the reflectors in the rows of `A` right of the diagonal (step `lda`), applied from the
/// last.
#[allow(clippy::too_many_arguments)]
fn dorml2_rn(m: usize, n: usize, k: usize, a: &[f64], lda: usize, tau: &[f64], c: &mut [f64], ldc: usize, work: &mut [f64]) {
    if m == 0 || n == 0 || k == 0 { return; }
    let mut v = vec![0.0f64; n];
    for i in (0..k).rev() {
        let ni = n - i;
        for (kk, x) in v[..ni].iter_mut().enumerate() { *x = a[i + (i + kk) * lda]; }
        dlarf1f_right(m, ni, &v[..ni], tau[i], &mut c[i * ldc..], ldc, work);
    }
}

/// `dlartg(f, g)` of LAPACK 3.10 and later (dlartg.f90, `safmin` 2^-1022 and `safmax` 2^1022):
/// the rotation with `c f + s g = r`, `-s f + c g = 0`, as `(c, s, r)`.
fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    const SAFMAX: f64 = 4.49423283715579e+307; // 2^1022
    let rtmin = SAFMIN.sqrt();
    let rtmax = (SAFMAX / 2.0).sqrt();
    let f1 = f.abs();
    let g1 = g.abs();
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, sign(1.0, g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let c = f1 / d;
        let r = sign(d, f);
        let s = g / r;
        (c, s, r)
    } else {
        let u = fmin(SAFMAX, fmax(fmax(SAFMIN, f1), g1));
        let fs = f / u;
        let gs = g / u;
        let d = (fs * fs + gs * gs).sqrt();
        let c = fs.abs() / d;
        let r = sign(d, f);
        let s = gs / r;
        (c, s, r * u)
    }
}

/// `dlas2(f, g, h)`: the singular values of `[[f, g], [0, h]]`, as `(min, max)`.
fn dlas2(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let fhmn = fmin(fa, ha);
    let fhmx = fmax(fa, ha);
    if fhmn == 0.0 {
        if fhmx == 0.0 { return (0.0, ga); }
        let q = fmin(fhmx, ga) / fmax(fhmx, ga);
        return (0.0, fmax(fhmx, ga) * (1.0 + q * q).sqrt());
    }
    if ga < fhmx {
        let as_ = 1.0 + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let q = ga / fhmx;
        let au = q * q;
        let c = 2.0 / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == 0.0 {
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = 1.0 + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let p = as_ * au;
            let q = at * au;
            let c = 1.0 / ((1.0 + p * p).sqrt() + (1.0 + q * q).sqrt());
            let s = (fhmn * c) * au;
            (s + s, ga / (c + c))
        }
    }
}

/// `dlasv2(f, g, h)`: the singular value decomposition of `[[f, g], [0, h]]`, as
/// `(ssmin, ssmax, snr, csr, snl, csl)`.
fn dlasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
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
    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        let mut gasmal = true;
        let (mut c1, mut c2, mut c3, mut c4) = (0.0, 0.0, 0.0, 0.0);
        ssmin = 0.0;
        ssmax = 0.0;
        if ga > fa {
            pmax = 2;
            if (fa / ga) < EPS {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > 1.0 { fa / (ga / ha) } else { (fa / ga) * ha };
                c1 = 1.0;
                c3 = ht / gt;
                c4 = 1.0;
                c2 = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == 0.0 {
                if l == 0.0 { t = sign(2.0, ft) * sign(1.0, gt); } else { t = gt / sign(d, ft) + m / t; }
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = (t * t + 4.0).sqrt();
            c2 = 2.0 / l;
            c4 = t / l;
            c1 = (c2 + c4 * m) / a;
            c3 = (ht / ft) * c4 / a;
        }
        clt = c1;
        crt = c2;
        slt = c3;
        srt = c4;
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(1.0, csr) * sign(1.0, csl) * sign(1.0, f),
        2 => sign(1.0, snr) * sign(1.0, csl) * sign(1.0, g),
        _ => sign(1.0, snr) * sign(1.0, snl) * sign(1.0, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(1.0, f) * sign(1.0, h));
    (ssmin, ssmax, snr, csr, snl, csl)
}

/// `dlasr(side, 'V', direct, m, n, c, s, A, lda)`: the plane rotations `(c(j), s(j))` on the
/// rows (`b'L'`) or columns (`b'R'`) `j` and `j + 1` of `A`, forward (`b'F'`) or backward.
#[allow(clippy::too_many_arguments)]
fn dlasr(side: u8, direct: u8, m: usize, n: usize, c: &[f64], s: &[f64], a: &mut [f64], lda: usize) {
    if m == 0 || n == 0 { return; }
    let count = if side == b'L' { m - 1 } else { n - 1 };
    for t in 0..count {
        let j = if direct == b'F' { t } else { count - 1 - t };
        let (ct, st) = (c[j], s[j]);
        if ct == 1.0 && st == 0.0 { continue; }
        if side == b'L' {
            for i in 0..n {
                let temp = a[j + 1 + i * lda];
                a[j + 1 + i * lda] = ct * temp - st * a[j + i * lda];
                a[j + i * lda] = st * temp + ct * a[j + i * lda];
            }
        } else {
            for i in 0..m {
                let temp = a[i + (j + 1) * lda];
                a[i + (j + 1) * lda] = ct * temp - st * a[i + j * lda];
                a[i + j * lda] = st * temp + ct * a[i + j * lda];
            }
        }
    }
}

dispatch! {
    /// `drot(n, x, 1, y, 1, c, s)` (kernel/x86_64/drot.c with drot_microk_haswell-2.c): every
    /// element with fused multiply-adds, `x = c x + (s y)` and `y = c y - (s x)`.
    fn drot_unit = drot_unit_impl(x: &mut [f64], y: &mut [f64], c: f64, s: f64)
}

#[inline(always)]
fn drot_unit_impl(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
        let (x0, y0) = (*xi, *yi);
        *xi = c.mul_add(x0, s * y0);
        *yi = c.mul_add(y0, -(s * x0));
    }
}

dispatch! {
    /// `drot` of two rows `r0 < r1` of the matrix `a` (step `lda`, `n` elements), as the library
    /// computes a step other than 1 (`rot_compute` of kernel/x86_64/drot.c, C that this build
    /// contracts): `x = c x + (s y)` and `y = c y - (s x)` with fused multiply-adds, as with a
    /// step of 1.
    fn drot_rows = drot_rows_impl(n: usize, a: &mut [f64], lda: usize, r0: usize, r1: usize, c: f64, s: f64)
}

#[inline(always)]
fn drot_rows_impl(n: usize, a: &mut [f64], lda: usize, r0: usize, r1: usize, c: f64, s: f64) {
    for k in 0..n {
        let (x, y) = (a[r0 + k * lda], a[r1 + k * lda]);
        a[r0 + k * lda] = c.mul_add(x, s * y);
        a[r1 + k * lda] = c.mul_add(y, -(s * x));
    }
}

/// `drot` of two columns `c0 < c1` of the matrix `a` (`n` elements each, step 1).
fn drot_cols(n: usize, a: &mut [f64], lda: usize, c0: usize, c1: usize, c: f64, s: f64) {
    let (left, right) = a.split_at_mut(c1 * lda);
    drot_unit(&mut left[c0 * lda..c0 * lda + n], &mut right[..n], c, s);
}

fn swap_rows(n: usize, a: &mut [f64], lda: usize, r0: usize, r1: usize) {
    for k in 0..n { a.swap(r0 + k * lda, r1 + k * lda); }
}

fn swap_cols(n: usize, a: &mut [f64], lda: usize, c0: usize, c1: usize) {
    for i in 0..n { a.swap(i + c0 * lda, i + c1 * lda); }
}

/// `dbdsqr('U', n, ncvt, nru, 0, d, e, VT, ldvt, U, ldu, C, 1, work)` (dbdsqr.f): the singular
/// values of the upper bidiagonal matrix `(d, e)` by implicit QR with and without shifts,
/// the right rotations applied to the rows of `VT` ([`dlasr`] from the left, the library's
/// `drot` with a step of `ldvt`) and the left ones to the columns of `U` ([`dlasr`] from the
/// right, `drot` with a step of 1). The values are made positive (a zero becomes +0, a
/// negative one changes the sign of its row of `VT`) and sorted into decreasing order. Returns
/// `info`: 0, or the number of elements of `e` that did not reach zero in `6 n^2` sweeps
/// (then nothing is made positive or sorted). `work` holds `4 n` elements.
#[allow(clippy::too_many_arguments)]
fn dbdsqr_upper(n: usize, ncvt: usize, nru: usize, d: &mut [f64], e: &mut [f64], vt: &mut [f64], ldvt: usize, u: &mut [f64], ldu: usize, work: &mut [f64]) -> usize {
    const MAXITR: usize = 6;
    const HNDRTH: f64 = 0.01;
    const TEN: f64 = 10.0;
    const HNDRD: f64 = 100.0;
    const MEIGTH: f64 = -0.125;
    if n == 0 { return 0; }
    assert!(ncvt > 0 || nru > 0, "dbdsqr without vectors (dlasq1) is not ported");
    // the indices below are those of the Fortran, from 1
    macro_rules! d { ($i:expr) => { d[$i - 1] }; }
    macro_rules! e { ($i:expr) => { e[$i - 1] }; }
    'converged: {
        if n == 1 { break 'converged; }
        let nm1 = n - 1;
        let nm12 = nm1 + nm1;
        let nm13 = nm12 + nm1;
        let mut idir = 0;
        let eps = EPS;
        let unfl = SAFMIN;
        let tolmul = fmax(TEN, fmin(HNDRD, eps.glibc_powf(MEIGTH)));
        let tol = tolmul * eps;
        // tol > 0: the branches of the Fortran for an absolute tolerance are not taken
        let nf = n as f64;
        let mut sminoa = d!(1).abs();
        if sminoa != 0.0 {
            let mut mu = sminoa;
            for i in 2..=n {
                mu = d!(i).abs() * (mu / (mu + e!(i - 1).abs()));
                sminoa = fmin(sminoa, mu);
                if sminoa == 0.0 { break; }
            }
        }
        sminoa /= nf.sqrt();
        let thresh = fmax(tol * sminoa, (MAXITR as f64) * (nf * (nf * unfl)));
        let maxitdivn = MAXITR * n;
        let mut iterdivn = 0;
        let mut iter: isize = -1;
        let mut oldll: isize = -1;
        let mut oldm: isize = -1;
        let mut smin: f64;
        let mut m = n;
        // label 60
        loop {
            if m <= 1 { break 'converged; }
            if iter >= n as isize {
                iter -= n as isize;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    // label 200
                    return (1..n).filter(|&i| e!(i) != 0.0).count();
                }
            }
            let mut smax = d!(m).abs();
            let mut ll = 0usize;
            let mut split = false;
            for lll in 1..m {
                ll = m - lll;
                let abss = d!(ll).abs();
                let abse = e!(ll).abs();
                if abse <= thresh { split = true; break; }
                smax = fmax(fmax(smax, abss), abse);
            }
            if split {
                e!(ll) = 0.0;
                if ll == m - 1 { m -= 1; continue; }
            } else {
                ll = 0;
            }
            ll += 1;
            if ll == m - 1 {
                let (sigmn, sigmx, sinr, cosr, sinl, cosl) = dlasv2(d!(m - 1), e!(m - 1), d!(m));
                d!(m - 1) = sigmx;
                e!(m - 1) = 0.0;
                d!(m) = sigmn;
                if ncvt > 0 { drot_rows(ncvt, vt, ldvt, m - 2, m - 1, cosr, sinr); }
                if nru > 0 { drot_cols(nru, u, ldu, m - 2, m - 1, cosl, sinl); }
                m -= 2;
                continue;
            }
            if ll as isize > oldm || (m as isize) < oldll {
                idir = if d!(ll).abs() >= d!(m).abs() { 1 } else { 2 };
            }
            if idir == 1 {
                if e!(m - 1).abs() <= tol.abs() * d!(m).abs() {
                    e!(m - 1) = 0.0;
                    continue;
                }
                let mut mu = d!(ll).abs();
                smin = mu;
                let mut conv = false;
                for lll in ll..m {
                    if e!(lll).abs() <= tol * mu { e!(lll) = 0.0; conv = true; break; }
                    mu = d!(lll + 1).abs() * (mu / (mu + e!(lll).abs()));
                    smin = fmin(smin, mu);
                }
                if conv { continue; }
            } else {
                if e!(ll).abs() <= tol.abs() * d!(ll).abs() {
                    e!(ll) = 0.0;
                    continue;
                }
                let mut mu = d!(m).abs();
                smin = mu;
                let mut conv = false;
                for lll in (ll..m).rev() {
                    if e!(lll).abs() <= tol * mu { e!(lll) = 0.0; conv = true; break; }
                    mu = d!(lll).abs() * (mu / (mu + e!(lll).abs()));
                    smin = fmin(smin, mu);
                }
                if conv { continue; }
            }
            oldll = ll as isize;
            oldm = m as isize;
            let mut shift;
            if nf * tol * (smin / smax) <= fmax(eps, HNDRTH * tol) {
                shift = 0.0;
            } else {
                let sll;
                if idir == 1 {
                    sll = d!(ll).abs();
                    shift = dlas2(d!(m - 1), e!(m - 1), d!(m)).0;
                } else {
                    sll = d!(m).abs();
                    shift = dlas2(d!(ll), e!(ll), d!(ll + 1)).0;
                }
                if sll > 0.0 {
                    let q = shift / sll;
                    if q * q < eps { shift = 0.0; }
                }
            }
            iter += (m - ll) as isize;
            if shift == 0.0 {
                if idir == 1 {
                    let (mut cs, mut oldcs, mut oldsn) = (1.0, 1.0, 0.0);
                    for i in ll..m {
                        let (c1, sn, r) = dlartg(d!(i) * cs, e!(i));
                        cs = c1;
                        if i > ll { e!(i - 1) = oldsn * r; }
                        let (oc, os, di) = dlartg(oldcs * r, d!(i + 1) * sn);
                        oldcs = oc;
                        oldsn = os;
                        d!(i) = di;
                        work[i - ll] = cs;
                        work[i - ll + nm1] = sn;
                        work[i - ll + nm12] = oldcs;
                        work[i - ll + nm13] = oldsn;
                    }
                    let h = d!(m) * cs;
                    d!(m) = h * oldcs;
                    e!(m - 1) = h * oldsn;
                    let (w1, w2) = work.split_at(nm12);
                    if ncvt > 0 { dlasr(b'L', b'F', m - ll + 1, ncvt, w1, &w1[nm1..], &mut vt[ll - 1..], ldvt); }
                    if nru > 0 { dlasr(b'R', b'F', nru, m - ll + 1, w2, &w2[nm1..], &mut u[(ll - 1) * ldu..], ldu); }
                    if e!(m - 1).abs() <= thresh { e!(m - 1) = 0.0; }
                } else {
                    let (mut cs, mut oldcs, mut oldsn) = (1.0, 1.0, 0.0);
                    for i in (ll + 1..=m).rev() {
                        let (c1, sn, r) = dlartg(d!(i) * cs, e!(i - 1));
                        cs = c1;
                        if i < m { e!(i) = oldsn * r; }
                        let (oc, os, di) = dlartg(oldcs * r, d!(i - 1) * sn);
                        oldcs = oc;
                        oldsn = os;
                        d!(i) = di;
                        work[i - ll - 1] = cs;
                        work[i - ll - 1 + nm1] = -sn;
                        work[i - ll - 1 + nm12] = oldcs;
                        work[i - ll - 1 + nm13] = -oldsn;
                    }
                    let h = d!(ll) * cs;
                    d!(ll) = h * oldcs;
                    e!(ll) = h * oldsn;
                    let (w1, w2) = work.split_at(nm12);
                    if ncvt > 0 { dlasr(b'L', b'B', m - ll + 1, ncvt, w2, &w2[nm1..], &mut vt[ll - 1..], ldvt); }
                    if nru > 0 { dlasr(b'R', b'B', nru, m - ll + 1, w1, &w1[nm1..], &mut u[(ll - 1) * ldu..], ldu); }
                    if e!(ll).abs() <= thresh { e!(ll) = 0.0; }
                }
            } else if idir == 1 {
                let mut f = (d!(ll).abs() - shift) * (sign(1.0, d!(ll)) + shift / d!(ll));
                let mut g = e!(ll);
                for i in ll..m {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i > ll { e!(i - 1) = r; }
                    f = cosr * d!(i) + sinr * e!(i);
                    e!(i) = cosr * e!(i) - sinr * d!(i);
                    g = sinr * d!(i + 1);
                    d!(i + 1) = cosr * d!(i + 1);
                    let (cosl, sinl, r) = dlartg(f, g);
                    d!(i) = r;
                    f = cosl * e!(i) + sinl * d!(i + 1);
                    d!(i + 1) = cosl * d!(i + 1) - sinl * e!(i);
                    if i < m - 1 {
                        g = sinl * e!(i + 1);
                        e!(i + 1) = cosl * e!(i + 1);
                    }
                    work[i - ll] = cosr;
                    work[i - ll + nm1] = sinr;
                    work[i - ll + nm12] = cosl;
                    work[i - ll + nm13] = sinl;
                }
                e!(m - 1) = f;
                let (w1, w2) = work.split_at(nm12);
                if ncvt > 0 { dlasr(b'L', b'F', m - ll + 1, ncvt, w1, &w1[nm1..], &mut vt[ll - 1..], ldvt); }
                if nru > 0 { dlasr(b'R', b'F', nru, m - ll + 1, w2, &w2[nm1..], &mut u[(ll - 1) * ldu..], ldu); }
                if e!(m - 1).abs() <= thresh { e!(m - 1) = 0.0; }
            } else {
                let mut f = (d!(m).abs() - shift) * (sign(1.0, d!(m)) + shift / d!(m));
                let mut g = e!(m - 1);
                for i in (ll + 1..=m).rev() {
                    let (cosr, sinr, r) = dlartg(f, g);
                    if i < m { e!(i) = r; }
                    f = cosr * d!(i) + sinr * e!(i - 1);
                    e!(i - 1) = cosr * e!(i - 1) - sinr * d!(i);
                    g = sinr * d!(i - 1);
                    d!(i - 1) = cosr * d!(i - 1);
                    let (cosl, sinl, r) = dlartg(f, g);
                    d!(i) = r;
                    f = cosl * e!(i - 1) + sinl * d!(i - 1);
                    d!(i - 1) = cosl * d!(i - 1) - sinl * e!(i - 1);
                    if i > ll + 1 {
                        g = sinl * e!(i - 2);
                        e!(i - 2) = cosl * e!(i - 2);
                    }
                    work[i - ll - 1] = cosr;
                    work[i - ll - 1 + nm1] = -sinr;
                    work[i - ll - 1 + nm12] = cosl;
                    work[i - ll - 1 + nm13] = -sinl;
                }
                e!(ll) = f;
                if e!(ll).abs() <= thresh { e!(ll) = 0.0; }
                let (w1, w2) = work.split_at(nm12);
                if ncvt > 0 { dlasr(b'L', b'B', m - ll + 1, ncvt, w2, &w2[nm1..], &mut vt[ll - 1..], ldvt); }
                if nru > 0 { dlasr(b'R', b'B', nru, m - ll + 1, w1, &w1[nm1..], &mut u[(ll - 1) * ldu..], ldu); }
            }
        }
    }
    // label 160: the values made positive, then sorted into decreasing order
    for i in 1..=n {
        if d!(i) == 0.0 { d!(i) = 0.0; }
        if d!(i) < 0.0 {
            d!(i) = -d!(i);
            if ncvt > 0 { dscal(ncvt, -1.0, &mut vt[i - 1..], ldvt); }
        }
    }
    for i in 1..n {
        let mut isub = 1;
        let mut smin = d!(1);
        for j in 2..=n + 1 - i {
            if d!(j) <= smin { isub = j; smin = d!(j); }
        }
        if isub != n + 1 - i {
            d!(isub) = d!(n + 1 - i);
            d!(n + 1 - i) = smin;
            if ncvt > 0 { swap_rows(ncvt, vt, ldvt, isub - 1, n - i); }
            if nru > 0 { swap_cols(nru, u, ldu, isub - 1, n - i); }
        }
    }
    0
}

/// `dlasdq('U', 0, n, ncvt, nru, 0, d, e, VT, ldvt, U, ldu, C, 1, work)`: [`dbdsqr_upper`],
/// then the values sorted into increasing order, each by one swap with the smallest of those
/// after it.
#[allow(clippy::too_many_arguments)]
fn dlasdq_upper(n: usize, ncvt: usize, nru: usize, d: &mut [f64], e: &mut [f64], vt: &mut [f64], ldvt: usize, u: &mut [f64], ldu: usize, work: &mut [f64]) -> usize {
    let info = dbdsqr_upper(n, ncvt, nru, d, e, vt, ldvt, u, ldu, work);
    for i in 0..n {
        let mut isub = i;
        let mut smin = d[i];
        for (j, &dj) in d.iter().enumerate().take(n).skip(i + 1) {
            if dj < smin { isub = j; smin = dj; }
        }
        if isub != i {
            d[isub] = d[i];
            d[i] = smin;
            if ncvt > 0 { swap_rows(ncvt, vt, ldvt, isub, i); }
            if nru > 0 { swap_cols(nru, u, ldu, isub, i); }
        }
    }
    info
}

/// `dbdsdc('U', 'I', n, d, e, U, ldu, VT, ldvt, ...)` for `n <= 25` (dbdsdc.f): for one
/// element `U = SIGN(1, d)`, `VT = 1`, `d = |d|`; otherwise `U` and `VT` set to the identity
/// and [`dlasdq_upper`], then the values sorted into decreasing order by selection (one swap
/// of the vectors per place). Returns `info`.
#[allow(clippy::too_many_arguments)]
fn dbdsdc_upper_i(n: usize, d: &mut [f64], e: &mut [f64], u: &mut [f64], ldu: usize, vt: &mut [f64], ldvt: usize, work: &mut [f64]) -> usize {
    assert!(n <= SMLSIZ);
    if n == 0 { return 0; }
    if n == 1 {
        u[0] = sign(1.0, d[0]);
        vt[0] = 1.0;
        d[0] = d[0].abs();
        return 0;
    }
    for j in 0..n {
        for i in 0..n {
            u[i + j * ldu] = if i == j { 1.0 } else { 0.0 };
            vt[i + j * ldvt] = if i == j { 1.0 } else { 0.0 };
        }
    }
    let info = dlasdq_upper(n, n, n, d, e, vt, ldvt, u, ldu, work);
    for ii in 1..n {
        let i = ii - 1;
        let mut kk = i;
        let mut p = d[i];
        for (j, &dj) in d.iter().enumerate().take(n).skip(ii) {
            if dj > p { kk = j; p = dj; }
        }
        if kk != i {
            d[kk] = d[i];
            d[i] = p;
            swap_cols(n, u, ldu, i, kk);
            swap_rows(n, vt, ldvt, i, kk);
        }
    }
    info
}

/// `dgesdd('S', n, n, A, lda, s, U, ldu, VT, ldvt, work, lwork, iwork, info)` of the LAPACK in
/// OpenBLAS 0.3.34 for a square matrix of order `n <= 25`, with the workspace Armadillo gives
/// (the routine takes the same steps for any workspace it accepts at these orders): `A = U
/// diag(s) VT`, the singular values in decreasing order. Returns `info`: 0; -4 if `A` holds a
/// NaN (nothing is written); a positive count if the bidiagonal QR did not converge.
///
/// An infinity in `A` (and no NaN) is a panic: the routine scales `A` by zero, which makes
/// NaNs, and its `dbdsqr` can then loop for ever (on 5 of 100 random such matrices of orders
/// 1 to 25, `svd_inf` of `validation/openblas/gen_v0334_dense.c`; most of the others end
/// without converging). Armadillo checks for infinities and NaNs before it calls the routine.
///
/// The steps (dgesdd.f): the largest absolute value of `A`; below `sqrt(safmin) / eps` or
/// above its inverse, `A` is scaled to that bound ([`dlascl_g`]) and `s` scaled back at the end.
/// For `n >= 2` (path 5: `m` less than 11/6 of `n`): the bidiagonal reduction
/// ([`dgebd2_upper`], as `dgebrd` below its block size of 32), `U` set to zero, `dbdsdc('U',
/// 'I')` (which hands an order up to 25 to `dlasdq` and `dbdsqr`), then `U = Q U` and
/// `VT = VT P'` (`dormbr`, through `dorm2r` and `dorml2` below their block size). For
/// `n = 1` (path 3, since 1 >= int(11/6)): `dgeqrf`, `dorgqr`, the same on the 1 x 1 `R`, and
/// `U = Q U` by `dgemm`. `A` is left as the routine leaves it (the reflectors).
///
/// An order above 25 is a panic too: there `dbdsdc` takes its divide and conquer (`dlasd0`),
/// which is not ported.
#[allow(clippy::too_many_arguments)]
pub fn dgesdd_s_small(n: usize, a: &mut [f64], lda: usize, s: &mut [f64], u: &mut [f64], ldu: usize, vt: &mut [f64], ldvt: usize) -> i32 {
    assert!(n <= SMLSIZ, "fast_openblas::v0334::lapack::dgesdd_s_small: n = {n} is above 25, where dbdsdc takes its divide and conquer (dlasd0), which is not ported");
    assert!(lda >= n.max(1) && ldu >= n.max(1) && ldvt >= n.max(1), "dgesdd_s_small: a leading dimension below n");
    if n == 0 { return 0; }
    let eps = PREC;
    let smlnum = SAFMIN.sqrt() / eps;
    let bignum = 1.0 / smlnum;
    let anrm = dlange_max(n, n, a, lda);
    if anrm.is_nan() { return -4; }
    assert!(anrm != f64::INFINITY, "fast_openblas::v0334::lapack::dgesdd_s_small: an infinity in A, which dgesdd scales by zero into NaNs, on which its dbdsqr can loop for ever; Armadillo refuses such a matrix before calling it");
    let mut iscl = false;
    if anrm > 0.0 && anrm < smlnum {
        iscl = true;
        dlascl_g(anrm, smlnum, n, n, a, lda);
    } else if anrm > bignum {
        iscl = true;
        dlascl_g(anrm, bignum, n, n, a, lda);
    }
    let mut e = vec![0.0f64; n];
    let mut tauq = vec![0.0f64; n];
    let mut taup = vec![0.0f64; n];
    let mut work = vec![0.0f64; 4 * n];
    let info;
    if n == 1 {
        let mut tau = [0.0f64];
        dgeqrf(1, 1, a, lda, &mut tau);
        let mut r = [a[0]];
        dorgqr(1, 1, 1, a, lda, &tau);
        dgebd2_upper(1, 1, &mut r, 1, s, &mut e, &mut tauq, &mut taup, &mut work);
        info = dbdsdc_upper_i(1, s, &mut e, u, ldu, vt, ldvt, &mut work);
        dorm2r_ln(1, 1, 1, &r, 1, &tauq, u, ldu, &mut work);
        let ur = [u[0]];
        dgemm(b'N', b'N', 1, 1, 1, 1.0, a, lda, &ur, 1, 0.0, u, ldu);
    } else {
        dgebd2_upper(n, n, a, lda, s, &mut e, &mut tauq, &mut taup, &mut work);
        for j in 0..n { for i in 0..n { u[i + j * ldu] = 0.0; } }
        info = dbdsdc_upper_i(n, s, &mut e, u, ldu, vt, ldvt, &mut work);
        dorm2r_ln(n, n, n, a, lda, &tauq, u, ldu, &mut work);
        dorml2_rn(n, n - 1, n - 1, &a[lda..], lda, &taup, &mut vt[ldvt..], ldvt, &mut work);
    }
    if iscl {
        if anrm > bignum { dlascl_g(bignum, anrm, n, 1, s, n); }
        if anrm < smlnum { dlascl_g(smlnum, anrm, n, 1, s, n); }
    }
    info as i32
}
