// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `dstein` of LAPACK 3.9.0 with `dlagtf` and `dlagts`, and OpenBLAS 0.3.9's `idamax`:
//! the eigenvectors of a symmetric tridiagonal matrix by inverse iteration.
use super::auxil::dlarnv;
use super::{fmax, Mat, EPS, EPS_E, IM, IV, M, SAFMIN, V};
use crate::v039::{daxpy, ddot, dnrm2, dscal};

/// `idamax(n, x, 1)` (kernel/x86_64/iamax_sse2.S): the place, counted from 1, of the first
/// element with the largest absolute value; 0 for `n` of 0. The kernel takes the largest
/// absolute value with `maxpd` over four running pairs and then looks for the first
/// element equal to it, so for numbers that are not NaN the result does not depend on the
/// order of its comparisons. With a NaN in `x` the original's result depends on where the
/// NaN meets its running maxima, which changes with the address of the vector; such a
/// vector has no defined result and is not reproduced.
pub fn idamax(n: usize, x: &[f64]) -> i32 {
    if n == 0 { return 0; }
    let mut big = x[0].abs();
    for v in &x[1..n] { if v.abs() > big { big = v.abs(); } }
    for (i, v) in x[..n].iter().enumerate() { if v.abs() == big { return i as i32 + 1; } }
    n as i32
}

/// `DLAGTF(N, A, LAMBDA, B, C, TOL, D, IN, INFO)` (dlagtf.f): factorizes `T - lambda I`
/// for the tridiagonal matrix `T` with the diagonal `a`, the superdiagonal `b` and the
/// subdiagonal `c` as `P L U` by Gaussian elimination with partial pivoting. On return
/// `a` is the diagonal of `U`, `b` its first and `d` its second superdiagonal, `c` holds
/// the multipliers and `in_` the interchanges; `in_[n - 1]` is the first place where a
/// pivot is as small as `max(tol, eps)` asks, or 0.
#[allow(clippy::too_many_arguments)]
pub fn dlagtf(n: i32, a: &mut [f64], lambda: f64, b: &mut [f64], c: &mut [f64], tol: f64, d: &mut [f64], in_: &mut [i32]) {
    let (mut a, mut b, mut c, mut d, mut in_) = (M(a), M(b), M(c), M(d), IM(in_));
    if n <= 0 { return; }
    a[1] -= lambda;
    in_[n] = 0;
    if n == 1 {
        if a[1] == 0.0 { in_[1] = 1; }
        return;
    }
    let eps = EPS_E;
    let tl = fmax(tol, eps);
    let mut scale1 = a[1].abs() + b[1].abs();
    for k in 1..=n - 1 {
        a[k + 1] -= lambda;
        let mut scale2 = c[k].abs() + a[k + 1].abs();
        if k < n - 1 { scale2 += b[k + 1].abs(); }
        let piv1 = if a[k] == 0.0 { 0.0 } else { a[k].abs() / scale1 };
        let piv2;
        if c[k] == 0.0 {
            in_[k] = 0;
            piv2 = 0.0;
            scale1 = scale2;
            if k < n - 1 { d[k] = 0.0; }
        } else {
            piv2 = c[k].abs() / scale2;
            if piv2 <= piv1 {
                in_[k] = 0;
                scale1 = scale2;
                c[k] /= a[k];
                a[k + 1] -= c[k] * b[k];
                if k < n - 1 { d[k] = 0.0; }
            } else {
                in_[k] = 1;
                let mult = a[k] / c[k];
                a[k] = c[k];
                let temp = a[k + 1];
                a[k + 1] = b[k] - mult * temp;
                if k < n - 1 {
                    d[k] = b[k + 1];
                    b[k + 1] = -mult * d[k];
                }
                b[k] = temp;
                c[k] = mult;
            }
        }
        if fmax(piv1, piv2) <= tl && in_[n] == 0 { in_[n] = k; }
    }
    if a[n].abs() <= scale1 * tl && in_[n] == 0 { in_[n] = n; }
}

/// The division of `dlagts` with a perturbed pivot: `temp / ak`, where a pivot that is
/// too small is moved away from zero by `pert`, doubled until the quotient does not
/// overflow.
#[inline(always)]
fn perturbed(mut temp: f64, mut ak: f64, tol: f64, sfmin: f64, bignum: f64) -> f64 {
    let mut pert = tol.abs().copysign(ak);
    loop {
        let absak = ak.abs();
        if absak < 1.0 {
            if absak < sfmin {
                if absak == 0.0 || temp.abs() * sfmin > absak {
                    ak += pert;
                    pert = 2.0 * pert;
                    continue;
                } else {
                    temp *= bignum;
                    ak *= bignum;
                }
            } else if temp.abs() > absak * bignum {
                ak += pert;
                pert = 2.0 * pert;
                continue;
            }
        }
        return temp / ak;
    }
}

/// The division of `dlagts` without perturbation: `None` where it would overflow.
#[inline(always)]
fn guarded(mut temp: f64, mut ak: f64, sfmin: f64, bignum: f64) -> Option<f64> {
    let absak = ak.abs();
    if absak < 1.0 {
        if absak < sfmin {
            if absak == 0.0 || temp.abs() * sfmin > absak { return None; }
            temp *= bignum;
            ak *= bignum;
        } else if temp.abs() > absak * bignum {
            return None;
        }
    }
    Some(temp / ak)
}

/// `DLAGTS(JOB, N, A, B, C, D, IN, Y, TOL, INFO)` (dlagts.f): solves `(T - lambda I) x = y`
/// (`job` 1 and -1) or its transpose (`job` 2 and -2) with the factorization of `dlagtf`;
/// `y` is overwritten by `x`. With a negative `job` a pivot that would make the solution
/// overflow is perturbed, by `tol`, which is computed from the factors and returned when
/// it is not above 0 on entry. Returns `INFO`: 0, or with a positive `job` the place of
/// the pivot at which the solution would overflow.
#[allow(clippy::too_many_arguments)]
pub fn dlagts(job: i32, n: i32, a: &[f64], b: &[f64], c: &[f64], d: &[f64], in_: &[i32], y: &mut [f64], tol: &mut f64) -> i32 {
    let (a, b, c, d, in_) = (V(a), V(b), V(c), V(d), IV(in_));
    let mut y = M(y);
    if job.abs() > 2 || job == 0 { return -1; }
    if n < 0 { return -2; }
    if n == 0 { return 0; }
    let eps = EPS_E;
    let sfmin = SAFMIN;
    let bignum = 1.0 / sfmin;
    if job < 0 && *tol <= 0.0 {
        *tol = a[1].abs();
        if n > 1 { *tol = fmax(fmax(*tol, a[2].abs()), b[1].abs()); }
        for k in 3..=n { *tol = fmax(fmax(fmax(*tol, a[k].abs()), b[k - 1].abs()), d[k - 2].abs()); }
        *tol *= eps;
        if *tol == 0.0 { *tol = eps; }
    }
    if job.abs() == 1 {
        for k in 2..=n {
            if in_[k - 1] == 0 {
                y[k] -= c[k - 1] * y[k - 1];
            } else {
                let temp = y[k - 1];
                y[k - 1] = y[k];
                y[k] = temp - c[k - 1] * y[k];
            }
        }
        for k in (1..=n).rev() {
            let temp = if k <= n - 2 { y[k] - b[k] * y[k + 1] - d[k] * y[k + 2] } else if k == n - 1 { y[k] - b[k] * y[k + 1] } else { y[k] };
            if job == 1 {
                match guarded(temp, a[k], sfmin, bignum) { Some(v) => y[k] = v, None => return k }
            } else {
                y[k] = perturbed(temp, a[k], *tol, sfmin, bignum);
            }
        }
    } else {
        // come to here if JOB = 2 or -2
        for k in 1..=n {
            let temp = if k >= 3 { y[k] - b[k - 1] * y[k - 1] - d[k - 2] * y[k - 2] } else if k == 2 { y[k] - b[k - 1] * y[k - 1] } else { y[k] };
            if job == 2 {
                match guarded(temp, a[k], sfmin, bignum) { Some(v) => y[k] = v, None => return k }
            } else {
                y[k] = perturbed(temp, a[k], *tol, sfmin, bignum);
            }
        }
        for k in (2..=n).rev() {
            if in_[k - 1] == 0 {
                y[k - 1] -= c[k - 1] * y[k];
            } else {
                let temp = y[k - 1];
                y[k - 1] = y[k];
                y[k] = temp - c[k - 1] * y[k];
            }
        }
    }
    0
}

/// `DSTEIN(N, D, E, M, W, IBLOCK, ISPLIT, Z, LDZ, WORK, IWORK, IFAIL, INFO)` (dstein.f):
/// the eigenvectors of the symmetric tridiagonal matrix with the diagonal `d` and the
/// off-diagonal `e` (`n - 1` numbers) for the `m` eigenvalues `w`, by inverse iteration.
/// `w`, `iblock` and `isplit` are as [`super::dstebz`] gives them with the eigenvalues in
/// the order of the blocks. Each vector starts from random numbers (`dlarnv` with the
/// seed (1, 1, 1, 1), which runs on through the call), is iterated at most five times and
/// is made orthogonal to the vectors of the eigenvalues close to its own. `z` (`ldz` by
/// `m`, column-major) receives the vectors, `ifail` the places of those that did not
/// converge. Returns `INFO`, their number. The arguments are not checked, and the
/// workspaces are allocated here.
#[allow(clippy::too_many_arguments)]
pub fn dstein(n: usize, d: &[f64], e: &[f64], m: usize, w: &[f64], iblock: &[i32], isplit: &[i32], z: &mut [f64], ldz: usize, ifail: &mut [i32]) -> i32 {
    const TEN: f64 = 1.0e+1;
    const ODM3: f64 = 1.0e-3;
    const ODM1: f64 = 1.0e-1;
    const MAXITS: i32 = 5;
    const EXTRA: i32 = 2;
    let nu = n;
    let (n, m) = (n as i32, m as i32);
    let (d, e, w, iblock, isplit) = (V(d), V(e), V(w), IV(iblock), IV(isplit));
    let mut ifail = IM(ifail);
    let mut z = Mat { a: z, ld: ldz as i32 };
    let mut info = 0;
    for i in 1..=m { ifail[i] = 0; }
    // quick return if possible
    if n == 0 || m == 0 { return 0; }
    if n == 1 {
        z[(1, 1)] = 1.0;
        return 0;
    }
    // get machine constants
    let eps = EPS;
    // initialize seed for random number generator DLARNV
    let mut iseed = [1i32; 4];
    // the five parts of WORK
    let (mut v1, mut v2, mut v3, mut v4, mut v5) = (vec![0.0f64; nu], vec![0.0f64; nu + 1], vec![0.0f64; nu], vec![0.0f64; nu], vec![0.0f64; nu]);
    let mut iwork = vec![0i32; nu];
    // compute eigenvectors of matrix blocks
    let mut j1 = 1;
    let (mut onenrm, mut ortol, mut dtpcrt, mut gpind, mut xjm) = (0.0f64, 0.0f64, 0.0f64, 0i32, 0.0f64);
    'blocks: for nblk in 1..=iblock[m] {
        // find starting and ending indices of block nblk
        let b1 = if nblk == 1 { 1 } else { isplit[nblk - 1] + 1 };
        let bn = isplit[nblk];
        let blksiz = bn - b1 + 1;
        let bs = blksiz as usize;
        if blksiz != 1 {
            gpind = j1;
            // compute reorthogonalization criterion and stopping criterion
            onenrm = d[b1].abs() + e[b1].abs();
            onenrm = fmax(onenrm, d[bn].abs() + e[bn - 1].abs());
            for i in b1 + 1..=bn - 1 { onenrm = fmax(onenrm, d[i].abs() + e[i - 1].abs() + e[i].abs()); }
            ortol = ODM3 * onenrm;
            dtpcrt = (ODM1 / blksiz as f64).sqrt();
        }
        // loop through eigenvalues of block nblk
        let mut jblk = 0;
        for j in j1..=m {
            if iblock[j] != nblk {
                j1 = j;
                continue 'blocks;
            }
            jblk += 1;
            let mut xj = w[j];
            if blksiz == 1 {
                // skip all the work if the block size is one
                v1[0] = 1.0;
            } else {
                // if eigenvalues j and j-1 are too close, add a relatively small
                // perturbation
                if jblk > 1 {
                    let eps1 = (eps * xj).abs();
                    let pertol = TEN * eps1;
                    let sep = xj - xjm;
                    if sep < pertol { xj = xjm + pertol; }
                }
                let mut its = 0;
                let mut nrmchk = 0;
                // get random starting vector
                dlarnv(2, &mut iseed, blksiz, &mut v1);
                // copy the matrix T so it will not be destroyed in factorization
                v4[..bs].copy_from_slice(&d.0[(b1 - 1) as usize..(b1 - 1) as usize + bs]);
                v2[1..bs].copy_from_slice(&e.0[(b1 - 1) as usize..(b1 - 1) as usize + bs - 1]);
                v3[..bs - 1].copy_from_slice(&e.0[(b1 - 1) as usize..(b1 - 1) as usize + bs - 1]);
                // compute LU factors with partial pivoting ( PT = LU )
                let mut tol = 0.0;
                dlagtf(blksiz, &mut v4, xj, &mut v2[1..], &mut v3, tol, &mut v5, &mut iwork);
                // update iteration count
                let converged = loop {
                    its += 1;
                    if its > MAXITS { break false; }
                    // normalize and scale the righthand side vector Pb
                    let jmax = idamax(bs, &v1);
                    let scl = blksiz as f64 * onenrm * fmax(eps, v4[bs - 1].abs()) / v1[(jmax - 1) as usize].abs();
                    dscal(bs, scl, &mut v1, 1);
                    // solve the system LU = Pb
                    dlagts(-1, blksiz, &v4, &v2[1..], &v3, &v5, &iwork, &mut v1, &mut tol);
                    // reorthogonalize by modified Gram-Schmidt if eigenvalues are close enough
                    if jblk != 1 {
                        if (xj - xjm).abs() > ortol { gpind = j; }
                        if gpind != j {
                            for i in gpind..=j - 1 {
                                let ztr = -ddot(bs, &v1, 1, z.col(b1, i), 1);
                                daxpy(bs, ztr, z.col(b1, i), 1, &mut v1, 1);
                            }
                        }
                    }
                    // check the infinity norm of the iterate
                    let jmax = idamax(bs, &v1);
                    let nrm = v1[(jmax - 1) as usize].abs();
                    // continue for additional iterations after norm reaches stopping criterion
                    if nrm < dtpcrt { continue; }
                    nrmchk += 1;
                    if nrmchk < EXTRA + 1 { continue; }
                    break true;
                };
                // if stopping criterion was not satisfied, update info and store the
                // eigenvector number in array ifail
                if !converged {
                    info += 1;
                    ifail[info] = j;
                }
                // accept iterate as jth eigenvector
                let mut scl = 1.0 / dnrm2(bs, &v1, 1);
                let jmax = idamax(bs, &v1);
                if v1[(jmax - 1) as usize] < 0.0 { scl = -scl; }
                dscal(bs, scl, &mut v1, 1);
            }
            for i in 1..=n { z[(i, j)] = 0.0; }
            for i in 1..=blksiz { z[(b1 + i - 1, j)] = v1[(i - 1) as usize]; }
            // save the shift to check eigenvalue spacing at next iteration
            xjm = xj;
        }
    }
    info
}
