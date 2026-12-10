// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.9.0's `dsyevr` as OpenBLAS 0.3.9 bundles it (the reference Fortran, compiled
//! without contraction), for the call GEMMA makes: all eigenvalues and eigenvectors
//! (`JOBZ = 'V'`, `RANGE = 'A'`) from the lower triangle (`UPLO = 'L'`).
use super::dense::{dlansy_max_lower, dormtr_left_lower_notrans, dsytrd_lower, SAFMIN};
use super::stemr::dstemr;

/// `DLAMCH('Precision')`: the relative spacing of doubles, 2^-52.
const PREC: f64 = 2.220446049250313e-16;

/// The size of `WORK` that `dsyevr` asks for in answer to a query (`LWORK = -1`), which is
/// what GEMMA then gives it: `(NB + 1) N` with the block size 32 of `dsytrd` and `dormtr`,
/// and at least `26 N`. The size changes the result: it sets the block sizes of the
/// reduction and of the back-transformation.
pub fn dsyevr_lwork(n: usize) -> usize { (33 * n).max(26 * n).max(1) }

/// `DSYEVR('V', 'A', 'L', N, A, LDA, VL, VU, IL, IU, ABSTOL, M, W, Z, LDZ, ISUPPZ, WORK,
/// LWORK, IWORK, LIWORK, INFO)` (dsyevr.f). `a` (`lda` by `n`, by columns) holds the
/// symmetric matrix in its lower triangle and is destroyed; `w` receives the `n` eigenvalues
/// in ascending order, `z` (`ldz` by `n`) the eigenvectors as columns and `isuppz` (`2 n`)
/// the first and last row of the support of each as `dstemr` found them (before the final
/// ordering). `lwork` is the size of the workspace the caller would give (see
/// [`dsyevr_lwork`]); the workspaces themselves are made here. The value is `INFO`.
///
/// The steps: the matrix is scaled when its largest absolute element is outside
/// `[RMIN, RMAX]`; `dsytrd` with the workspace `lwork - 5 n` reduces it to tridiagonal form;
/// `dstemr` finds the eigenvalues and the vectors of the tridiagonal matrix (asked for high
/// relative accuracy only when `abstol <= 2 n eps`); `dormtr` with the workspace
/// `lwork - 2 n` transforms the vectors back; the eigenvalues are scaled back and put in
/// ascending order by selection, each exchange with a `dswap` of the two columns of `z`.
///
/// When `dstemr` fails, the routine goes on with `dstebz` and `dstein`. That path is not
/// here: the function then stops (`panic`), and never gives numbers the library would not.
#[allow(clippy::too_many_arguments)]
pub fn dsyevr_lower(n: usize, a: &mut [f64], lda: usize, abstol: f64, w: &mut [f64], z: &mut [f64], ldz: usize, isuppz: &mut [i32], lwork: usize) -> i32 {
    if n == 0 { return 0; }
    if n == 1 {
        w[0] = a[0];
        z[0] = 1.0;
        isuppz[0] = 1;
        isuppz[1] = 1;
        return 0;
    }
    let smlnum = SAFMIN / PREC;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = { let (x, y) = (bignum.sqrt(), 1.0 / SAFMIN.sqrt().sqrt()); if x < y { x } else { y } };
    let anrm = dlansy_max_lower(n, a, lda);
    let mut sigma = 0.0;
    let mut scaled = false;
    if anrm > 0.0 && anrm < rmin { scaled = true; sigma = rmin / anrm; } else if anrm > rmax { scaled = true; sigma = rmax / anrm; }
    if scaled { for j in 0..n { super::dscal(n - j, sigma, &mut a[j + j * lda..], 1); } }
    let (mut d, mut e, mut tau) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    dsytrd_lower(n, a, lda, &mut d, &mut e, &mut tau, lwork - 5 * n);
    let (mut dd, mut ee) = (d.clone(), e.clone());
    let tryrac = abstol <= 2.0 * n as f64 * PREC;
    let r = dstemr(true, n, &mut dd, &mut ee, w, z, ldz, isuppz, tryrac);
    if r.info != 0 {
        panic!("fast_openblas::v039::dsyevr_lower: dstemr gave INFO = {}; the path through dstebz and dstein is not ported", r.info);
    }
    dormtr_left_lower_notrans(n, n, a, lda, &tau, z, ldz, lwork - 2 * n);
    if scaled { super::dscal(n, 1.0 / sigma, w, 1); }
    for j in 0..n - 1 {
        let mut i = usize::MAX;
        let mut tmp1 = w[j];
        for jj in j + 1..n {
            if w[jj] < tmp1 { i = jj; tmp1 = w[jj]; }
        }
        if i != usize::MAX {
            w[i] = w[j];
            w[j] = tmp1;
            for r in 0..n { z.swap(r + i * ldz, r + j * ldz); }
        }
    }
    0
}
