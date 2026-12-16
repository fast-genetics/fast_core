// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! LAPACK 3.9.0's `dsyevr` as OpenBLAS 0.3.9 bundles it (the reference Fortran, compiled
//! without contraction), for the call GEMMA makes: all eigenvalues and eigenvectors
//! (`JOBZ = 'V'`, `RANGE = 'A'`) from the lower triangle (`UPLO = 'L'`).
use super::dense::{dlansy_max_lower, dormtr_left_lower_notrans, dsytrd_lower, SAFMIN};
use super::stemr::{dstebz, dstein, dstemr};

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
/// When `dstemr` fails (it does, with `INFO` 12 or 22, on some matrices that were scaled up
/// and on some of special form), the routine says nothing and goes on as the original does:
/// `dstebz` finds the eigenvalues of the same tridiagonal matrix by bisection (tolerance
/// `abstol`, times the scale factor when the matrix was scaled), `dstein` the vectors by
/// inverse iteration, and `dormtr` transforms them back. `isuppz` then keeps what `dstemr`
/// left in it, and the value is the `INFO` of `dstein`: the number of vectors that did not
/// converge.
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
    let (mut m, mut info) = (n, 0i32);
    if r.info == 0 {
        dormtr_left_lower_notrans(n, n, a, lda, &tau, z, ldz, lwork - 2 * n);
    } else {
        let abstll = if scaled && abstol > 0.0 { abstol * sigma } else { abstol };
        let (mut iblock, mut isplit, mut ifail) = (vec![0i32; n], vec![0i32; n], vec![0i32; n]);
        let b = dstebz(n, abstll, &d, &e, w, &mut iblock, &mut isplit);
        m = b.m as usize;
        info = dstein(n, &d, &e, m, w, &iblock, &isplit, z, ldz, &mut ifail);
        dormtr_left_lower_notrans(n, m, a, lda, &tau, z, ldz, lwork - 2 * n);
    }
    if scaled {
        let imax = if info == 0 { m } else { (info - 1) as usize };
        super::dscal(imax, 1.0 / sigma, w, 1);
    }
    for j in 0..m.saturating_sub(1) {
        let mut i = usize::MAX;
        let mut tmp1 = w[j];
        for jj in j + 1..m {
            if w[jj] < tmp1 { i = jj; tmp1 = w[jj]; }
        }
        if i != usize::MAX {
            w[i] = w[j];
            w[j] = tmp1;
            for r in 0..n { z.swap(r + i * ldz, r + j * ldz); }
        }
    }
    info
}

/// What [`dsyevr_lower_v2`] returns beside the arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Syevr {
    /// `INFO`: 0, or the number of eigenvectors that did not converge in `dstein`.
    pub info: i32,
    /// `M`, the number of eigenvalues found: the first `m` elements of `w` and columns of `z`
    /// were written. It is `n` for a matrix of numbers; it is smaller (0 in every case of
    /// the key) for some matrices with a NaN, on which the original returns `INFO = 0` all
    /// the same and leaves the rest of `w` and `z` as they were.
    pub m: usize,
}

/// [`dsyevr_lower_v2`] did not compute anything the original computes: on this matrix the
/// original never returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeverReturns;

impl std::fmt::Display for NeverReturns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LAPACK 3.9.0's dsyevr never returns on this matrix: its bisection (dlarrb) moves the end of an interval outwards for ever (the matrix holds a NaN or an infinity)")
    }
}
impl std::error::Error for NeverReturns {}

/// [`dsyevr_lower`] for a matrix of any doubles: NaNs, of either sign and with any payload,
/// and infinities too. The successor of that routine, which is left as it was released.
///
/// * For every matrix on which the original returns, `w`, `z`, `isuppz` and `INFO` are the
///   original's, the sign and the payload of every NaN among them too (on x86-64; see
///   below), and the value says how many eigenvalues were written ([`Syevr::m`]): with a NaN
///   in the matrix the original can return `INFO = 0` and fewer than `n` of them.
/// * For a matrix on which the original never returns, the value is `Err(NeverReturns)`,
///   and `a`, `w`, `z` and `isuppz` hold what had been written up to there. The original has
///   no end where the bisection of `dstemr` (`dlarrb`, and `dlarrj` when `abstol` asks for
///   high relative accuracy) moves an end of an interval outwards and the count of
///   negative pivots there never becomes the one it waits for: those loops have no limit
///   on their steps. The error is returned at the first such step that changes neither
///   the end nor the size of the step: the count is a function of the end alone, so every
///   later step would be that step again (`dlarrb_g`, `dlarrj_g` of `stemr/larr.rs`). The
///   step doubles each time, so that state is reached within some 2,100 steps or the loop
///   ends. This is the case for most matrices of order 3 or more that hold a NaN: of the
///   1,367 matrices of the key the original had not returned on 527 after 3 seconds, and
///   those 527, and no other, give the error. The other loops of the routine were not
///   proved to end on every input with a NaN; no matrix is known on which one does not.
/// * For a matrix of numbers on which [`dsyevr_lower`] returns numbers, both return the
///   same bits (`tests/v039_syevr_v2.rs` holds them to each other on fresh random
///   matrices, and `tests/v039.rs` this routine to the key of the released one).
///
/// What differs from [`dsyevr_lower`]:
///
/// * For a block of order 2 `dstemr` takes its rotation from `dlaev2` as the compiler built
///   it ([`super::syev::dlaev2`]), which decides the NaNs of a 2 x 2 matrix that holds one:
///   for the matrix of four NaNs with a clear sign bit the original's eigenvalues are
///   (-NaN, NaN) and its vectors (NaN, NaN, NaN, -NaN), the released routine's (NaN, NaN)
///   and (-NaN, NaN, NaN, NaN).
/// * In `dlar1v` and in `dlagts` (the solve of `dstein`, which the original falls back to
///   when `dstemr` reports an error) the operations in which two NaNs can meet are written
///   with their operands in the places the compiled original has them
///   (`fast_base::x86`), so that the NaN that comes out is the original's.
/// * `dormtr` transforms the `M` vectors that were found, as the original does, where the
///   released routine transforms `n`.
/// * The loops without an end are left with the error.
///
/// The other operations of the routine are the released ones, whose NaNs are those of the
/// original on every matrix of the key, in the release and in the test profile, without
/// being fixed by the source: which of two NaNs x86-64 keeps follows the place of each
/// operand in the instruction, and that place is the compiler's choice. A NaN in a result
/// that the key does not reach is therefore the original's by that evidence only.
///
/// Off x86-64 the sign of a NaN that an invalid operation makes (`Inf - Inf`, `0 * Inf`) is
/// the processor's, and so is the choice between two NaNs that meet in an operation not
/// written out as above: there the key is compared with every NaN taken as any other, and
/// which results are NaNs, every other bit, `INFO`, `M` and the error are the original's.
///
/// The key is `tests/fixtures/v039_dsyevr_nan.txt`, made by
/// `validation/openblas/make_key_v039_syevr_nan.sh` inside the pinned binary: 1,367
/// matrices of order 1 to 8 and 9, 12, 16, 24 that hold NaNs and infinities.
#[allow(clippy::too_many_arguments)]
pub fn dsyevr_lower_v2(n: usize, a: &mut [f64], lda: usize, abstol: f64, w: &mut [f64], z: &mut [f64], ldz: usize, isuppz: &mut [i32], lwork: usize) -> Result<Syevr, NeverReturns> {
    if n == 0 { return Ok(Syevr { info: 0, m: 0 }); }
    if n == 1 {
        w[0] = a[0];
        z[0] = 1.0;
        isuppz[0] = 1;
        isuppz[1] = 1;
        return Ok(Syevr { info: 0, m: 1 });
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
    let r = super::stemr::dstemr_g(true, n, &mut dd, &mut ee, w, z, ldz, isuppz, tryrac, true).ok_or(NeverReturns)?;
    let (m, info);
    if r.info == 0 {
        m = r.m as usize;
        info = 0;
        dormtr_left_lower_notrans(n, m, a, lda, &tau, z, ldz, lwork - 2 * n);
    } else {
        let abstll = if scaled && abstol > 0.0 { abstol * sigma } else { abstol };
        let (mut iblock, mut isplit, mut ifail) = (vec![0i32; n], vec![0i32; n], vec![0i32; n]);
        let b = dstebz(n, abstll, &d, &e, w, &mut iblock, &mut isplit);
        m = b.m as usize;
        info = super::stemr::dstein_g(n, &d, &e, m, w, &iblock, &isplit, z, ldz, &mut ifail, true);
        dormtr_left_lower_notrans(n, m, a, lda, &tau, z, ldz, lwork - 2 * n);
    }
    if scaled {
        let imax = if info == 0 { m } else { (info - 1) as usize };
        super::dscal(imax, 1.0 / sigma, w, 1);
    }
    for j in 0..m.saturating_sub(1) {
        let mut i = usize::MAX;
        let mut tmp1 = w[j];
        for jj in j + 1..m {
            if w[jj] < tmp1 { i = jj; tmp1 = w[jj]; }
        }
        if i != usize::MAX {
            w[i] = w[j];
            w[j] = tmp1;
            for r in 0..n { z.swap(r + i * ldz, r + j * ldz); }
        }
    }
    Ok(Syevr { info, m })
}
