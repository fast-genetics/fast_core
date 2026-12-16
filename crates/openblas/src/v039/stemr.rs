// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The symmetric tridiagonal eigensolvers of LAPACK 3.9.0 as the pinned binary of GEMMA
//! 0.98.5 holds them (OpenBLAS 0.3.9's `lapack-netlib`, compiled by gfortran 7.5.0 for
//! generic x86-64: SSE2 arithmetic, no fused multiply-add), the ones `dsyevr` calls after
//! it has reduced a matrix to tridiagonal form:
//!
//! * [`dstemr`], the MRRR algorithm, for all eigenvalues with or without the eigenvectors,
//!   with its whole call tree (`dlarre`, `dlarrv` and the routines below them, the dqds
//!   algorithm `dlasq2`);
//! * [`dsterf`], the Pal-Walker-Kahan QL and QR iteration, for the eigenvalues alone;
//! * [`dstebz`] and [`dstein`], bisection and inverse iteration, the fallback of `dsyevr`
//!   when `dstemr` fails.
//!
//! Every routine follows its Fortran source statement for statement, with the Fortran
//! names, and gives the bits of the binary. What the result rests on beside the order of
//! operations: gfortran's `MAX(a, b)` and `MIN(a, b)` return `a` unless `b` is larger
//! (smaller) or `a` is a NaN ([`fmax`], [`fmin`]); `LOG` is glibc's (`fast_libm`);
//! `DLAMCH('P')` is 2**-52, `DLAMCH('E')` 2**-53 and `DLAMCH('S')` 2**-1022; and the
//! perturbation of the base representation in `dlarre` comes from `dlarnv` with the seed
//! (1, 1, 1, 1). Arrays are indexed from 1 inside the routines, as in the source; the
//! slices a caller passes start at element 1.
//!
//! The answer key is `tests/fixtures/v039_stemr_*.txt`, made from the binary by
//! `validation/openblas/make_key_v039_stemr.sh`; `tests/v039_stemr.rs` compares every bit.
use fast_libm::Glibc;
use std::ops::{Index, IndexMut};

mod auxil;
mod larr;
mod lasq;
mod stebz;
mod stein;
mod sterf;

pub use auxil::{dlae2, dlaev2, dlanst_m, dlapy2, dlarnv, dlaruv, dlascl_g, dlasrt};
pub use larr::{dlaneg, dlar1v, dlarra, dlarrb, dlarrc_t, dlarre_all, dlarrf, dlarrj, dlarrk, dlarrr, dlarrv, Lar1v};
pub use lasq::{dlasq2, dlasq3, dlasq4, dlasq5, dlasq6, Sq};
pub use stebz::{dlaebz, dstebz, Stebz};
pub use stein::{dlagtf, dlagts, dstein, idamax};
pub(crate) use stein::dstein_g;
pub use sterf::dsterf;

/// `DLAMCH('P')`: the relative machine precision times the base, 2**-52.
pub const EPS: f64 = f64::EPSILON;
/// `DLAMCH('E')`: the relative machine precision, 2**-53.
pub const EPS_E: f64 = f64::EPSILON * 0.5;
/// `DLAMCH('S')`: the safe minimum, 2**-1022.
pub const SAFMIN: f64 = f64::MIN_POSITIVE;
/// `LOG(TWO)`, which the compiler folds to the double nearest to the logarithm of 2.
pub(crate) const LN2: f64 = std::f64::consts::LN_2;

/// Fortran's `LOG`: glibc's `log`.
#[inline]
pub(crate) fn log(x: f64) -> f64 { x.glibc_ln() }

/// Fortran's `INT` of a double as x86-64 computes it (`cvttsd2si`): truncation, and the
/// smallest integer for a NaN or a number out of range.
#[inline]
pub(crate) fn int(x: f64) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x <= -2147483649.0 { i32::MIN } else { x as i32 }
}

/// gfortran 7's `MAX(a, b)`: `b` when it is larger or `a` is a NaN, else `a` (so a NaN in
/// `b` is dropped, and of two zeros the first is returned).
#[inline(always)]
pub fn fmax(a: f64, b: f64) -> f64 { if b > a || a.is_nan() { b } else { a } }

/// gfortran 7's `MIN(a, b)`: `b` when it is smaller or `a` is a NaN, else `a`.
#[inline(always)]
pub fn fmin(a: f64, b: f64) -> f64 { if b < a || a.is_nan() { b } else { a } }

/// A Fortran array of doubles that is read: `v[i]` is element `i`, counted from 1.
#[derive(Clone, Copy)]
pub(crate) struct V<'a>(pub &'a [f64]);
impl Index<i32> for V<'_> {
    type Output = f64;
    #[inline(always)]
    fn index(&self, i: i32) -> &f64 { &self.0[(i - 1) as usize] }
}
impl<'a> V<'a> {
    /// The array from element `i` on, as Fortran passes `A(I)` to a routine.
    #[inline(always)]
    pub fn s(&self, i: i32) -> &'a [f64] { &self.0[(i - 1) as usize..] }
}

/// A Fortran array of doubles that is written: `m[i]` is element `i`, counted from 1.
pub(crate) struct M<'a>(pub &'a mut [f64]);
impl Index<i32> for M<'_> {
    type Output = f64;
    #[inline(always)]
    fn index(&self, i: i32) -> &f64 { &self.0[(i - 1) as usize] }
}
impl IndexMut<i32> for M<'_> {
    #[inline(always)]
    fn index_mut(&mut self, i: i32) -> &mut f64 { &mut self.0[(i - 1) as usize] }
}
impl M<'_> {
    #[inline(always)]
    pub fn s(&self, i: i32) -> &[f64] { &self.0[(i - 1) as usize..] }
    #[inline(always)]
    pub fn m(&mut self, i: i32) -> &mut [f64] { &mut self.0[(i - 1) as usize..] }
}

/// A Fortran array of integers that is read, indexed from 1.
#[derive(Clone, Copy)]
pub(crate) struct IV<'a>(pub &'a [i32]);
impl Index<i32> for IV<'_> {
    type Output = i32;
    #[inline(always)]
    fn index(&self, i: i32) -> &i32 { &self.0[(i - 1) as usize] }
}

/// A Fortran array of integers that is written, indexed from 1.
pub(crate) struct IM<'a>(pub &'a mut [i32]);
impl Index<i32> for IM<'_> {
    type Output = i32;
    #[inline(always)]
    fn index(&self, i: i32) -> &i32 { &self.0[(i - 1) as usize] }
}
impl IndexMut<i32> for IM<'_> {
    #[inline(always)]
    fn index_mut(&mut self, i: i32) -> &mut i32 { &mut self.0[(i - 1) as usize] }
}
impl IM<'_> {
    #[inline(always)]
    pub fn m(&mut self, i: i32) -> &mut [i32] { &mut self.0[(i - 1) as usize..] }
}

/// A Fortran matrix `Z(LDZ, *)`, column-major: `z[(i, j)]` is row `i` of column `j`, both
/// counted from 1.
pub(crate) struct Mat<'a> {
    pub a: &'a mut [f64],
    pub ld: i32,
}
impl Index<(i32, i32)> for Mat<'_> {
    type Output = f64;
    #[inline(always)]
    fn index(&self, (i, j): (i32, i32)) -> &f64 { &self.a[(i - 1) as usize + (j - 1) as usize * self.ld as usize] }
}
impl IndexMut<(i32, i32)> for Mat<'_> {
    #[inline(always)]
    fn index_mut(&mut self, (i, j): (i32, i32)) -> &mut f64 { &mut self.a[(i - 1) as usize + (j - 1) as usize * self.ld as usize] }
}
impl Mat<'_> {
    /// Column `j` from row `i` on, as Fortran passes `Z(I, J)`.
    #[inline(always)]
    pub fn col(&mut self, i: i32, j: i32) -> &mut [f64] { &mut self.a[(i - 1) as usize + (j - 1) as usize * self.ld as usize..] }
    /// Columns `j` and `j + 1`, each from row `i` on.
    #[inline(always)]
    pub fn two(&mut self, i: i32, j: i32) -> (&mut [f64], &mut [f64]) {
        let ld = self.ld as usize;
        let (a, b) = self.a.split_at_mut(j as usize * ld);
        (&mut a[(i - 1) as usize + (j - 1) as usize * ld..], &mut b[(i - 1) as usize..])
    }
}

/// What [`dstemr`] returns beside the arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stemr {
    /// `M`, the number of eigenvalues found.
    pub m: i32,
    /// `TRYRAC` on return: whether the matrix defines its eigenvalues to high relative
    /// accuracy and they were computed so.
    pub tryrac: bool,
    /// `INFO`: 0, or 10 + |info of `dlarre`|, or 20 + |info of `dlarrv`|.
    pub info: i32,
}

/// `DSTEMR(JOBZ, 'A', N, D, E, VL, VU, IL, IU, M, W, Z, LDZ, N, ISUPPZ, TRYRAC, WORK,
/// LWORK, IWORK, LIWORK, INFO)` (dstemr.f): all eigenvalues of the symmetric tridiagonal
/// matrix with the diagonal `d` (`n` numbers) and the off-diagonal `e` (`n - 1` numbers in
/// an array of `n`) and, with `wantz` (`JOBZ = 'V'`), the eigenvectors, by the MRRR
/// algorithm. `w` receives the eigenvalues in ascending order, `z` (`ldz` by `n`,
/// column-major) the vectors and `isuppz` (`2 * n`) the first and the last row of the
/// support of each. `d` and `e` are overwritten as the Fortran routine overwrites them.
/// The workspaces are allocated here.
#[allow(clippy::too_many_arguments)]
pub fn dstemr(wantz: bool, n: usize, d: &mut [f64], e: &mut [f64], w: &mut [f64], z: &mut [f64], ldz: usize, isuppz: &mut [i32], tryrac: bool) -> Stemr {
    match dstemr_g(wantz, n, d, e, w, z, ldz, isuppz, tryrac, false) { Some(r) => r, None => unreachable!() }
}

/// [`dstemr`], and with `any` the routine for a matrix of any doubles, NaNs and infinities
/// too (what [`super::syevr::dsyevr_lower_v2`] calls). With `any`:
///
/// * The value is `None` where the original never returns: its bisection (`dlarrb`, and
///   `dlarrj` with `tryrac`) moves the ends of an interval outwards without a limit on the
///   steps, which has no end when the matrix holds a NaN that reaches it
///   ([`larr::dlarrb_g`]). Nothing that was written to the arrays up to there is taken back.
/// * For `n == 2` with `wantz` the rotation is [`super::syev::dlaev2`], which gives the
///   compiled original's NaNs, their signs and payloads too, where [`dlaev2`] of this
///   module gives it only for numbers.
///
/// For every input on which `dstemr` returns without a NaN among `d[0]`, `e[0]`, `d[1]` at
/// `n == 2`, both are the same routine, bit for bit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dstemr_g(wantz: bool, n: usize, d: &mut [f64], e: &mut [f64], w: &mut [f64], z: &mut [f64], ldz: usize, isuppz: &mut [i32], tryrac: bool, any: bool) -> Option<Stemr> {
    const MINRGP: f64 = 1.0e-3;
    let nu = n;
    let n = n as i32;
    let mut tryrac = tryrac;
    let (d, e, mut w, mut isuppz) = (M(d), M(e), M(w), IM(isuppz));
    let mut z = Mat { a: z, ld: ldz as i32 };
    let mut nsplit = 0;
    // get machine constants
    let safmin = SAFMIN;
    let eps = EPS;
    let smlnum = safmin / eps;
    let bignum = 1.0 / smlnum;
    let rmin = smlnum.sqrt();
    let rmax = fmin(bignum.sqrt(), 1.0 / safmin.sqrt().sqrt());
    let mut m = 0;
    if n == 0 { return Some(Stemr { m, tryrac, info: 0 }); }
    if n == 1 {
        m = 1;
        w[1] = d[1];
        if wantz {
            z[(1, 1)] = 1.0;
            isuppz[1] = 1;
            isuppz[2] = 1;
        }
        return Some(Stemr { m, tryrac, info: 0 });
    }
    if n == 2 {
        let (r1, r2, cs, sn) = if !wantz {
            let (r1, r2) = dlae2(d[1], e[1], d[2]);
            (r1, r2, 0.0, 0.0)
        } else if any {
            super::syev::dlaev2(d[1], e[1], d[2])
        } else {
            dlaev2(d[1], e[1], d[2])
        };
        m += 1;
        w[m] = r2;
        if wantz {
            z[(1, m)] = -sn;
            z[(2, m)] = cs;
            // note: at most one of sn and cs can be zero
            if sn != 0.0 {
                if cs != 0.0 {
                    isuppz[2 * m - 1] = 1;
                    isuppz[2 * m] = 2;
                } else {
                    isuppz[2 * m - 1] = 1;
                    isuppz[2 * m] = 1;
                }
            } else {
                isuppz[2 * m - 1] = 2;
                isuppz[2 * m] = 2;
            }
        }
        m += 1;
        w[m] = r1;
        if wantz {
            z[(1, m)] = cs;
            z[(2, m)] = sn;
            if sn != 0.0 {
                if cs != 0.0 {
                    isuppz[2 * m - 1] = 1;
                    isuppz[2 * m] = 2;
                } else {
                    isuppz[2 * m - 1] = 1;
                    isuppz[2 * m] = 1;
                }
            } else {
                isuppz[2 * m - 1] = 2;
                isuppz[2 * m] = 2;
            }
        }
    } else {
        // continue with general n: the parts of WORK and IWORK
        let mut gers = vec![0.0f64; 2 * nu];
        let mut werr = vec![0.0f64; nu];
        let mut wgap = vec![0.0f64; nu];
        let mut work_d = vec![0.0f64; nu];
        let mut e2 = vec![0.0f64; nu];
        let mut wrk = vec![0.0f64; 6 * nu];
        let mut isplit = vec![0i32; nu];
        let mut iblock = vec![0i32; nu];
        let mut indexw = vec![0i32; nu];
        let mut iwk = vec![0i32; 2 * nu];
        // scale matrix to allowable range, if necessary: the allowable range is related
        // to the pivmin parameter; it is computed within dlarre and used within dlarrv
        // and dlarrj
        let mut scale = 1.0;
        let mut tnrm = dlanst_m(n, d.0, e.0);
        if tnrm > 0.0 && tnrm < rmin {
            scale = rmin / tnrm;
        } else if tnrm > rmax {
            scale = rmax / tnrm;
        }
        if scale != 1.0 {
            crate::v039::dscal(nu, scale, d.0, 1);
            crate::v039::dscal(nu - 1, scale, e.0, 1);
            tnrm *= scale;
        }
        // compute the desired eigenvalues of the tridiagonal after splitting into
        // smaller subblocks if the corresponding off-diagonal elements are small; thresh
        // is the splitting parameter for dlarre: a negative thresh forces the old
        // splitting criterion based on the size of the off-diagonal, a positive thresh
        // switches to splitting which preserves relative accuracy
        let iinfo = if tryrac {
            // test whether the matrix warrants the more expensive relative approach
            dlarrr(n, d.0, e.0)
        } else {
            // the user does not care about relative accurately eigenvalues
            -1
        };
        // set the splitting criterion
        let thresh;
        if iinfo == 0 {
            thresh = eps;
        } else {
            thresh = -eps;
            // relative accuracy is desired but T does not guarantee it
            tryrac = false;
        }
        if tryrac {
            // copy original diagonal, needed to guarantee relative accuracy
            work_d.copy_from_slice(&d.0[..nu]);
        }
        // store the squares of the offdiagonal values of T
        for j in 1..=n - 1 { e2[(j - 1) as usize] = e[j] * e[j]; }
        // set the tolerance parameters for bisection
        let (mut rtol1, mut rtol2);
        if !wantz {
            // dlarre computes the eigenvalues to full precision
            rtol1 = 4.0 * eps;
            rtol2 = 4.0 * eps;
        } else {
            // dlarre computes the eigenvalues to less than full precision: dlarrv will
            // refine the eigenvalue approximations, and we can need less accurate
            // initial bisection in dlarre; note: these settings do only affect the
            // subset case and dlarre
            rtol1 = eps.sqrt();
            rtol2 = fmax(eps.sqrt() * 5.0e-3, 4.0 * eps);
        }
        let (mut wl, mut wu) = (0.0, 0.0);
        let mut pivmin = 0.0;
        let iinfo = dlarre_all(n, &mut wl, &mut wu, d.0, e.0, &mut e2, thresh, &mut nsplit, &mut isplit, &mut m, w.0, &mut werr, &mut wgap, &mut iblock, &mut indexw, &mut gers, &mut pivmin, &mut wrk);
        if iinfo != 0 { return Some(Stemr { m, tryrac, info: 10 + iinfo.abs() }); }
        // note that if range != 'V', dlarre computes bounds on the desired part of the
        // spectrum: all desired eigenvalues are contained in (wl, wu]
        if wantz {
            // compute the desired eigenvectors corresponding to the computed eigenvalues
            let iinfo = larr::dlarrv_g(n, wl, wu, d.0, e.0, pivmin, &isplit, m, 1, m, MINRGP, &mut rtol1, &mut rtol2, w.0, &mut werr, &mut wgap, &iblock, &indexw, &gers, z.a, ldz as i32, isuppz.0, any);
            if iinfo == larr::ENDLESS { return None; }
            if iinfo != 0 { return Some(Stemr { m, tryrac, info: 20 + iinfo.abs() }); }
        } else {
            // dlarre computes eigenvalues of the (shifted) root representation, dlarrv
            // returns the eigenvalues of the unshifted matrix; however, if the
            // eigenvectors are not desired by the user, we need to apply the
            // corresponding shifts from dlarre to obtain the eigenvalues of the original
            // matrix
            for j in 1..=m {
                let itmp = iblock[(j - 1) as usize];
                w[j] += e[isplit[(itmp - 1) as usize]];
            }
        }
        if tryrac {
            // refine computed eigenvalues so that they are relatively accurate with
            // respect to the original matrix T
            let mut ibegin = 1;
            let mut wbegin = 1;
            for jblk in 1..=iblock[(m - 1) as usize] {
                let iend = isplit[(jblk - 1) as usize];
                let in_ = iend - ibegin + 1;
                let mut wend = wbegin - 1;
                // check if any eigenvalues have to be refined in this block
                while wend < m && iblock[wend as usize] == jblk { wend += 1; }
                if wend < wbegin {
                    ibegin = iend + 1;
                    continue;
                }
                let offset = indexw[(wbegin - 1) as usize] - 1;
                let ifirst = indexw[(wbegin - 1) as usize];
                let ilast = indexw[(wend - 1) as usize];
                rtol2 = 4.0 * eps;
                if !larr::dlarrj_g(in_, &work_d[(ibegin - 1) as usize..], &e2[(ibegin - 1) as usize..], ifirst, ilast, rtol2, offset, w.m(wbegin), &mut werr[(wbegin - 1) as usize..], &mut wrk, &mut iwk, pivmin, tnrm, any) { return None; }
                ibegin = iend + 1;
                wbegin = wend + 1;
            }
        }
        // if matrix was scaled, then rescale eigenvalues appropriately
        if scale != 1.0 {
            crate::v039::dscal(m as usize, 1.0 / scale, w.0, 1);
        }
    }
    // if eigenvalues are not in increasing order, then sort them, possibly along with
    // eigenvectors
    if nsplit > 1 || n == 2 {
        if !wantz {
            dlasrt(b'I', m, w.0);
        } else {
            for j in 1..=m - 1 {
                let mut i = 0;
                let mut tmp = w[j];
                for jj in j + 1..=m {
                    if w[jj] < tmp {
                        i = jj;
                        tmp = w[jj];
                    }
                }
                if i != 0 {
                    w[i] = w[j];
                    w[j] = tmp;
                    for k in 1..=n {
                        let t = z[(k, i)];
                        z[(k, i)] = z[(k, j)];
                        z[(k, j)] = t;
                    }
                    isuppz.0.swap((2 * i - 2) as usize, (2 * j - 2) as usize);
                    isuppz.0.swap((2 * i - 1) as usize, (2 * j - 1) as usize);
                }
            }
        }
    }
    Some(Stemr { m, tryrac, info: 0 })
}
