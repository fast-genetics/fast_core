// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `dstebz` of LAPACK 3.9.0 for all eigenvalues in the order of the blocks, and `dlaebz`:
//! the eigenvalues of a symmetric tridiagonal matrix by bisection.
use super::{fmax, fmin, int, log, EPS, IM, LN2, M, SAFMIN, V};

/// `AB(MMAX, 2)` and `NAB(MMAX, 2)` of `dlaebz`: `(ji, jp)` counted from 1.
#[inline(always)]
fn at(mmax: i32, ji: i32, jp: i32) -> usize { (ji - 1) as usize + (jp - 1) as usize * mmax as usize }

/// `DLAEBZ(IJOB, NITMAX, N, MMAX, MINP, NBMIN, ABSTOL, RELTOL, PIVMIN, D, E, E2, NVAL, AB,
/// C, MOUT, NAB, WORK, IWORK, INFO)` (dlaebz.f): the iteration loops of bisection. `ijob`
/// 1 counts the eigenvalues below the ends of the intervals of `ab` into `nab`; 2 bisects
/// the intervals until each is narrower than `max(abstol, pivmin, reltol * max(|a|, |b|))`
/// or `nitmax` steps are made, splitting an interval that holds eigenvalues in both
/// halves; 3 searches, for each interval, the point where the count is `nval`. `ab` and
/// `nab` are `mmax` by 2, column-major; `e2` holds the squares of the off-diagonal;
/// `work` and `iwork` (`mmax` numbers) are used when at least `nbmin` intervals are left
/// and `nbmin` is above 0. Returns `INFO`: the number of intervals that did not converge,
/// or `mmax + 1` when there was no room for an interval.
#[allow(clippy::too_many_arguments)]
pub fn dlaebz(ijob: i32, nitmax: i32, n: i32, mmax: i32, minp: i32, nbmin: i32, abstol: f64, reltol: f64, pivmin: f64, d: &[f64], e2: &[f64], nval: &mut [i32], ab: &mut [f64], c: &mut [f64], mout: &mut i32, nab: &mut [i32], work: &mut [f64], iwork: &mut [i32]) -> i32 {
    const HALF: f64 = 1.0 / 2.0;
    let (d, e2) = (V(d), V(e2));
    let (mut nval, mut c, mut work, mut iwork) = (IM(nval), M(c), M(work), IM(iwork));
    let mut info = 0;
    if !(1..=3).contains(&ijob) { return -1; }
    // initialize NAB
    if ijob == 1 {
        // compute the number of eigenvalues in the initial intervals
        *mout = 0;
        for ji in 1..=minp {
            for jp in 1..=2 {
                let mut tmp1 = d[1] - ab[at(mmax, ji, jp)];
                if tmp1.abs() < pivmin { tmp1 = -pivmin; }
                nab[at(mmax, ji, jp)] = 0;
                if tmp1 <= 0.0 { nab[at(mmax, ji, jp)] = 1; }
                for j in 2..=n {
                    tmp1 = d[j] - e2[j - 1] / tmp1 - ab[at(mmax, ji, jp)];
                    if tmp1.abs() < pivmin { tmp1 = -pivmin; }
                    if tmp1 <= 0.0 { nab[at(mmax, ji, jp)] += 1; }
                }
            }
            *mout = *mout + nab[at(mmax, ji, 2)] - nab[at(mmax, ji, 1)];
        }
        return info;
    }
    // initialize for the loop: kf and kl have the following meaning: intervals 1 to kf-1
    // have converged, intervals kf to kl still need to be refined
    let mut kf = 1;
    let mut kl = minp;
    // if ijob = 2, initialize C; if ijob = 3, use the user-supplied starting point
    if ijob == 2 {
        for ji in 1..=minp { c[ji] = HALF * (ab[at(mmax, ji, 1)] + ab[at(mmax, ji, 2)]); }
    }
    // iteration loop
    for _jit in 1..=nitmax {
        // loop over intervals
        if kl - kf + 1 >= nbmin && nbmin > 0 {
            // begin of parallel version of the loop
            for ji in kf..=kl {
                // compute N(c), the number of eigenvalues less than c
                work[ji] = d[1] - c[ji];
                iwork[ji] = 0;
                if work[ji] <= pivmin {
                    iwork[ji] = 1;
                    work[ji] = fmin(work[ji], -pivmin);
                }
                for j in 2..=n {
                    work[ji] = d[j] - e2[j - 1] / work[ji] - c[ji];
                    if work[ji] <= pivmin {
                        iwork[ji] += 1;
                        work[ji] = fmin(work[ji], -pivmin);
                    }
                }
            }
            if ijob <= 2 {
                // ijob = 2: choose all intervals containing eigenvalues
                let mut klnew = kl;
                for ji in kf..=kl {
                    // insure that N(w) is monotone
                    iwork[ji] = nab[at(mmax, ji, 2)].min(nab[at(mmax, ji, 1)].max(iwork[ji]));
                    // update the queue: add intervals if both halves contain eigenvalues
                    if iwork[ji] == nab[at(mmax, ji, 2)] {
                        // no eigenvalue in the upper interval: just use the lower interval
                        ab[at(mmax, ji, 2)] = c[ji];
                    } else if iwork[ji] == nab[at(mmax, ji, 1)] {
                        // no eigenvalue in the lower interval: just use the upper interval
                        ab[at(mmax, ji, 1)] = c[ji];
                    } else {
                        klnew += 1;
                        if klnew <= mmax {
                            // eigenvalue in both intervals: add the upper to the queue
                            ab[at(mmax, klnew, 2)] = ab[at(mmax, ji, 2)];
                            nab[at(mmax, klnew, 2)] = nab[at(mmax, ji, 2)];
                            ab[at(mmax, klnew, 1)] = c[ji];
                            nab[at(mmax, klnew, 1)] = iwork[ji];
                            ab[at(mmax, ji, 2)] = c[ji];
                            nab[at(mmax, ji, 2)] = iwork[ji];
                        } else {
                            info = mmax + 1;
                        }
                    }
                }
                if info != 0 { return info; }
                kl = klnew;
            } else {
                // ijob = 3: binary search, keep only the interval containing w s.t. N(w) = NVAL
                for ji in kf..=kl {
                    if iwork[ji] <= nval[ji] {
                        ab[at(mmax, ji, 1)] = c[ji];
                        nab[at(mmax, ji, 1)] = iwork[ji];
                    }
                    if iwork[ji] >= nval[ji] {
                        ab[at(mmax, ji, 2)] = c[ji];
                        nab[at(mmax, ji, 2)] = iwork[ji];
                    }
                }
            }
        } else {
            // begin of serial version of the loop
            let mut klnew = kl;
            for ji in kf..=kl {
                // compute N(w), the number of eigenvalues less than w
                let tmp1 = c[ji];
                let mut tmp2 = d[1] - tmp1;
                let mut itmp1 = 0;
                if tmp2 <= pivmin {
                    itmp1 = 1;
                    tmp2 = fmin(tmp2, -pivmin);
                }
                for j in 2..=n {
                    tmp2 = d[j] - e2[j - 1] / tmp2 - tmp1;
                    if tmp2 <= pivmin {
                        itmp1 += 1;
                        tmp2 = fmin(tmp2, -pivmin);
                    }
                }
                if ijob <= 2 {
                    // ijob = 2: choose all intervals containing eigenvalues; insure that
                    // N(w) is monotone
                    itmp1 = nab[at(mmax, ji, 2)].min(nab[at(mmax, ji, 1)].max(itmp1));
                    // update the queue: add intervals if both halves contain eigenvalues
                    if itmp1 == nab[at(mmax, ji, 2)] {
                        ab[at(mmax, ji, 2)] = tmp1;
                    } else if itmp1 == nab[at(mmax, ji, 1)] {
                        ab[at(mmax, ji, 1)] = tmp1;
                    } else if klnew < mmax {
                        // eigenvalue in both intervals: add the upper to the queue
                        klnew += 1;
                        ab[at(mmax, klnew, 2)] = ab[at(mmax, ji, 2)];
                        nab[at(mmax, klnew, 2)] = nab[at(mmax, ji, 2)];
                        ab[at(mmax, klnew, 1)] = tmp1;
                        nab[at(mmax, klnew, 1)] = itmp1;
                        ab[at(mmax, ji, 2)] = tmp1;
                        nab[at(mmax, ji, 2)] = itmp1;
                    } else {
                        return mmax + 1;
                    }
                } else {
                    // ijob = 3: binary search
                    if itmp1 <= nval[ji] {
                        ab[at(mmax, ji, 1)] = tmp1;
                        nab[at(mmax, ji, 1)] = itmp1;
                    }
                    if itmp1 >= nval[ji] {
                        ab[at(mmax, ji, 2)] = tmp1;
                        nab[at(mmax, ji, 2)] = itmp1;
                    }
                }
            }
            kl = klnew;
        }
        // check for convergence
        let mut kfnew = kf;
        for ji in kf..=kl {
            let mut tmp1 = (ab[at(mmax, ji, 2)] - ab[at(mmax, ji, 1)]).abs();
            let mut tmp2 = fmax(ab[at(mmax, ji, 2)].abs(), ab[at(mmax, ji, 1)].abs());
            if tmp1 < fmax(fmax(abstol, pivmin), reltol * tmp2) || nab[at(mmax, ji, 1)] >= nab[at(mmax, ji, 2)] {
                // converged: swap with position kfnew, then increment kfnew
                if ji > kfnew {
                    tmp1 = ab[at(mmax, ji, 1)];
                    tmp2 = ab[at(mmax, ji, 2)];
                    let itmp1 = nab[at(mmax, ji, 1)];
                    let itmp2 = nab[at(mmax, ji, 2)];
                    ab[at(mmax, ji, 1)] = ab[at(mmax, kfnew, 1)];
                    ab[at(mmax, ji, 2)] = ab[at(mmax, kfnew, 2)];
                    nab[at(mmax, ji, 1)] = nab[at(mmax, kfnew, 1)];
                    nab[at(mmax, ji, 2)] = nab[at(mmax, kfnew, 2)];
                    ab[at(mmax, kfnew, 1)] = tmp1;
                    ab[at(mmax, kfnew, 2)] = tmp2;
                    nab[at(mmax, kfnew, 1)] = itmp1;
                    nab[at(mmax, kfnew, 2)] = itmp2;
                    if ijob == 3 {
                        let itmp1 = nval[ji];
                        nval[ji] = nval[kfnew];
                        nval[kfnew] = itmp1;
                    }
                }
                kfnew += 1;
            }
        }
        kf = kfnew;
        // choose midpoints
        for ji in kf..=kl { c[ji] = HALF * (ab[at(mmax, ji, 1)] + ab[at(mmax, ji, 2)]); }
        // if no more intervals to refine, quit
        if kf > kl { break; }
    }
    // converged
    info = (kl + 1 - kf).max(0);
    *mout = kl;
    info
}

/// What [`dstebz`] returns beside the arrays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stebz {
    /// `M`, the number of eigenvalues found.
    pub m: i32,
    /// `NSPLIT`, the number of diagonal blocks.
    pub nsplit: i32,
    /// `INFO`: 0, or 1 when some eigenvalue did not converge (its entry of `iblock` is
    /// negative).
    pub info: i32,
}

/// `DSTEBZ('A', 'B', N, VL, VU, IL, IU, ABSTOL, D, E, M, NSPLIT, W, IBLOCK, ISPLIT, WORK,
/// IWORK, INFO)` (dstebz.f): all eigenvalues of the symmetric tridiagonal matrix with the
/// diagonal `d` and the off-diagonal `e` (`n - 1` numbers) by bisection, to the absolute
/// tolerance `abstol` (when it is not above 0: the precision times the norm of the
/// block). The matrix is split where an off-diagonal element is negligible; `w` receives
/// the eigenvalues block after block, ascending within a block, `iblock` the block of each
/// and `isplit` the last row of each block. `ILAENV(1, 'DSTEBZ')` is 1 in the original, so
/// `dlaebz` takes its serial loop. The workspaces are allocated here.
pub fn dstebz(n: usize, abstol: f64, d: &[f64], e: &[f64], w: &mut [f64], iblock: &mut [i32], isplit: &mut [i32]) -> Stebz {
    const FUDGE: f64 = 2.1;
    const RELFAC: f64 = 2.0;
    const HALF: f64 = 1.0 / 2.0;
    let nu = n;
    let n = n as i32;
    let (d, e) = (V(d), V(e));
    let (mut w, mut iblock, mut isplit) = (M(w), IM(iblock), IM(isplit));
    let mut ncnvrg = false;
    let mut m = 0;
    if n == 0 { return Stebz { m, nsplit: 0, info: 0 }; }
    // get machine constants; NB is the minimum vector length for the vector bisection
    // routine: ILAENV gives 1, which becomes 0
    let safemn = SAFMIN;
    let ulp = EPS;
    let rtoli = ulp * RELFAC;
    let nb = 0;
    // special case when n = 1
    if n == 1 {
        isplit[1] = 1;
        w[1] = d[1];
        iblock[1] = 1;
        return Stebz { m: 1, nsplit: 1, info: 0 };
    }
    // compute splitting points; WORK(1..n) of the source is e2, WORK(n+1..) the intervals
    // and the midpoints of one block, IWORK the counts
    let mut e2_v = vec![0.0f64; nu];
    let mut ab = vec![0.0f64; 2 * nu];
    let mut c = vec![0.0f64; nu];
    let mut nab = vec![0i32; 2 * nu];
    let mut idumma = [0i32; 1];
    let mut work = M(&mut e2_v);
    let mut nsplit = 1;
    work[n] = 0.0;
    let mut pivmin = 1.0;
    for j in 2..=n {
        let tmp1 = e[j - 1] * e[j - 1];
        if (d[j] * d[j - 1]).abs() * (ulp * ulp) + safemn > tmp1 {
            isplit[nsplit] = j - 1;
            nsplit += 1;
            work[j - 1] = 0.0;
        } else {
            work[j - 1] = tmp1;
            pivmin = fmax(pivmin, tmp1);
        }
    }
    isplit[nsplit] = n;
    pivmin *= safemn;
    // RANGE = 'A': compute the norm of the matrix and the absolute tolerance
    let mut tnorm = fmax(d[1].abs() + e[1].abs(), d[n].abs() + e[n - 1].abs());
    for j in 2..=n - 1 { tnorm = fmax(tnorm, d[j].abs() + e[j - 1].abs() + e[j].abs()); }
    let mut atoli = if abstol <= 0.0 { ulp * tnorm } else { abstol };
    let _ = atoli;
    // find eigenvalues: loop over blocks and bisect each
    let mut iend = 0;
    for jb in 1..=nsplit {
        let ioff = iend;
        let ibegin = ioff + 1;
        iend = isplit[jb];
        let in_ = iend - ioff;
        if in_ == 1 {
            // special case: a block of one row
            m += 1;
            w[m] = d[ibegin];
            iblock[m] = jb;
        } else {
            // general case: compute a reasonable Gerschgorin interval for the block
            let mut gu = d[ibegin];
            let mut gl = d[ibegin];
            let mut tmp1 = 0.0;
            for j in ibegin..=iend - 1 {
                let tmp2 = e[j].abs();
                gu = fmax(gu, d[j] + tmp1 + tmp2);
                gl = fmin(gl, d[j] - tmp1 - tmp2);
                tmp1 = tmp2;
            }
            gu = fmax(gu, d[iend] + tmp1);
            gl = fmin(gl, d[iend] - tmp1);
            let bnorm = fmax(gl.abs(), gu.abs());
            gl = gl - FUDGE * bnorm * ulp * in_ as f64 - FUDGE * pivmin;
            gu = gu + FUDGE * bnorm * ulp * in_ as f64 + FUDGE * pivmin;
            // compute the absolute tolerance of the block
            atoli = if abstol <= 0.0 { ulp * fmax(gl.abs(), gu.abs()) } else { abstol };
            // set up the initial interval
            let mmax = in_;
            ab[at(mmax, 1, 1)] = gl;
            ab[at(mmax, 1, 2)] = gu;
            let mut im = 0;
            dlaebz(1, 0, in_, in_, 1, nb, atoli, rtoli, pivmin, d.s(ibegin), work.s(ibegin), &mut idumma, &mut ab, &mut c, &mut im, &mut nab, w.m(m + 1), iblock.m(m + 1));
            let iwoff = m - nab[at(mmax, 1, 1)];
            // compute the eigenvalues
            let itmax = int((log(gu - gl + pivmin) - log(pivmin)) / LN2) + 2;
            let mut iout = 0;
            let iinfo = dlaebz(2, itmax, in_, in_, 1, nb, atoli, rtoli, pivmin, d.s(ibegin), work.s(ibegin), &mut idumma, &mut ab, &mut c, &mut iout, &mut nab, w.m(m + 1), iblock.m(m + 1));
            // copy the eigenvalues into W and IBLOCK, using -1 times the block number for
            // the eigenvalues that did not converge
            for j in 1..=iout {
                let tmp1 = HALF * (ab[at(mmax, j, 1)] + ab[at(mmax, j, 2)]);
                // flag non-convergence
                let ib = if j > iout - iinfo { ncnvrg = true; -jb } else { jb };
                for je in nab[at(mmax, j, 1)] + 1 + iwoff..=nab[at(mmax, j, 2)] + iwoff {
                    w[je] = tmp1;
                    iblock[je] = ib;
                }
            }
            m += im;
        }
    }
    // ORDER = 'B': the eigenvalues stay in the order of the blocks
    Stebz { m, nsplit, info: if ncnvrg { 1 } else { 0 } }
}
