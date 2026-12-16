// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The routines of the MRRR algorithm of LAPACK 3.9.0 that `dstemr` calls when all
//! eigenvalues are wanted: `dlarra`, `dlarrc`, `dlarrk`, `dlarre`, `dlaneg`, `dlarrb`,
//! `dlarrf`, `dlar1v`, `dlarrv`, `dlarrj` and `dlarrr`, operation for operation.
use super::auxil::dlarnv;
use super::lasq::dlasq2;
use super::{fmax, fmin, int, log, Mat, EPS, IM, IV, LN2, M, SAFMIN, V};

/// `DLARRA(N, D, E, E2, SPLTOL, TNRM, NSPLIT, ISPLIT, INFO)` (dlarra.f): sets the
/// off-diagonal elements that are small to zero and records where the matrix splits
/// (`isplit[..nsplit]`, the last index of each block). A negative `spltol` is a threshold
/// relative to `tnrm`, a positive one is relative to the neighbouring diagonal elements.
#[allow(clippy::too_many_arguments)]
pub fn dlarra(n: i32, d: &[f64], e: &mut [f64], e2: &mut [f64], spltol: f64, tnrm: f64, nsplit: &mut i32, isplit: &mut [i32]) {
    let (d, mut e, mut e2, mut isplit) = (V(d), M(e), M(e2), IM(isplit));
    if n <= 0 { return; }
    // compute splitting points
    *nsplit = 1;
    if spltol < 0.0 {
        // criterion based on absolute off-diagonal value
        let tmp1 = spltol.abs() * tnrm;
        for i in 1..=n - 1 {
            let eabs = e[i].abs();
            if eabs <= tmp1 {
                e[i] = 0.0;
                e2[i] = 0.0;
                isplit[*nsplit] = i;
                *nsplit += 1;
            }
        }
    } else {
        // criterion that guarantees relative accuracy
        for i in 1..=n - 1 {
            let eabs = e[i].abs();
            if eabs <= spltol * d[i].abs().sqrt() * d[i + 1].abs().sqrt() {
                e[i] = 0.0;
                e2[i] = 0.0;
                isplit[*nsplit] = i;
                *nsplit += 1;
            }
        }
    }
    isplit[*nsplit] = n;
}

/// `DLARRC('T', N, VL, VU, D, E, PIVMIN, EIGCNT, LCNT, RCNT, INFO)` (dlarrc.f): the number
/// of eigenvalues of the tridiagonal matrix `T` in `(vl, vu]`, by Sturm sequences.
/// Returns `(eigcnt, lcnt, rcnt)`.
pub fn dlarrc_t(n: i32, vl: f64, vu: f64, d: &[f64], e: &[f64]) -> (i32, i32, i32) {
    let (d, e) = (V(d), V(e));
    if n <= 0 { return (0, 0, 0); }
    let mut lcnt = 0;
    let mut rcnt = 0;
    // Sturm sequence count on T
    let mut lpivot = d[1] - vl;
    let mut rpivot = d[1] - vu;
    if lpivot <= 0.0 { lcnt += 1; }
    if rpivot <= 0.0 { rcnt += 1; }
    for i in 1..=n - 1 {
        let tmp = e[i] * e[i];
        lpivot = (d[i + 1] - vl) - tmp / lpivot;
        rpivot = (d[i + 1] - vu) - tmp / rpivot;
        if lpivot <= 0.0 { lcnt += 1; }
        if rpivot <= 0.0 { rcnt += 1; }
    }
    (rcnt - lcnt, lcnt, rcnt)
}

/// `DLARRK(N, IW, GL, GU, D, E2, PIVMIN, RELTOL, W, WERR, INFO)` (dlarrk.f): the
/// eigenvalue number `iw` of a symmetric tridiagonal matrix to suitable accuracy, by
/// bisection on `[gl, gu]`. Returns `(w, werr, info)`; `info` is -1 when the bisection did
/// not converge.
#[allow(clippy::too_many_arguments)]
pub fn dlarrk(n: i32, iw: i32, gl: f64, gu: f64, d: &[f64], e2: &[f64], pivmin: f64, reltol: f64) -> (f64, f64, i32) {
    const FUDGE: f64 = 2.0;
    let (d, e2) = (V(d), V(e2));
    if n <= 0 { return (0.0, 0.0, 0); }
    let eps = EPS;
    let tnorm = fmax(gl.abs(), gu.abs());
    let rtoli = reltol;
    let atoli = FUDGE * 2.0 * pivmin;
    let itmax = int((log(tnorm + pivmin) - log(pivmin)) / LN2).wrapping_add(2);
    let mut info = -1;
    let mut left = gl - FUDGE * tnorm * eps * n as f64 - FUDGE * 2.0 * pivmin;
    let mut right = gu + FUDGE * tnorm * eps * n as f64 + FUDGE * 2.0 * pivmin;
    let mut it = 0;
    loop {
        // check if the interval has converged or the maximum number of iterations is reached
        let mut tmp1 = (right - left).abs();
        let tmp2 = fmax(right.abs(), left.abs());
        if tmp1 < fmax(fmax(atoli, pivmin), rtoli * tmp2) {
            info = 0;
            break;
        }
        if it > itmax { break; }
        // count the number of negative pivots for mid
        it += 1;
        let mid = 0.5 * (left + right);
        let mut negcnt = 0;
        tmp1 = d[1] - mid;
        if tmp1.abs() < pivmin { tmp1 = -pivmin; }
        if tmp1 <= 0.0 { negcnt += 1; }
        for i in 2..=n {
            tmp1 = d[i] - e2[i - 1] / tmp1 - mid;
            if tmp1.abs() < pivmin { tmp1 = -pivmin; }
            if tmp1 <= 0.0 { negcnt += 1; }
        }
        if negcnt >= iw { right = mid; } else { left = mid; }
    }
    // converged or the maximum number of iterations reached
    (0.5 * (left + right), 0.5 * (right - left).abs(), info)
}

/// `DLARRE('A', ...)` (dlarre.f) for all eigenvalues: finds the splitting points of the
/// tridiagonal matrix `T` (`d`, `e`, `e2` the squares of `e`) with the threshold `spltol`
/// and, for each unreduced block, a base representation `T - sigma I = L D L^T` (returned
/// in `d` and `e`, with `sigma` in `e` at the end of the block) and its eigenvalues by the
/// dqds algorithm (`w`, with error bounds `werr` and gaps `wgap`, the block `iblock` and
/// the index within the block `indexw`). `gers` receives the Gerschgorin intervals,
/// `(vl, vu)` their union. `e` has `n` elements; `work` needs `6 * n`. The arguments
/// `RTOL1`, `RTOL2` and `IWORK` of the Fortran routine are used only when not all
/// eigenvalues are wanted and are left out. Returns `INFO`.
#[allow(clippy::too_many_arguments)]
pub fn dlarre_all(n: i32, vl: &mut f64, vu: &mut f64, d: &mut [f64], e: &mut [f64], e2: &mut [f64], spltol: f64, nsplit: &mut i32, isplit: &mut [i32], m: &mut i32, w: &mut [f64], werr: &mut [f64], wgap: &mut [f64], iblock: &mut [i32], indexw: &mut [i32], gers: &mut [f64], pivmin: &mut f64, work: &mut [f64]) -> i32 {
    const HNDRD: f64 = 100.0;
    const PERT: f64 = 8.0;
    const FOURTH: f64 = 0.25;
    const MAXGROWTH: f64 = 64.0;
    const FUDGE: f64 = 2.0;
    const MAXTRY: i32 = 6;
    let (mut d, mut e, mut w, mut werr, mut wgap, mut gers, mut work) = (M(d), M(e), M(w), M(werr), M(wgap), M(gers), M(work));
    let (mut iblock, mut indexw) = (IM(iblock), IM(indexw));
    if n <= 0 { return 0; }
    *m = 0;
    // get machine constants
    let eps = EPS;
    // use bisection to find the extremal eigenvalues to this accuracy
    let rtl = eps.sqrt();
    // treat case of 1x1 matrix for quick return
    if n == 1 {
        *m = 1;
        w[1] = d[1];
        werr[1] = 0.0;
        wgap[1] = 0.0;
        iblock[1] = 1;
        indexw[1] = 1;
        gers[1] = d[1];
        gers[2] = d[1];
        // store the shift for the initial RRR, which is zero in this case
        e[1] = 0.0;
        return 0;
    }
    // general case: tridiagonal matrix of order > 1; init werr, wgap, compute the
    // Gerschgorin intervals and the spectral diameter, and the maximum off-diagonal
    let mut gl = d[1];
    let mut gu = d[1];
    let mut eold = 0.0;
    let mut emax = 0.0;
    e[n] = 0.0;
    for i in 1..=n {
        werr[i] = 0.0;
        wgap[i] = 0.0;
        let eabs = e[i].abs();
        if eabs >= emax { emax = eabs; }
        let tmp1 = eabs + eold;
        gers[2 * i - 1] = d[i] - tmp1;
        gl = fmin(gl, gers[2 * i - 1]);
        gers[2 * i] = d[i] + tmp1;
        gu = fmax(gu, gers[2 * i]);
        eold = eabs;
    }
    // the minimum pivot allowed in the Sturm sequence for T
    *pivmin = SAFMIN * fmax(1.0, emax * emax);
    // compute the spectral diameter, the Gerschgorin bound
    let mut spdiam = gu - gl;
    // compute splitting points
    dlarra(n, d.0, e.0, e2, spltol, spdiam, nsplit, isplit);
    let isplit = IV(isplit);
    let e2 = V(e2);
    // set the interval [vl, vu] that contains all eigenvalues
    *vl = gl;
    *vu = gu;
    // loop over the unreduced blocks
    let mut ibegin = 1;
    let mut wbegin = 1;
    for jblk in 1..=*nsplit {
        let iend = isplit[jblk];
        let in_ = iend - ibegin + 1;
        // 1 x 1 block
        if in_ == 1 {
            *m += 1;
            w[*m] = d[ibegin];
            werr[*m] = 0.0;
            wgap[*m] = 0.0;
            iblock[*m] = jblk;
            indexw[*m] = 1;
            wbegin += 1;
            // e(iend) holds the shift for the initial RRR
            e[iend] = 0.0;
            ibegin = iend + 1;
            continue;
        }
        // blocks of size larger than 1 x 1: e(iend) will hold the shift for the initial RRR
        e[iend] = 0.0;
        // find local outer bounds gl, gu for the block
        gl = d[ibegin];
        gu = d[ibegin];
        for i in ibegin..=iend {
            gl = fmin(gers[2 * i - 1], gl);
            gu = fmax(gers[2 * i], gu);
        }
        // case of dqds: find approximations to the extremal eigenvalues of the block
        let (mut tmp, mut tmp1, iinfo) = dlarrk(in_, 1, gl, gu, d.s(ibegin), e2.s(ibegin), *pivmin, rtl);
        if iinfo != 0 { return -1; }
        let isleft = fmax(gl, tmp - tmp1 - HNDRD * eps * (tmp - tmp1).abs());
        let (t0, t1, iinfo) = dlarrk(in_, in_, gl, gu, d.s(ibegin), e2.s(ibegin), *pivmin, rtl);
        tmp = t0;
        tmp1 = t1;
        if iinfo != 0 { return -1; }
        let isrght = fmin(gu, tmp + tmp1 + HNDRD * eps * (tmp + tmp1).abs());
        // improve the estimate of the spectral diameter
        spdiam = isrght - isleft;
        // decide whether the base representation for the current block L_JBLK D_JBLK
        // L_JBLK^T = T_JBLK - sigma_JBLK I should be on the left or the right end of the
        // current block: the strategy is to shift to the end which is "more populated"
        let indl = 1;
        let indu = in_;
        let mb = in_;
        let wend = wbegin + mb - 1;
        // calculate two points inside the spectrum
        let s1 = isleft + FOURTH * spdiam;
        let s2 = isrght - FOURTH * spdiam;
        // compute the negcount at the 1/4 and 3/4 points
        let (_cnt, cnt1, cnt2) = dlarrc_t(in_, s1, s2, d.s(ibegin), e.s(ibegin));
        let (mut sigma, sgndef);
        if cnt1 - indl >= indu - cnt2 {
            sigma = fmax(isleft, gl);
            sgndef = 1.0;
        } else {
            sigma = fmin(isrght, gu);
            sgndef = -1.0;
        }
        // an initial sigma has been chosen that will be used for computing T - sigma I =
        // L D L^T; define the increment tau of the shift in case the initial shift needs
        // to be refined to obtain a factorization with not too much element growth
        let mut tau = spdiam * eps * n as f64 + 2.0 * *pivmin;
        tau = fmax(tau, 2.0 * eps * sigma.abs());
        let mut found = false;
        for idum in 1..=MAXTRY {
            // compute L D L^T factorization of tridiagonal matrix T - sigma I: store D in
            // work(1:in), L in work(in+1:2*in), and reciprocals of pivots in work(2*in+1:3*in)
            let mut dpivot = d[ibegin] - sigma;
            work[1] = dpivot;
            let mut dmax = work[1].abs();
            let mut j = ibegin;
            for i in 1..=in_ - 1 {
                work[2 * in_ + i] = 1.0 / work[i];
                let tmp = e[j] * work[2 * in_ + i];
                work[in_ + i] = tmp;
                dpivot = (d[j + 1] - sigma) - tmp * e[j];
                work[i + 1] = dpivot;
                dmax = fmax(dmax, dpivot.abs());
                j += 1;
            }
            // check for element growth
            let mut norep = dmax > MAXGROWTH * spdiam;
            if !norep {
                // ensure the definiteness of the representation: all eigenvalues must be
                // on one side of the shift
                for i in 1..=in_ {
                    let tmp = sgndef * work[i];
                    if tmp < 0.0 { norep = true; }
                }
            }
            if norep {
                // note that in the case of irange = allrng, we use the Gerschgorin shift
                // which makes the matrix definite, so we should end up here really only
                // in the case of irange = valrng or indrng
                if idum == MAXTRY - 1 {
                    if sgndef == 1.0 {
                        // the fudged Gerschgorin shift should succeed
                        sigma = gl - FUDGE * spdiam * eps * n as f64 - FUDGE * 2.0 * *pivmin;
                    } else {
                        sigma = gu + FUDGE * spdiam * eps * n as f64 + FUDGE * 2.0 * *pivmin;
                    }
                } else {
                    sigma -= sgndef * tau;
                    tau *= 2.0;
                }
            } else {
                // an initial RRR is found
                found = true;
                break;
            }
        }
        // if the program reaches this point, no base representation could be found in
        // maxtry iterations
        if !found { return 2; }
        // at this point, we have found an initial base representation T - sigma I =
        // L D L^T with not too much element growth: store the shift and D, L
        e[iend] = sigma;
        for i in 1..=in_ { d[ibegin + i - 1] = work[i]; }
        for i in 1..=in_ - 1 { e[ibegin + i - 1] = work[in_ + i]; }
        if mb > 1 {
            // perturb each entry of the base representation by a small (but random)
            // relative amount to overcome difficulties with glued matrices
            let mut iseed = [1i32; 4];
            dlarnv(2, &mut iseed, 2 * in_ - 1, work.m(1));
            for i in 1..=in_ - 1 {
                d[ibegin + i - 1] = d[ibegin + i - 1] * (1.0 + eps * PERT * work[i]);
                e[ibegin + i - 1] = e[ibegin + i - 1] * (1.0 + eps * PERT * work[in_ + i]);
            }
            d[iend] = d[iend] * (1.0 + eps * 4.0 * work[in_]);
        }
        // call dqds to get all eigenvalues: the eigenvalue approximations will be
        // refined when necessary as high relative accuracy is required for the
        // computation of the corresponding eigenvectors; note that dqds finds the
        // eigenvalues of the L D L^T representation of T to high relative accuracy
        let rtol = log(in_ as f64) * 4.0 * eps;
        let mut j = ibegin;
        for i in 1..=in_ - 1 {
            work[2 * i - 1] = d[j].abs();
            work[2 * i] = e[j] * e[j] * work[2 * i - 1];
            j += 1;
        }
        work[2 * in_ - 1] = d[iend].abs();
        work[2 * in_] = 0.0;
        let iinfo = dlasq2(in_, work.0, true);
        if iinfo != 0 {
            // if iinfo = -5 then an index is part of a tight cluster and should be
            // changed; the index is in iwork(1) and the gap is in work(n+1)
            return -5;
        }
        // test that all eigenvalues are positive as expected
        for i in 1..=in_ {
            if work[i] < 0.0 { return -6; }
        }
        if sgndef > 0.0 {
            for i in indl..=indu {
                *m += 1;
                w[*m] = work[in_ - i + 1];
                iblock[*m] = jblk;
                indexw[*m] = i;
            }
        } else {
            for i in indl..=indu {
                *m += 1;
                w[*m] = -work[i];
                iblock[*m] = jblk;
                indexw[*m] = i;
            }
        }
        for i in *m - mb + 1..=*m {
            // the value of rtol below should be the tolerance in dlasq2
            werr[i] = rtol * w[i].abs();
        }
        for i in *m - mb + 1..=*m - 1 {
            // compute the right gap between the intervals
            wgap[i] = fmax(0.0, w[i + 1] - werr[i + 1] - (w[i] + werr[i]));
        }
        wgap[*m] = fmax(0.0, (*vu - sigma) - (w[*m] + werr[*m]));
        // proceed with the next block
        ibegin = iend + 1;
        wbegin = wend + 1;
    }
    0
}

/// `DLANEG(N, D, LLD, SIGMA, PIVMIN, R)` (dlaneg.f): the number of negative pivots of the
/// twisted factorization of `L D L^T - sigma I` with the twist at `r`, the Sturm count. The
/// loops run in blocks of 128 pivots, each repeated with a guard when it ends in a NaN.
pub fn dlaneg(n: i32, d: &[f64], lld: &[f64], sigma: f64, _pivmin: f64, r: i32) -> i32 {
    const BLKLEN: i32 = 128;
    let (d, lld) = (V(d), V(lld));
    let mut negcnt = 0;
    // I) upper part: L D L^T - sigma I = L+ D+ L+^T
    let mut t = -sigma;
    let mut bj = 1;
    while bj <= r - 1 {
        let mut neg1 = 0;
        let bsav = t;
        for j in bj..=(bj + BLKLEN - 1).min(r - 1) {
            let dplus = d[j] + t;
            if dplus < 0.0 { neg1 += 1; }
            let tmp = t / dplus;
            t = tmp * lld[j] - sigma;
        }
        let sawnan = t.is_nan();
        // run a slower version of the above loop if a NaN is detected: a NaN should occur
        // only with a zero pivot after an infinite pivot, in which case tmp = 1 is used
        if sawnan {
            neg1 = 0;
            t = bsav;
            for j in bj..=(bj + BLKLEN - 1).min(r - 1) {
                let dplus = d[j] + t;
                if dplus < 0.0 { neg1 += 1; }
                let mut tmp = t / dplus;
                if tmp.is_nan() { tmp = 1.0; }
                t = tmp * lld[j] - sigma;
            }
        }
        negcnt += neg1;
        bj += BLKLEN;
    }
    // II) lower part: L D L^T - sigma I = U- D- U-^T
    let mut p = d[n] - sigma;
    let mut bj = n - 1;
    while bj >= r {
        let mut neg2 = 0;
        let bsav = p;
        for j in ((bj - BLKLEN + 1).max(r)..=bj).rev() {
            let dminus = lld[j] + p;
            if dminus < 0.0 { neg2 += 1; }
            let tmp = p / dminus;
            p = tmp * d[j] - sigma;
        }
        let sawnan = p.is_nan();
        if sawnan {
            neg2 = 0;
            p = bsav;
            for j in ((bj - BLKLEN + 1).max(r)..=bj).rev() {
                let dminus = lld[j] + p;
                if dminus < 0.0 { neg2 += 1; }
                let mut tmp = p / dminus;
                if tmp.is_nan() { tmp = 1.0; }
                p = tmp * d[j] - sigma;
            }
        }
        negcnt += neg2;
        bj -= BLKLEN;
    }
    // III) twist index: t was shifted by sigma initially
    let gamma = (t + sigma) + p;
    if gamma < 0.0 { negcnt += 1; }
    negcnt
}

/// `DLARRB(N, D, LLD, IFIRST, ILAST, RTOL1, RTOL2, OFFSET, W, WGAP, WERR, WORK, IWORK,
/// PIVMIN, SPDIAM, TWIST, INFO)` (dlarrb.f): refines the eigenvalues `ifirst` to `ilast`
/// of the representation `L D L^T` by bisection (`w[i - offset]` with the error bound
/// `werr[i - offset]`) until an interval is narrower than `rtol1` times its gap or
/// `rtol2` times its larger end, and recomputes the gaps `wgap`. `work` needs `2 * n`
/// numbers and `iwork` `2 * n` integers, indexed by the eigenvalue.
#[allow(clippy::too_many_arguments)]
pub fn dlarrb(n: i32, d: &[f64], lld: &[f64], ifirst: i32, ilast: i32, rtol1: f64, rtol2: f64, offset: i32, w: &mut [f64], wgap: &mut [f64], werr: &mut [f64], work: &mut [f64], iwork: &mut [i32], pivmin: f64, spdiam: f64, twist: i32) {
    dlarrb_g(n, d, lld, ifirst, ilast, rtol1, rtol2, offset, w, wgap, werr, work, iwork, pivmin, spdiam, twist, false);
}

/// [`dlarrb`], and with `guard` the same routine that ends where the original does not.
/// Before it bisects, the original moves each end of an interval outwards, by a step that
/// doubles, until the count of negative pivots there (`dlaneg`) is the one it wants, and has
/// no limit on the number of steps: where the count never becomes that one (it is the same
/// for every end when the representation or the interval holds a NaN) the original never
/// returns. With `guard` the routine returns `false` at the first step that leaves the end
/// and the step as they were, bit for bit: every later step would repeat it, because the
/// count is a function of the end alone. The step doubles, so it is an infinity, a zero or a
/// NaN after at most 2,100 steps, and one or two steps later the end no longer changes: with
/// `guard` each of these loops ends. The value is `true` where the original returns, and
/// then everything is as without `guard`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlarrb_g(n: i32, d: &[f64], lld: &[f64], ifirst: i32, ilast: i32, rtol1: f64, rtol2: f64, offset: i32, w: &mut [f64], wgap: &mut [f64], werr: &mut [f64], work: &mut [f64], iwork: &mut [i32], pivmin: f64, spdiam: f64, twist: i32, guard: bool) -> bool {
    let (mut w, mut wgap, mut werr, mut work, mut iwork) = (M(w), M(wgap), M(werr), M(work), IM(iwork));
    if n <= 0 { return true; }
    let maxitr = int((log(spdiam + pivmin) - log(pivmin)) / LN2).wrapping_add(2);
    let mnwdth = 2.0 * pivmin;
    let mut r = twist;
    if r < 1 || r > n { r = n; }
    // initialize unconverged intervals in [work(2*i-1), work(2*i)]: the Sturm count
    // count(work(2*i-1)) is arranged to be i-1, while count(work(2*i)) is stored in
    // iwork(2*i); the integer iwork(2*i-1) for an unconverged interval is set to the index
    // of the next unconverged interval, and is -1 or 0 for a converged interval: thus a
    // linked list of unconverged intervals is set up
    let mut i1 = ifirst;
    // the number of unconverged intervals
    let mut nint = 0;
    // the last unconverged interval found
    let mut prev = 0;
    let mut rgap = wgap[i1 - offset];
    for i in i1..=ilast {
        let k = 2 * i;
        let ii = i - offset;
        let mut left = w[ii] - werr[ii];
        let mut right = w[ii] + werr[ii];
        let lgap = rgap;
        rgap = wgap[ii];
        let gap = fmin(lgap, rgap);
        // make sure that [left, right] contains the desired eigenvalue: compute the
        // negcount at the left end of the interval and move it out if needed
        let mut back = werr[ii];
        let mut negcnt;
        loop {
            negcnt = dlaneg(n, d, lld, left, pivmin, r);
            if negcnt > i - 1 {
                let was = (left.to_bits(), back.to_bits());
                left -= back;
                back *= 2.0;
                if guard && was == (left.to_bits(), back.to_bits()) { return false; }
            } else {
                break;
            }
        }
        // the same at the right end
        back = werr[ii];
        loop {
            negcnt = dlaneg(n, d, lld, right, pivmin, r);
            if negcnt < i {
                let was = (right.to_bits(), back.to_bits());
                right += back;
                back *= 2.0;
                if guard && was == (right.to_bits(), back.to_bits()) { return false; }
            } else {
                break;
            }
        }
        let width = 0.5 * (left - right).abs();
        let tmp = fmax(left.abs(), right.abs());
        let cvrgd = fmax(rtol1 * gap, rtol2 * tmp);
        if width <= cvrgd || width <= mnwdth {
            // this interval has already converged and does not need refinement (note
            // that the gaps might change through refining the eigenvalues, however, they
            // can only get bigger): remove it from the list
            iwork[k - 1] = -1;
            // make sure that i1 always points to the first unconverged interval
            if i == i1 && i < ilast { i1 = i + 1; }
            if prev >= i1 && i <= ilast { iwork[2 * prev - 1] = i + 1; }
        } else {
            // unconverged interval found
            prev = i;
            nint += 1;
            iwork[k - 1] = i + 1;
            iwork[k] = negcnt;
        }
        work[k - 1] = left;
        work[k] = right;
    }
    // do while (nint > 0), i.e. there are still unconverged intervals, and while
    // (iter < maxitr)
    let mut iter = 0;
    loop {
        prev = i1 - 1;
        let mut i = i1;
        let olnint = nint;
        for _ip in 1..=olnint {
            let k = 2 * i;
            let ii = i - offset;
            let rgap = wgap[ii];
            let mut lgap = rgap;
            if ii > 1 { lgap = wgap[ii - 1]; }
            let gap = fmin(lgap, rgap);
            let next = iwork[k - 1];
            let left = work[k - 1];
            let right = work[k];
            let mid = 0.5 * (left + right);
            // semiwidth of interval
            let width = right - mid;
            let tmp = fmax(left.abs(), right.abs());
            let cvrgd = fmax(rtol1 * gap, rtol2 * tmp);
            if width <= cvrgd || width <= mnwdth || iter == maxitr {
                // reduce the number of unconverged intervals
                nint -= 1;
                // mark the interval as converged
                iwork[k - 1] = 0;
                if i1 == i {
                    i1 = next;
                } else if prev >= i1 {
                    // prev holds the last unconverged interval previously examined
                    iwork[2 * prev - 1] = next;
                }
                i = next;
                continue;
            }
            prev = i;
            // perform one bisection step
            let negcnt = dlaneg(n, d, lld, mid, pivmin, r);
            if negcnt <= i - 1 { work[k - 1] = mid; } else { work[k] = mid; }
            i = next;
        }
        iter += 1;
        if !(nint > 0 && iter <= maxitr) { break; }
    }
    // at this point, all the intervals have converged
    for i in ifirst..=ilast {
        let k = 2 * i;
        let ii = i - offset;
        // all intervals marked by '0' have been refined
        if iwork[k - 1] == 0 {
            w[ii] = 0.5 * (work[k - 1] + work[k]);
            werr[ii] = work[k] - w[ii];
        }
    }
    for i in ifirst + 1..=ilast {
        let ii = i - offset;
        wgap[ii - 1] = fmax(0.0, w[ii] - werr[ii] - w[ii - 1] - werr[ii - 1]);
    }
    true
}

/// `DLARRJ(N, D, E2, IFIRST, ILAST, RTOL, OFFSET, W, WERR, WORK, IWORK, PIVMIN, SPDIAM,
/// INFO)` (dlarrj.f): refines the eigenvalues `ifirst` to `ilast` of the tridiagonal
/// matrix `T` (`d` and the squares `e2` of its off-diagonal) by bisection, to the relative
/// accuracy `rtol`.
#[allow(clippy::too_many_arguments)]
pub fn dlarrj(n: i32, d: &[f64], e2: &[f64], ifirst: i32, ilast: i32, rtol: f64, offset: i32, w: &mut [f64], werr: &mut [f64], work: &mut [f64], iwork: &mut [i32], pivmin: f64, spdiam: f64) {
    dlarrj_g(n, d, e2, ifirst, ilast, rtol, offset, w, werr, work, iwork, pivmin, spdiam, false);
}

/// [`dlarrj`], and with `guard` the same routine that ends where the original does not: its
/// two loops that move an end of an interval outwards have no limit either, and with
/// `guard` the routine returns `false` at the first step that changes neither the end nor
/// the factor of the step (see [`dlarrb_g`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlarrj_g(n: i32, d: &[f64], e2: &[f64], ifirst: i32, ilast: i32, rtol: f64, offset: i32, w: &mut [f64], werr: &mut [f64], work: &mut [f64], iwork: &mut [i32], pivmin: f64, spdiam: f64, guard: bool) -> bool {
    let (d, e2) = (V(d), V(e2));
    let (mut w, mut werr, mut work, mut iwork) = (M(w), M(werr), M(work), IM(iwork));
    if n <= 0 { return true; }
    let maxitr = int((log(spdiam + pivmin) - log(pivmin)) / LN2).wrapping_add(2);
    // the Sturm count of T at s
    let count = |s: f64| -> i32 {
        let mut cnt = 0;
        let mut dplus = d[1] - s;
        if dplus < 0.0 { cnt += 1; }
        for j in 2..=n {
            dplus = d[j] - s - e2[j - 1] / dplus;
            if dplus < 0.0 { cnt += 1; }
        }
        cnt
    };
    // initialize unconverged intervals in [work(2*i-1), work(2*i)], as a linked list
    // (see dlarrb)
    let mut i1 = ifirst;
    let i2 = ilast;
    let mut nint = 0;
    let mut prev = 0;
    for i in i1..=i2 {
        let k = 2 * i;
        let ii = i - offset;
        let mut left = w[ii] - werr[ii];
        let mid = w[ii];
        let mut right = w[ii] + werr[ii];
        let width = right - mid;
        let tmp = fmax(left.abs(), right.abs());
        // the following test prevents the test of converged intervals
        if width < rtol * tmp {
            // this interval has already converged and does not need refinement: remove
            // it from the list
            iwork[k - 1] = -1;
            // make sure that i1 always points to the first unconverged interval
            if i == i1 && i < i2 { i1 = i + 1; }
            if prev >= i1 && i <= i2 { iwork[2 * prev - 1] = i + 1; }
        } else {
            // unconverged interval found
            prev = i;
            // make sure that [left, right] contains the desired eigenvalue
            let mut fac = 1.0f64;
            let mut cnt;
            loop {
                cnt = count(left);
                if cnt > i - 1 {
                    let was = (left.to_bits(), fac.to_bits());
                    left -= werr[ii] * fac;
                    fac *= 2.0;
                    if guard && was == (left.to_bits(), fac.to_bits()) { return false; }
                } else {
                    break;
                }
            }
            fac = 1.0;
            loop {
                cnt = count(right);
                if cnt < i {
                    let was = (right.to_bits(), fac.to_bits());
                    right += werr[ii] * fac;
                    fac *= 2.0;
                    if guard && was == (right.to_bits(), fac.to_bits()) { return false; }
                } else {
                    break;
                }
            }
            nint += 1;
            iwork[k - 1] = i + 1;
            iwork[k] = cnt;
        }
        work[k - 1] = left;
        work[k] = right;
    }
    let savi1 = i1;
    // do while (nint > 0), i.e. there are still unconverged intervals, and while
    // (iter < maxitr)
    let mut iter = 0;
    loop {
        prev = i1 - 1;
        let mut i = i1;
        let olnint = nint;
        for _p in 1..=olnint {
            let k = 2 * i;
            let next = iwork[k - 1];
            let left = work[k - 1];
            let right = work[k];
            let mid = 0.5 * (left + right);
            // semiwidth of interval
            let width = right - mid;
            let tmp = fmax(left.abs(), right.abs());
            if width < rtol * tmp || iter == maxitr {
                // reduce the number of unconverged intervals
                nint -= 1;
                // mark the interval as converged
                iwork[k - 1] = 0;
                if i1 == i {
                    i1 = next;
                } else if prev >= i1 {
                    // prev holds the last unconverged interval previously examined
                    iwork[2 * prev - 1] = next;
                }
                i = next;
                continue;
            }
            prev = i;
            // perform one bisection step
            let cnt = count(mid);
            if cnt <= i - 1 { work[k - 1] = mid; } else { work[k] = mid; }
            i = next;
        }
        iter += 1;
        if !(nint > 0 && iter <= maxitr) { break; }
    }
    // at this point, all the intervals have converged
    for i in savi1..=ilast {
        let k = 2 * i;
        let ii = i - offset;
        // all intervals marked by '0' have been refined
        if iwork[k - 1] == 0 {
            w[ii] = 0.5 * (work[k - 1] + work[k]);
            werr[ii] = work[k] - w[ii];
        }
    }
    true
}

/// `DLARRR(N, D, E, INFO)` (dlarrr.f): tests whether the tridiagonal matrix warrants
/// expensive computations that guarantee high relative accuracy in the eigenvalues.
/// Returns `INFO`: 0 when the matrix is scaled diagonally dominant (the relative accuracy
/// is preserved), 1 when it is not.
pub fn dlarrr(n: i32, d: &[f64], e: &[f64]) -> i32 {
    const RELCOND: f64 = 0.999;
    let (d, e) = (V(d), V(e));
    if n <= 0 { return 0; }
    let smlnum = SAFMIN / EPS;
    let rmin = smlnum.sqrt();
    // tests for relative accuracy: test for scaled diagonal dominance, scale the
    // diagonal entries to one and check whether the sum of the off-diagonals is less
    // than one; the sdd relative error bounds have a 1/(1 - 2*x) factor in them, x =
    // max(offdig + offdig2), so when x is close to 1/2, no relative accuracy is promised
    let mut offdig = 0.0;
    let mut tmp = d[1].abs().sqrt();
    if tmp < rmin { return 1; }
    for i in 2..=n {
        let tmp2 = d[i].abs().sqrt();
        if tmp2 < rmin { return 1; }
        let offdig2 = e[i - 1].abs() / (tmp * tmp2);
        if offdig + offdig2 >= RELCOND { return 1; }
        tmp = tmp2;
        offdig = offdig2;
    }
    0
}

/// `DLARRF(N, D, L, LD, CLSTRT, CLEND, W, WGAP, WERR, SPDIAM, CLGAPL, CLGAPR, PIVMIN,
/// SIGMA, DPLUS, LPLUS, WORK, INFO)` (dlarrf.f): given the representation `L D L^T` and the
/// cluster of its eigenvalues `clstrt` to `clend`, finds a shift `sigma` close to the
/// cluster and the new representation `L(+) D(+) L(+)^T = L D L^T - sigma I` (`dplus`,
/// `lplus`) in which the cluster is relatively isolated. `work` needs `2 * n`. Returns
/// `INFO`, 1 when no representation with acceptable element growth was found.
#[allow(clippy::too_many_arguments)]
pub fn dlarrf(n: i32, d: &[f64], l: &[f64], ld: &[f64], clstrt: i32, clend: i32, w: &[f64], wgap: &[f64], werr: &[f64], spdiam: f64, clgapl: f64, clgapr: f64, pivmin: f64, sigma: &mut f64, dplus: &mut [f64], lplus: &mut [f64], work: &mut [f64]) -> i32 {
    const QUART: f64 = 0.25;
    const MAXGROWTH1: f64 = 8.0;
    const MAXGROWTH2: f64 = 8.0;
    const KTRYMAX: i32 = 1;
    const SLEFT: i32 = 1;
    const SRIGHT: i32 = 2;
    let (d, l, ld, w, wgap, werr) = (V(d), V(l), V(ld), V(w), V(wgap), V(werr));
    let (mut dplus, mut lplus, mut work) = (M(dplus), M(lplus), M(work));
    if n <= 0 { return 0; }
    let fact = (1i32 << KTRYMAX) as f64;
    let eps = EPS;
    let shift;
    let mut forcer = false;
    // note that we cannot guarantee that for any of the shifts tried, the factorization
    // has a small or even moderate element growth: there could be Ritz values at both
    // ends of the cluster and despite backing off, there are examples where all
    // factorizations tried (in IEEE mode, allowing zero pivots & infinities) have INFINITE
    // element growth; for this reason, we should use PIVMIN in this subroutine so that
    // at least the L D L^T factorization exists: it can be checked afterwards whether
    // the element growth caused bad residuals/orthogonality
    let nofail = false;
    // compute the average gap length of the cluster
    let clwdth = (w[clend] - w[clstrt]).abs() + werr[clend] + werr[clstrt];
    let avgap = clwdth / (clend - clstrt) as f64;
    let mingap = fmin(clgapl, clgapr);
    // initial values for shifts to both ends of the cluster
    let mut lsigma = fmin(w[clstrt], w[clend]) - werr[clstrt];
    let mut rsigma = fmax(w[clstrt], w[clend]) + werr[clend];
    // use a small fudge to make sure that we really shift to the outside
    lsigma -= lsigma.abs() * 4.0 * eps;
    rsigma += rsigma.abs() * 4.0 * eps;
    // compute upper bounds for how much to back off the initial shifts
    let ldmax = QUART * mingap + 2.0 * pivmin;
    let rdmax = QUART * mingap + 2.0 * pivmin;
    let mut ldelta = fmax(avgap, wgap[clstrt]) / fact;
    let mut rdelta = fmax(avgap, wgap[clend - 1]) / fact;
    // initialize the record of the best representation found
    let s = SAFMIN;
    let mut smlgrowth = 1.0 / s;
    let fail = (n - 1) as f64 * mingap / (spdiam * eps);
    let fail2 = (n - 1) as f64 * mingap / (spdiam * eps.sqrt());
    let mut bestshift = lsigma;
    // while (ktry <= ktrymax)
    let mut ktry = 0;
    let growthbound = MAXGROWTH1 * spdiam;
    loop {
        // 5
        let mut sawnan1 = false;
        let mut sawnan2 = false;
        // ensure that we do not back off too much of the initial shifts
        ldelta = fmin(ldmax, ldelta);
        rdelta = fmin(rdmax, rdelta);
        // compute the element growth when shifting to both ends of the cluster; accept
        // the shift if there is no element growth at one of the two ends
        // left end
        let mut s = -lsigma;
        dplus[1] = d[1] + s;
        if dplus[1].abs() < pivmin {
            dplus[1] = -pivmin;
            // need to set sawnan1 because refined RRR test should not be used in this case
            sawnan1 = true;
        }
        let mut max1 = dplus[1].abs();
        for i in 1..=n - 1 {
            lplus[i] = ld[i] / dplus[i];
            s = s * lplus[i] * l[i] - lsigma;
            dplus[i + 1] = d[i + 1] + s;
            if dplus[i + 1].abs() < pivmin {
                dplus[i + 1] = -pivmin;
                sawnan1 = true;
            }
            max1 = fmax(max1, dplus[i + 1].abs());
        }
        sawnan1 = sawnan1 || max1.is_nan();
        if forcer || (max1 <= growthbound && !sawnan1) {
            *sigma = lsigma;
            shift = SLEFT;
            break;
        }
        // right end
        s = -rsigma;
        work[1] = d[1] + s;
        if work[1].abs() < pivmin {
            work[1] = -pivmin;
            sawnan2 = true;
        }
        let mut max2 = work[1].abs();
        for i in 1..=n - 1 {
            work[n + i] = ld[i] / work[i];
            s = s * work[n + i] * l[i] - rsigma;
            work[i + 1] = d[i + 1] + s;
            if work[i + 1].abs() < pivmin {
                work[i + 1] = -pivmin;
                sawnan2 = true;
            }
            max2 = fmax(max2, work[i + 1].abs());
        }
        sawnan2 = sawnan2 || max2.is_nan();
        if forcer || (max2 <= growthbound && !sawnan2) {
            *sigma = rsigma;
            shift = SRIGHT;
            break;
        }
        // if we are at this point, both shifts led to too much element growth
        if !(sawnan1 && sawnan2) {
            // record the better of the two shifts (provided it did not lead to NaN)
            let mut indx = 0;
            if !sawnan1 {
                indx = 1;
                if max1 <= smlgrowth {
                    smlgrowth = max1;
                    bestshift = lsigma;
                }
            }
            if !sawnan2 {
                if sawnan1 || max2 <= max1 { indx = 2; }
                if max2 <= smlgrowth {
                    smlgrowth = max2;
                    bestshift = rsigma;
                }
            }
            // if we are here, both the left and the right shift led to element growth:
            // if the element growth is moderate, then we may still accept the shift,
            // provided the refined RRR test succeeds; this test must be performed
            // before the next section which changes the shifts lsigma and rsigma
            let dorrr1 = clwdth < mingap / 128.0 && fmin(max1, max2) < fail2 && !sawnan1 && !sawnan2;
            if dorrr1 {
                if indx == 1 {
                    let mut tmp = dplus[n].abs();
                    let mut znm2 = 1.0;
                    let mut prod = 1.0;
                    let mut oldp = 1.0;
                    for i in (1..=n - 1).rev() {
                        if prod <= eps {
                            prod = ((dplus[i + 1] * work[n + i + 1]) / (dplus[i] * work[n + i])) * oldp;
                        } else {
                            prod *= work[n + i].abs();
                        }
                        oldp = prod;
                        znm2 += prod * prod;
                        tmp = fmax(tmp, (dplus[i] * prod).abs());
                    }
                    let rrr1 = tmp / (spdiam * znm2.sqrt());
                    if rrr1 <= MAXGROWTH2 {
                        *sigma = lsigma;
                        shift = SLEFT;
                        break;
                    }
                } else if indx == 2 {
                    let mut tmp = work[n].abs();
                    let mut znm2 = 1.0;
                    let mut prod = 1.0;
                    let mut oldp = 1.0;
                    for i in (1..=n - 1).rev() {
                        if prod <= eps {
                            prod = ((work[i + 1] * lplus[i + 1]) / (work[i] * lplus[i])) * oldp;
                        } else {
                            prod *= lplus[i].abs();
                        }
                        oldp = prod;
                        znm2 += prod * prod;
                        tmp = fmax(tmp, (work[i] * prod).abs());
                    }
                    let rrr2 = tmp / (spdiam * znm2.sqrt());
                    if rrr2 <= MAXGROWTH2 {
                        *sigma = rsigma;
                        shift = SRIGHT;
                        break;
                    }
                }
            }
        }
        // 50
        if ktry < KTRYMAX {
            // if we are here, both shifts failed also the RRR test: back off to the outside
            lsigma = fmax(lsigma - ldelta, lsigma - ldmax);
            rsigma = fmin(rsigma + rdelta, rsigma + rdmax);
            ldelta *= 2.0;
            rdelta *= 2.0;
            ktry += 1;
        } else if smlgrowth < fail || nofail {
            // none of the representations investigated satisfied our criteria: take the
            // best one we found
            lsigma = bestshift;
            rsigma = bestshift;
            forcer = true;
        } else {
            return 1;
        }
    }
    // 100
    if shift == SRIGHT {
        // store new L and D back into dplus, lplus
        for i in 1..=n { dplus[i] = work[i]; }
        for i in 1..=n - 1 { lplus[i] = work[n + i]; }
    }
    0
}

/// What `DLAR1V` returns beside the vector: the names are those of the Fortran source.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lar1v {
    pub negcnt: i32,
    pub ztz: f64,
    pub mingma: f64,
    pub nrminv: f64,
    pub resid: f64,
    pub rqcorr: f64,
}

/// `DLAR1V(N, B1, BN, LAMBDA, D, L, LD, LLD, PIVMIN, GAPTOL, Z, WANTNC, NEGCNT, ZTZ,
/// MINGMA, R, ISUPPZ, NRMINV, RESID, RQCORR, WORK)` (dlar1v.f): the scaled column `r` of
/// the inverse of the submatrix `b1` to `bn` of `L D L^T - lambda I`, an approximation of
/// an eigenvector, from the twisted factorization: the stationary and the progressive qd
/// transforms are computed, the twist index `r` is chosen where the pivot `gamma` is
/// smallest (when it is 0 on entry) and the vector `z` is formed from there, with its
/// support in `isuppz`. `work` needs `4 * n`.
#[allow(clippy::too_many_arguments)]
pub fn dlar1v(n: i32, b1: i32, bn: i32, lambda: f64, d: &[f64], l: &[f64], ld: &[f64], lld: &[f64], pivmin: f64, gaptol: f64, z: &mut [f64], wantnc: bool, r: &mut i32, isuppz: &mut [i32], work: &mut [f64]) -> Lar1v {
    dlar1v_g(n, b1, bn, lambda, d, l, ld, lld, pivmin, gaptol, z, wantnc, r, isuppz, work, false)
}

/// The product `-(a * b)` of the vector's recurrence as the compiled original computes it:
/// the product, in which the first NaN of the two operands stays, then the change of its
/// sign. (As Rust compiles `-(a * b)` the sign of a NaN can be changed before the product,
/// in the other operand, and is then not that of the result.)
#[inline(always)]
fn neg_mul(a: f64, b: f64) -> f64 { f64::from_bits(fast_base::x86::mul(a, b).to_bits() ^ (1 << 63)) }

/// [`dlar1v`], and with `any` the same routine with the NaNs of the vector, their signs and
/// payloads, as the compiled original gives them: the negated products of the recurrence
/// are written out with the operands in the original's places, which are not the same in
/// its loop for numbers and in its loop after a NaN was seen.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlar1v_g(n: i32, b1: i32, bn: i32, lambda: f64, d: &[f64], l: &[f64], ld: &[f64], lld: &[f64], pivmin: f64, gaptol: f64, z: &mut [f64], wantnc: bool, r: &mut i32, isuppz: &mut [i32], work: &mut [f64], any: bool) -> Lar1v {
    let (d, l, ld, lld) = (V(d), V(l), V(ld), V(lld));
    let (mut z, mut work, mut isuppz) = (M(z), M(work), IM(isuppz));
    let eps = EPS;
    let (r1, r2) = if *r == 0 { (b1, bn) } else { (*r, *r) };
    // storage for lplus
    let indlpl = 0;
    // storage for uminus
    let indumn = n;
    let inds = 2 * n + 1;
    let indp = 3 * n + 1;
    if b1 == 1 { work[inds] = 0.0; } else { work[inds + b1 - 1] = lld[b1 - 1]; }
    // compute the stationary transform (using the differential form) until the index r2
    let mut neg1 = 0;
    let mut s = work[inds + b1 - 1] - lambda;
    for i in b1..=r1 - 1 {
        let dplus = d[i] + s;
        work[indlpl + i] = ld[i] / dplus;
        if dplus < 0.0 { neg1 += 1; }
        work[inds + i] = s * work[indlpl + i] * l[i];
        s = work[inds + i] - lambda;
    }
    let mut sawnan1 = s.is_nan();
    if !sawnan1 {
        for i in r1..=r2 - 1 {
            let dplus = d[i] + s;
            work[indlpl + i] = ld[i] / dplus;
            work[inds + i] = s * work[indlpl + i] * l[i];
            s = work[inds + i] - lambda;
        }
        sawnan1 = s.is_nan();
    }
    if sawnan1 {
        // runs a slower version of the above loop if a NaN is detected
        neg1 = 0;
        s = work[inds + b1 - 1] - lambda;
        for i in b1..=r1 - 1 {
            let mut dplus = d[i] + s;
            if dplus.abs() < pivmin { dplus = -pivmin; }
            work[indlpl + i] = ld[i] / dplus;
            if dplus < 0.0 { neg1 += 1; }
            work[inds + i] = s * work[indlpl + i] * l[i];
            if work[indlpl + i] == 0.0 { work[inds + i] = lld[i]; }
            s = work[inds + i] - lambda;
        }
        for i in r1..=r2 - 1 {
            let mut dplus = d[i] + s;
            if dplus.abs() < pivmin { dplus = -pivmin; }
            work[indlpl + i] = ld[i] / dplus;
            work[inds + i] = s * work[indlpl + i] * l[i];
            if work[indlpl + i] == 0.0 { work[inds + i] = lld[i]; }
            s = work[inds + i] - lambda;
        }
    }
    // compute the progressive transform (using the differential form) until the index r1
    let mut neg2 = 0;
    work[indp + bn - 1] = d[bn] - lambda;
    for i in (r1..=bn - 1).rev() {
        let dminus = lld[i] + work[indp + i];
        let tmp = d[i] / dminus;
        if dminus < 0.0 { neg2 += 1; }
        work[indumn + i] = l[i] * tmp;
        work[indp + i - 1] = work[indp + i] * tmp - lambda;
    }
    let tmp = work[indp + r1 - 1];
    let sawnan2 = tmp.is_nan();
    if sawnan2 {
        // runs a slower version of the above loop if a NaN is detected
        neg2 = 0;
        for i in (r1..=bn - 1).rev() {
            let mut dminus = lld[i] + work[indp + i];
            if dminus.abs() < pivmin { dminus = -pivmin; }
            let tmp = d[i] / dminus;
            if dminus < 0.0 { neg2 += 1; }
            work[indumn + i] = l[i] * tmp;
            work[indp + i - 1] = work[indp + i] * tmp - lambda;
            if tmp == 0.0 { work[indp + i - 1] = d[i] - lambda; }
        }
    }
    // find the index (from r1 to r2) of the largest (in magnitude) diagonal element of
    // the inverse
    let mut mingma = work[inds + r1 - 1] + work[indp + r1 - 1];
    if mingma < 0.0 { neg1 += 1; }
    let negcnt = if wantnc { neg1 + neg2 } else { -1 };
    if mingma.abs() == 0.0 { mingma = eps * work[inds + r1 - 1]; }
    *r = r1;
    for i in r1..=r2 - 1 {
        let mut tmp = work[inds + i] + work[indp + i];
        if tmp == 0.0 { tmp = eps * work[inds + i]; }
        if tmp.abs() <= mingma.abs() {
            mingma = tmp;
            *r = i + 1;
        }
    }
    let r = *r;
    // compute the FP vector: solve N^T v = e_r
    isuppz[1] = b1;
    isuppz[2] = bn;
    z[r] = 1.0;
    let mut ztz = 1.0;
    // compute the FP vector upwards from r
    if !sawnan1 && !sawnan2 {
        for i in (b1..=r - 1).rev() {
            z[i] = if any { neg_mul(work[indlpl + i], z[i + 1]) } else { -(work[indlpl + i] * z[i + 1]) };
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i] = 0.0;
                isuppz[1] = i + 1;
                break;
            }
            ztz += z[i] * z[i];
        }
    } else {
        // run slower loop if NaN occurred
        for i in (b1..=r - 1).rev() {
            if z[i + 1] == 0.0 {
                z[i] = if any { neg_mul(fast_base::x86::div(ld[i + 1], ld[i]), z[i + 2]) } else { -(ld[i + 1] / ld[i]) * z[i + 2] };
            } else {
                // the compiled original has the operands the other way round in this loop
                z[i] = if any { neg_mul(z[i + 1], work[indlpl + i]) } else { -(work[indlpl + i] * z[i + 1]) };
            }
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i] = 0.0;
                isuppz[1] = i + 1;
                break;
            }
            ztz += z[i] * z[i];
        }
    }
    // compute the FP vector downwards from r in blocks of size blksiz
    if !sawnan1 && !sawnan2 {
        for i in r..=bn - 1 {
            z[i + 1] = if any { neg_mul(work[indumn + i], z[i]) } else { -(work[indumn + i] * z[i]) };
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i + 1] = 0.0;
                isuppz[2] = i;
                break;
            }
            ztz += z[i + 1] * z[i + 1];
        }
    } else {
        // run slower loop if NaN occurred
        for i in r..=bn - 1 {
            if z[i] == 0.0 {
                z[i + 1] = if any { neg_mul(fast_base::x86::div(ld[i - 1], ld[i]), z[i - 1]) } else { -(ld[i - 1] / ld[i]) * z[i - 1] };
            } else {
                z[i + 1] = if any { neg_mul(z[i], work[indumn + i]) } else { -(work[indumn + i] * z[i]) };
            }
            if (z[i].abs() + z[i + 1].abs()) * ld[i].abs() < gaptol {
                z[i + 1] = 0.0;
                isuppz[2] = i;
                break;
            }
            ztz += z[i + 1] * z[i + 1];
        }
    }
    // compute quantities for convergence test
    let tmp = 1.0 / ztz;
    let nrminv = tmp.sqrt();
    Lar1v { negcnt, ztz, mingma, nrminv, resid: mingma.abs() * nrminv, rqcorr: mingma * tmp }
}

/// `DLARRV(N, VL, VU, D, L, PIVMIN, ISPLIT, M, DOL, DOU, MINRGP, RTOL1, RTOL2, W, WERR,
/// WGAP, IBLOCK, INDEXW, GERS, Z, LDZ, ISUPPZ, WORK, IWORK, INFO)` (dlarrv.f): the
/// eigenvectors of the tridiagonal matrix `T = L D L^T` from the output of `dlarre`: for
/// each unreduced block the representation tree is walked, a cluster of eigenvalues gets a
/// new shifted representation (`dlarrf`, stored in the columns of `z` it will fill), an
/// isolated eigenvalue is refined by Rayleigh quotient iteration and bisection and its
/// vector comes from `dlar1v`. `w` receives the eigenvalues of `T`, `z` (`ldz` by `m`,
/// column-major) the vectors, `isuppz` their supports. The workspaces of the Fortran
/// routine are allocated here. Returns `INFO`.
#[allow(clippy::too_many_arguments)]
pub fn dlarrv(n: i32, vl: f64, _vu: f64, d: &mut [f64], l: &mut [f64], pivmin: f64, isplit: &[i32], m: i32, dol: i32, dou: i32, minrgp: f64, rtol1: &mut f64, rtol2: &mut f64, w: &mut [f64], werr: &mut [f64], wgap: &mut [f64], iblock: &[i32], indexw: &[i32], gers: &[f64], z: &mut [f64], ldz: i32, isuppz: &mut [i32]) -> i32 {
    dlarrv_g(n, vl, _vu, d, l, pivmin, isplit, m, dol, dou, minrgp, rtol1, rtol2, w, werr, wgap, iblock, indexw, gers, z, ldz, isuppz, false)
}

/// What [`dlarrv_g`] returns in place of `INFO` where the original never returns.
pub(crate) const ENDLESS: i32 = i32::MIN;

/// [`dlarrv`], and with `guard` the same routine that ends where the original does not:
/// the value is [`ENDLESS`] when one of its calls of `dlarrb` meets a loop without an end
/// ([`dlarrb_g`]). Its own loops are bounded in the original: the tree of representations is
/// given up at a depth above `m`, and the Rayleigh quotient iteration turns to bisection
/// after `MAXITR` steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlarrv_g(n: i32, vl: f64, _vu: f64, d: &mut [f64], l: &mut [f64], pivmin: f64, isplit: &[i32], m: i32, dol: i32, dou: i32, minrgp: f64, rtol1: &mut f64, rtol2: &mut f64, w: &mut [f64], werr: &mut [f64], wgap: &mut [f64], iblock: &[i32], indexw: &[i32], gers: &[f64], z: &mut [f64], ldz: i32, isuppz: &mut [i32], guard: bool) -> i32 {
    const MAXITR: i32 = 10;
    let (mut d, mut l, mut w, mut werr, mut wgap, gers) = (M(d), M(l), M(w), M(werr), M(wgap), V(gers));
    let (isplit, iblock, indexw, mut isuppz) = (IV(isplit), IV(iblock), IV(indexw), IM(isuppz));
    let mut z = Mat { a: z, ld: ldz };
    if n <= 0 { return 0; }
    // the parts of WORK: the first n numbers (the eigenvalues of the current
    // representation), LD (WORK(INDLD..)), LLD (WORK(INDLLD..)) and the workspace of the
    // routines called (WORK(INDWRK..)), all zero at the start
    let nn = n as usize;
    let mut work_v = vec![0.0f64; nn];
    let mut ld_v = vec![0.0f64; nn];
    let mut lld_v = vec![0.0f64; nn];
    let mut wrk_v = vec![0.0f64; 4 * nn];
    let (mut work, mut wld, mut wlld, wrk) = (M(&mut work_v), M(&mut ld_v), M(&mut lld_v), M(&mut wrk_v));
    // the parts of IWORK: the twist indices and the two lists of clusters (IINDR, IINDC1,
    // IINDC2), and the workspace of dlarrb (IWORK(IINDWK..))
    let mut iwork_v = vec![0i32; 3 * nn + 2];
    let mut iwk_v = vec![0i32; 2 * nn];
    let (mut iwork, iwk) = (IM(&mut iwork_v), IM(&mut iwk_v));
    let iindr = 0;
    let iindc1 = n;
    let iindc2 = 2 * n;
    let zusedl = if dol > 1 { dol - 1 } else { 1 };
    let zusedu = if dou < m { dou + 1 } else { m };
    // the width of the part of z that is used
    for j in zusedl..=zusedu {
        for i in 1..=n { z[(i, j)] = 0.0; }
    }
    let eps = EPS;
    let rqtol = 2.0 * eps;
    // set expert flags for standard code
    let tryrqc = true;
    if dol == 1 && dou == m {
    } else {
        // only selected eigenpairs are computed: since the other eigenvalues are not
        // refined by RQ iteration, bisection has to compute to full accuracy
        *rtol1 = 4.0 * eps;
        *rtol2 = 4.0 * eps;
    }
    let (rtol1, rtol2) = (*rtol1, *rtol2);
    // the entries wbegin:wend in w, werr, wgap correspond to the desired eigenvalues: the
    // eigenvalues are located in the block iblock(wbegin) and indexed indexw(wbegin)
    // inside this block; done counts the eigenvectors already computed
    let mut done = 0;
    let mut ibegin = 1;
    let mut wbegin = 1;
    for jblk in 1..=iblock[m] {
        let iend = isplit[jblk];
        let mut sigma = l[iend];
        // find the eigenvectors of the submatrix indexed ibegin through iend
        let mut wend = wbegin - 1;
        while wend < m && iblock[wend + 1] == jblk { wend += 1; }
        if wend < wbegin {
            ibegin = iend + 1;
            continue;
        } else if wend < dol || wbegin > dou {
            ibegin = iend + 1;
            wbegin = wend + 1;
            continue;
        }
        // find local spectral diameter of the block
        let mut gl = gers[2 * ibegin - 1];
        let mut gu = gers[2 * ibegin];
        for i in ibegin + 1..=iend {
            gl = fmin(gers[2 * i - 1], gl);
            gu = fmax(gers[2 * i], gu);
        }
        let spdiam = gu - gl;
        // oldien is the last index of the previous block
        let oldien = ibegin - 1;
        // calculate the size of the current block
        let in_ = iend - ibegin + 1;
        // the number of eigenvalues in the current block
        let im = wend - wbegin + 1;
        // this is for a 1x1 block
        if ibegin == iend {
            done += 1;
            z[(ibegin, wbegin)] = 1.0;
            isuppz[2 * wbegin - 1] = ibegin;
            isuppz[2 * wbegin] = ibegin;
            w[wbegin] += sigma;
            work[wbegin] = w[wbegin];
            ibegin = iend + 1;
            wbegin += 1;
            continue;
        }
        // the desired (shifted) eigenvalues are stored in w(wbegin:wend): note that
        // these can be approximations only, the eigenvalues of the root representation are
        // kept in work(wbegin:wend) to enable the RRR test
        for i in 1..=im { work[wbegin + i - 1] = w[wbegin + i - 1]; }
        // we store in w the eigenvalue approximations w.r.t. the original matrix T
        for i in 1..=im { w[wbegin + i - 1] += sigma; }
        // ndepth is the current depth of the representation tree
        let mut ndepth = 0;
        // parity is either 1 or 0
        let mut parity = 1;
        // nclus is the number of clusters for the next level of the representation tree:
        // we start with nclus = 1 for the root
        let mut nclus = 1;
        iwork[iindc1 + 1] = 1;
        iwork[iindc1 + 2] = im;
        // idone is the number of eigenvectors already computed in the current block
        let mut idone = 0;
        // loop while (idone < im): generate the representation tree for the current
        // block and compute the eigenvectors
        while idone < im {
            // this is a crude protection against infinitely deep trees
            if ndepth > m { return -2; }
            // breadth first processing of the current level of the representation tree:
            // oldncl = number of clusters on current level
            let oldncl = nclus;
            // reset nclus to count the number of child clusters
            nclus = 0;
            parity = 1 - parity;
            let (oldcls, newcls) = if parity == 0 { (iindc1, iindc2) } else { (iindc2, iindc1) };
            // process the clusters on the current level
            for i in 1..=oldncl {
                let mut j = oldcls + 2 * i;
                // oldfst, oldlst = first, last index of current cluster: cluster indices
                // start with 1 and are relative to wbegin when accessing w, wgap, werr, z
                let oldfst = iwork[j - 1];
                let oldlst = iwork[j];
                if ndepth > 0 {
                    // retrieve relatively robust representation (RRR) of cluster that has
                    // been computed at the previous level: the RRR is stored in z and
                    // overwritten once the eigenvectors have been computed or when the
                    // cluster is refined
                    if dol == 1 && dou == m {
                        // get representation from location of the leftmost evalue of the
                        // cluster
                        j = wbegin + oldfst - 1;
                    } else if wbegin + oldfst - 1 < dol {
                        // get representation from the left end of z array
                        j = dol - 1;
                    } else if wbegin + oldfst - 1 > dou {
                        // get representation from the right end of z array
                        j = dou;
                    } else {
                        j = wbegin + oldfst - 1;
                    }
                    for k in 0..in_ { d[ibegin + k] = z[(ibegin + k, j)]; }
                    for k in 0..in_ - 1 { l[ibegin + k] = z[(ibegin + k, j + 1)]; }
                    sigma = z[(iend, j + 1)];
                    // set the corresponding entries in z to zero
                    for jj in j..=j + 1 {
                        for k in ibegin..=iend { z[(k, jj)] = 0.0; }
                    }
                }
                // compute dl and dll of the current RRR
                for j in ibegin..=iend - 1 {
                    let tmp = d[j] * l[j];
                    wld[j] = tmp;
                    wlld[j] = tmp * l[j];
                }
                if ndepth > 0 {
                    // p and q are the indices of the first and the last eigenvalue to
                    // compute within the current block
                    let p = indexw[wbegin - 1 + oldfst];
                    let q = indexw[wbegin - 1 + oldlst];
                    // offset for the arrays work, wgap and werr, i.e., the p-offset
                    // through the q-offset elements of these arrays are to be used
                    let offset = indexw[wbegin] - 1;
                    // perform limited bisection (if necessary) to get approximate
                    // eigenvalues to the precision needed
                    if !dlarrb_g(in_, d.s(ibegin), wlld.s(ibegin), p, q, rtol1, rtol2, offset, work.m(wbegin), wgap.m(wbegin), werr.m(wbegin), wrk.0, iwk.0, pivmin, spdiam, in_, guard) { return ENDLESS; }
                    // we also recompute the extremal gaps: w holds all eigenvalues of
                    // the unshifted matrix and must be used for computation of wgap, the
                    // entries of work might stem from RRRs with different shifts; the
                    // gaps from wbegin-1+oldfst to wbegin-1+oldlst are recomputed in
                    // dlarrb
                    if oldfst > 1 {
                        wgap[wbegin + oldfst - 2] = fmax(wgap[wbegin + oldfst - 2], w[wbegin + oldfst - 1] - werr[wbegin + oldfst - 1] - w[wbegin + oldfst - 2] - werr[wbegin + oldfst - 2]);
                    }
                    if wbegin + oldlst - 1 < wend {
                        wgap[wbegin + oldlst - 1] = fmax(wgap[wbegin + oldlst - 1], w[wbegin + oldlst] - werr[wbegin + oldlst] - w[wbegin + oldlst - 1] - werr[wbegin + oldlst - 1]);
                    }
                    // each time the eigenvalues in work get refined, we store the newly
                    // found approximation with all shifts applied in w
                    for j in oldfst..=oldlst { w[wbegin + j - 1] = work[wbegin + j - 1] + sigma; }
                }
                // process the current node
                let mut newfst = oldfst;
                for j in oldfst..=oldlst {
                    let newlst;
                    if j == oldlst {
                        // we are at the right end of the cluster, this is also the
                        // boundary of the child cluster
                        newlst = j;
                    } else if wgap[wbegin + j - 1] >= minrgp * work[wbegin + j - 1].abs() {
                        // the right relative gap is big enough, the child cluster
                        // (newfst, .., newlst) is well separated from the following
                        newlst = j;
                    } else {
                        // inside a child cluster, the relative gap is not big enough
                        continue;
                    }
                    // compute size of child cluster found
                    let newsiz = newlst - newfst + 1;
                    // newftt is the place in z where the new RRR or the computed
                    // eigenvector is to be stored
                    let newftt = if dol == 1 && dou == m {
                        // store representation at location of the leftmost evalue of the
                        // cluster
                        wbegin + newfst - 1
                    } else if wbegin + newfst - 1 < dol {
                        // store representation at the left end of z array
                        dol - 1
                    } else if wbegin + newfst - 1 > dou {
                        // store representation at the right end of z array
                        dou
                    } else {
                        wbegin + newfst - 1
                    };
                    if newsiz > 1 {
                        // current child is not a singleton but a cluster: compute and
                        // store new representation of child; compute left and right
                        // cluster gap, lgap and rgap are not computed from work because
                        // the eigenvalue approximations may stem from RRRs different
                        // shifts, however, w holds all eigenvalues of the unshifted matrix
                        let lgap = if newfst == 1 { fmax(0.0, w[wbegin] - werr[wbegin] - vl) } else { wgap[wbegin + newfst - 2] };
                        let rgap = wgap[wbegin + newlst - 1];
                        // compute left- and rightmost eigenvalue of child to high
                        // precision in order to shift as close as possible and obtain as
                        // large relative gaps as possible
                        for k in 1..=2 {
                            let p = if k == 1 { indexw[wbegin - 1 + newfst] } else { indexw[wbegin - 1 + newlst] };
                            let offset = indexw[wbegin] - 1;
                            if !dlarrb_g(in_, d.s(ibegin), wlld.s(ibegin), p, p, rqtol, rqtol, offset, work.m(wbegin), wgap.m(wbegin), werr.m(wbegin), wrk.0, iwk.0, pivmin, spdiam, in_, guard) { return ENDLESS; }
                        }
                        if wbegin + newlst - 1 < dol || wbegin + newfst - 1 > dou {
                            // if the cluster contains no desired eigenvalues skip the
                            // computation of that branch of the rep. tree; we could skip
                            // before the refinement of the extremal eigenvalues of the
                            // child, but then the representation tree could be different
                            // from the one when nothing is skipped: for this reason we
                            // skip at this place
                            idone += newlst - newfst + 1;
                            newfst = j + 1;
                            continue;
                        }
                        // compute RRR of child cluster: note that the new RRR is stored
                        // in z; dlarrf needs lwork = 2*n
                        let mut tau = 0.0;
                        let iinfo = {
                            let (zc1, zc2) = z.two(ibegin, newftt);
                            dlarrf(in_, d.s(ibegin), l.s(ibegin), wld.s(ibegin), newfst, newlst, work.s(wbegin), wgap.s(wbegin), werr.s(wbegin), spdiam, lgap, rgap, pivmin, &mut tau, zc1, zc2, wrk.0)
                        };
                        if iinfo == 0 {
                            // a new RRR for the cluster was found by dlarrf: update shift
                            // and store it
                            let ssigma = sigma + tau;
                            z[(iend, newftt + 1)] = ssigma;
                            // work() are the midpoints and werr() the semi-width: note
                            // that the entries in w are unchanged
                            for k in newfst..=newlst {
                                let mut fudge = 3.0 * eps * work[wbegin + k - 1].abs();
                                work[wbegin + k - 1] -= tau;
                                fudge += 4.0 * eps * work[wbegin + k - 1].abs();
                                // fudge errors
                                werr[wbegin + k - 1] += fudge;
                                // gaps are not fudged: provided that werr is small when
                                // eigenvalues are close, a zero gap indicates that a new
                                // representation is needed for resolving the cluster; a
                                // fudge could lead to a wrong decision of judging
                                // eigenvalues 'separated' which in reality are not, this
                                // could have a negative impact on the orthogonality of
                                // the computed eigenvectors
                            }
                            nclus += 1;
                            let k = newcls + 2 * nclus;
                            iwork[k - 1] = newfst;
                            iwork[k] = newlst;
                        } else {
                            return -2;
                        }
                    } else {
                        // compute eigenvector of singleton
                        let mut iter = 0;
                        let tol = 4.0 * log(in_ as f64) * eps;
                        let k = newfst;
                        let windex = wbegin + k - 1;
                        let windmn = (windex - 1).max(1);
                        let windpl = (windex + 1).min(m);
                        let mut lambda = work[windex];
                        done += 1;
                        // check if eigenvector computation is to be skipped
                        let eskip = windex < dol || windex > dou;
                        let mut savgap = 0.0;
                        if !eskip {
                            let mut left = work[windex] - werr[windex];
                            let mut right = work[windex] + werr[windex];
                            let indeig = indexw[windex];
                            // note that since we compute the eigenpairs for a child, all
                            // eigenvalue approximations are w.r.t the same shift: in this
                            // case, the entries in work should be used for computing the
                            // gaps since they exhibit even very small differences in the
                            // eigenvalues, as opposed to the entries in w which might
                            // "look" the same
                            let lgap = if k == 1 {
                                // in the case range='i' and with not much initial
                                // accuracy in lambda and vl, the formula lgap = max(zero,
                                // (sigma - vl) + lambda) can lead to an overestimation of
                                // the left gap and thus to inadequately early RQI
                                // 'convergence': prevent this by forcing a small left gap
                                eps * fmax(left.abs(), right.abs())
                            } else {
                                wgap[windmn]
                            };
                            let rgap = if k == im {
                                // the same at the right end of the block
                                eps * fmax(left.abs(), right.abs())
                            } else {
                                wgap[windex]
                            };
                            let gap = fmin(lgap, rgap);
                            // the eigenvector support can become wrong at the borders
                            // of the block: only allow shrinking of the eigenvector
                            // support in the interior of the block
                            let gaptol = if k == 1 || k == im { 0.0 } else { gap * eps };
                            let mut isupmn = in_;
                            let mut isupmx = 1;
                            // update wgap so that it holds the minimum gap to the left or
                            // the right: this is crucial in the case where bisection is
                            // used to ensure that the eigenvalue is refined up to the
                            // required precision; the correct value is restored afterwards
                            savgap = wgap[windex];
                            wgap[windex] = gap;
                            // we want to use the Rayleigh quotient correction as often as
                            // possible since it converges quadratically when we are close
                            // enough to the desired eigenvalue; however, the Rayleigh
                            // quotient can have the wrong sign and lead us away from the
                            // desired eigenvalue: in this case, the best we can do is to
                            // use bisection
                            let mut usedbs = false;
                            let mut usedrq = false;
                            // bisection is initially turned off unless it is forced
                            let mut needbs = !tryrqc;
                            let (mut bstres, mut bstw) = (0.0, 0.0);
                            let mut o;
                            loop {
                                // 120: check if bisection should be used to refine the
                                // eigenvalue
                                if needbs {
                                    // take the bisection as new iterate
                                    usedbs = true;
                                    let itmp1 = iwork[iindr + windex];
                                    let offset = indexw[wbegin] - 1;
                                    if !dlarrb_g(in_, d.s(ibegin), wlld.s(ibegin), indeig, indeig, 0.0, 2.0 * eps, offset, work.m(wbegin), wgap.m(wbegin), werr.m(wbegin), wrk.0, iwk.0, pivmin, spdiam, itmp1, guard) { return ENDLESS; }
                                    lambda = work[windex];
                                    // reset twist index from inaccurate lambda to force
                                    // computation of true mingma
                                    iwork[iindr + windex] = 0;
                                }
                                // given lambda, compute the eigenvector
                                o = dlar1v_g(in_, 1, in_, lambda, d.s(ibegin), l.s(ibegin), wld.s(ibegin), wlld.s(ibegin), pivmin, gaptol, z.col(ibegin, windex), !usedbs, &mut iwork[iindr + windex], isuppz.m(2 * windex - 1), wrk.0, guard);
                                if iter == 0 {
                                    bstres = o.resid;
                                    bstw = lambda;
                                } else if o.resid < bstres {
                                    bstres = o.resid;
                                    bstw = lambda;
                                }
                                isupmn = isupmn.min(isuppz[2 * windex - 1]);
                                isupmx = isupmx.max(isuppz[2 * windex]);
                                iter += 1;
                                // sin alpha <= |resid|/gap: note that both the residual
                                // and the gap are proportional to the matrix, so
                                // ||T|| doesn't play a role in the quotient; convergence
                                // test for Rayleigh-quotient iteration (omitted when
                                // bisection has been used)
                                if o.resid > tol * gap && o.rqcorr.abs() > rqtol * lambda.abs() && !usedbs {
                                    // we need to check that the RQCORR update doesn't move
                                    // the eigenvalue away from the desired one and towards
                                    // a neighbor: for that, we save the bisection interval
                                    // [left, right]
                                    let sgndef = if indeig <= o.negcnt {
                                        // the wanted eigenvalue lies to the left
                                        -1.0
                                    } else {
                                        // the wanted eigenvalue lies to the right
                                        1.0
                                    };
                                    // we only use the RQCORR if it improves the the iterate
                                    // reasonably
                                    if o.rqcorr * sgndef >= 0.0 && lambda + o.rqcorr <= right && lambda + o.rqcorr >= left {
                                        usedrq = true;
                                        // store new midpoint of bisection interval in work
                                        if sgndef == 1.0 {
                                            // the current lambda is on the left of the
                                            // true eigenvalue
                                            left = lambda;
                                        } else {
                                            // the current lambda is on the right of the
                                            // true eigenvalue
                                            right = lambda;
                                        }
                                        work[windex] = 0.5 * (right + left);
                                        // take RQCORR since it has the correct sign and
                                        // improves the iterate reasonably
                                        lambda += o.rqcorr;
                                        // update width of error interval
                                        werr[windex] = 0.5 * (right - left);
                                    } else {
                                        needbs = true;
                                    }
                                    if right - left < rqtol * lambda.abs() {
                                        // enforce convergence by bisection since the
                                        // eigenvalue interval is tiny
                                        usedbs = true;
                                    } else if iter < MAXITR {
                                    } else if iter == MAXITR {
                                        needbs = true;
                                    } else {
                                        return 5;
                                    }
                                } else {
                                    let mut stp2ii = false;
                                    if usedrq && usedbs && bstres <= o.resid {
                                        lambda = bstw;
                                        stp2ii = true;
                                    }
                                    if stp2ii {
                                        // improve error angle by second step
                                        o = dlar1v_g(in_, 1, in_, lambda, d.s(ibegin), l.s(ibegin), wld.s(ibegin), wlld.s(ibegin), pivmin, gaptol, z.col(ibegin, windex), !usedbs, &mut iwork[iindr + windex], isuppz.m(2 * windex - 1), wrk.0, guard);
                                    }
                                    work[windex] = lambda;
                                    break;
                                }
                            }
                            // compute FP-vector support w.r.t. whole matrix
                            isuppz[2 * windex - 1] += oldien;
                            isuppz[2 * windex] += oldien;
                            let zfrom = isuppz[2 * windex - 1];
                            let zto = isuppz[2 * windex];
                            isupmn += oldien;
                            isupmx += oldien;
                            // ensure vector is ok if support in the RQI has changed
                            if isupmn < zfrom {
                                for ii in isupmn..=zfrom - 1 { z[(ii, windex)] = 0.0; }
                            }
                            if isupmx > zto {
                                for ii in zto + 1..=isupmx { z[(ii, windex)] = 0.0; }
                            }
                            if zto - zfrom + 1 > 0 {
                                crate::v039::dscal((zto - zfrom + 1) as usize, o.nrminv, z.col(zfrom, windex), 1);
                            }
                        }
                        // 125: update w
                        w[windex] = lambda + sigma;
                        // recompute the gaps on the left and right, but only allow them
                        // to become larger and not smaller (which can only happen through
                        // "bad" cancellation and doesn't reflect the theory where the
                        // initial gaps are underestimated due to werr being too crude)
                        if !eskip {
                            if k > 1 {
                                wgap[windmn] = fmax(wgap[windmn], w[windex] - werr[windex] - w[windmn] - werr[windmn]);
                            }
                            if windex < wend {
                                wgap[windex] = fmax(savgap, w[windpl] - werr[windpl] - w[windex] - werr[windex]);
                            }
                        }
                        idone += 1;
                    }
                    // here ends the code for the current child; 139: proceed to any
                    // remaining child nodes
                    newfst = j + 1;
                }
            }
            ndepth += 1;
        }
        ibegin = iend + 1;
        wbegin = wend + 1;
    }
    let _ = done;
    0
}
