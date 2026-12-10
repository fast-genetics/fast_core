// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The dqds algorithm of LAPACK 3.9.0: `dlasq2` with `dlasq3`, `dlasq4`, `dlasq5` and
//! `dlasq6`, operation for operation.
use super::auxil::dlasrt;
use super::{fmax, fmin, EPS, M, SAFMIN};

const CBIAS: f64 = 1.50;
const HUNDRD: f64 = 100.0;

/// What `DLASQ2` hands to `DLASQ3` and gets back, under the names of the Fortran source.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sq {
    pub n0: i32,
    pub pp: i32,
    pub dmin: f64,
    pub sigma: f64,
    pub desig: f64,
    pub qmax: f64,
    pub nfail: i32,
    pub iter: i32,
    pub ndiv: i32,
    pub ttype: i32,
    pub dmin1: f64,
    pub dmin2: f64,
    pub dn: f64,
    pub dn1: f64,
    pub dn2: f64,
    pub g: f64,
    pub tau: f64,
}

/// `DLASQ2(N, Z, INFO)` (dlasq2.f): the eigenvalues of the symmetric positive definite
/// tridiagonal matrix of the qd array `z` (`4 * n` numbers: q1, e1, q2, e2, ...), by the
/// dqds algorithm; on return `z[..n]` holds them in decreasing order, `z[2n..2n+5]` the
/// trace, the sum of the eigenvalues and three counts. Returns `INFO`. `ieee` is what
/// `ILAENV(10)` and `ILAENV(11)` say of the arithmetic (true in the pinned original).
pub fn dlasq2(n: i32, z: &mut [f64], ieee: bool) -> i32 {
    let mut z = M(z);
    let tol = EPS * HUNDRD;
    let tol2 = tol * tol;
    if n < 0 { return -1; }
    if n == 0 { return 0; }
    if n == 1 {
        if z[1] < 0.0 { return -201; }
        return 0;
    }
    if n == 2 {
        // the 2 by 2 case
        if z[2] < 0.0 || z[3] < 0.0 {
            return -2;
        } else if z[3] > z[1] {
            let d = z[3];
            z[3] = z[1];
            z[1] = d;
        }
        z[5] = z[1] + z[2] + z[3];
        if z[2] > z[3] * tol2 {
            let mut t = 0.5 * ((z[1] - z[3]) + z[2]);
            let mut s = z[3] * (z[2] / t);
            if s <= t {
                s = z[3] * (z[2] / (t * (1.0 + (1.0 + s / t).sqrt())));
            } else {
                s = z[3] * (z[2] / (t + t.sqrt() * (t + s).sqrt()));
            }
            t = z[1] + (s + z[2]);
            z[3] = z[3] * (z[1] / t);
            z[1] = t;
        }
        z[2] = z[3];
        z[6] = z[2] + z[1];
        return 0;
    }
    // check for negative data and compute sums of q's and e's
    z[2 * n] = 0.0;
    let mut emin = z[2];
    let mut qmax = 0.0;
    let mut zmax = 0.0;
    let mut d = 0.0;
    let mut e = 0.0;
    let mut k = 1;
    while k <= 2 * (n - 1) {
        if z[k] < 0.0 { return -(200 + k); }
        if z[k + 1] < 0.0 { return -(200 + k + 1); }
        d += z[k];
        e += z[k + 1];
        qmax = fmax(qmax, z[k]);
        emin = fmin(emin, z[k + 1]);
        zmax = fmax(fmax(qmax, zmax), z[k + 1]);
        k += 2;
    }
    if z[2 * n - 1] < 0.0 { return -(200 + 2 * n - 1); }
    d += z[2 * n - 1];
    qmax = fmax(qmax, z[2 * n - 1]);
    zmax = fmax(qmax, zmax);
    let _ = zmax;
    // a diagonal matrix
    if e == 0.0 {
        for k in 2..=n { z[k] = z[2 * k - 1]; }
        dlasrt(b'D', n, z.0);
        z[2 * n - 1] = d;
        return 0;
    }
    let trace = d + e;
    if trace == 0.0 {
        z[2 * n - 1] = 0.0;
        return 0;
    }
    // rearrange the data for locality: z = (q1, qq1, e1, ee1, q2, qq2, e2, ee2, ...)
    let mut k = 2 * n;
    while k >= 2 {
        z[2 * k] = 0.0;
        z[2 * k - 1] = z[k];
        z[2 * k - 2] = 0.0;
        z[2 * k - 3] = z[k - 1];
        k -= 2;
    }
    let mut i0 = 1;
    let n0 = n;
    // reverse the qd array, if warranted
    if CBIAS * z[4 * i0 - 3] < z[4 * n0 - 3] {
        let ipn4 = 4 * (i0 + n0);
        let mut i4 = 4 * i0;
        while i4 <= 2 * (i0 + n0 - 1) {
            let temp = z[i4 - 3];
            z[i4 - 3] = z[ipn4 - i4 - 3];
            z[ipn4 - i4 - 3] = temp;
            let temp = z[i4 - 1];
            z[i4 - 1] = z[ipn4 - i4 - 5];
            z[ipn4 - i4 - 5] = temp;
            i4 += 4;
        }
    }
    // initial split checking via dqd and Li's test
    let mut pp = 0;
    for _k in 1..=2 {
        d = z[4 * n0 + pp - 3];
        let mut i4 = 4 * (n0 - 1) + pp;
        while i4 >= 4 * i0 + pp {
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -0.0;
                d = z[i4 - 3];
            } else {
                d = z[i4 - 3] * (d / (d + z[i4 - 1]));
            }
            i4 -= 4;
        }
        // dqd maps z to zz plus Li's test
        emin = z[4 * i0 + pp + 1];
        d = z[4 * i0 + pp - 3];
        let mut i4 = 4 * i0 + pp;
        while i4 <= 4 * (n0 - 1) + pp {
            z[i4 - 2 * pp - 2] = d + z[i4 - 1];
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -0.0;
                z[i4 - 2 * pp - 2] = d;
                z[i4 - 2 * pp] = 0.0;
                d = z[i4 + 1];
            } else if SAFMIN * z[i4 + 1] < z[i4 - 2 * pp - 2] && SAFMIN * z[i4 - 2 * pp - 2] < z[i4 + 1] {
                let temp = z[i4 + 1] / z[i4 - 2 * pp - 2];
                z[i4 - 2 * pp] = z[i4 - 1] * temp;
                d *= temp;
            } else {
                z[i4 - 2 * pp] = z[i4 + 1] * (z[i4 - 1] / z[i4 - 2 * pp - 2]);
                d = z[i4 + 1] * (d / z[i4 - 2 * pp - 2]);
            }
            emin = fmin(emin, z[i4 - 2 * pp]);
            i4 += 4;
        }
        z[4 * n0 - pp - 2] = d;
        // now find qmax
        qmax = z[4 * i0 - pp - 2];
        let mut i4 = 4 * i0 - pp + 2;
        while i4 <= 4 * n0 - pp - 2 {
            qmax = fmax(qmax, z[i4]);
            i4 += 4;
        }
        // prepare for the next iteration on k
        pp = 1 - pp;
    }
    // initialise variables to pass to dlasq3
    let mut s = Sq { n0, pp, qmax, iter: 2, ndiv: 2 * (n0 - i0), ..Sq::default() };
    for _iwhila in 1..=n + 1 {
        if s.n0 < 1 {
            // 170: move q's to the front, sort and compute the sum of the eigenvalues
            for k in 2..=n { z[k] = z[4 * k - 3]; }
            dlasrt(b'D', n, z.0);
            let mut e = 0.0;
            for k in (1..=n).rev() { e += z[k]; }
            // store the trace, the sum of the eigenvalues and information on performance
            z[2 * n + 1] = trace;
            z[2 * n + 2] = e;
            z[2 * n + 3] = s.iter as f64;
            z[2 * n + 4] = s.ndiv as f64 / n.wrapping_mul(n) as f64;
            z[2 * n + 5] = HUNDRD * s.nfail as f64 / s.iter as f64;
            return 0;
        }
        // While array unfinished do: e(n0) holds the value of sigma when submatrix in
        // i0:n0 splits from the rest of the array, but is negated
        s.desig = 0.0;
        if s.n0 == n { s.sigma = 0.0; } else { s.sigma = -z[4 * s.n0 - 1]; }
        if s.sigma < 0.0 { return 1; }
        // find last unreduced submatrix's top index i0, find qmax and emin, find
        // Gershgorin-type bound if q's much greater than e's
        let mut emax = 0.0;
        if s.n0 > i0 { emin = z[4 * s.n0 - 5].abs(); } else { emin = 0.0; }
        let mut qmin = z[4 * s.n0 - 3];
        s.qmax = qmin;
        let mut i4 = 4 * s.n0;
        while i4 >= 8 {
            if z[i4 - 5] <= 0.0 { break; }
            if qmin >= 4.0 * emax {
                qmin = fmin(qmin, z[i4 - 3]);
                emax = fmax(emax, z[i4 - 5]);
            }
            s.qmax = fmax(s.qmax, z[i4 - 7] + z[i4 - 5]);
            emin = fmin(emin, z[i4 - 5]);
            i4 -= 4;
        }
        // 100 (the loop ends with i4 = 4 when no e is zero)
        i0 = i4 / 4;
        s.pp = 0;
        if s.n0 - i0 > 1 {
            let mut dee = z[4 * i0 - 3];
            let mut deemin = dee;
            let mut kmin = i0;
            let mut i4 = 4 * i0 + 1;
            while i4 <= 4 * s.n0 - 3 {
                dee = z[i4] * (dee / (dee + z[i4 - 2]));
                if dee <= deemin {
                    deemin = dee;
                    kmin = (i4 + 3) / 4;
                }
                i4 += 4;
            }
            if (kmin - i0) * 2 < s.n0 - kmin && deemin <= 0.5 * z[4 * s.n0 - 3] {
                let ipn4 = 4 * (i0 + s.n0);
                s.pp = 2;
                let mut i4 = 4 * i0;
                while i4 <= 2 * (i0 + s.n0 - 1) {
                    let temp = z[i4 - 3];
                    z[i4 - 3] = z[ipn4 - i4 - 3];
                    z[ipn4 - i4 - 3] = temp;
                    let temp = z[i4 - 2];
                    z[i4 - 2] = z[ipn4 - i4 - 2];
                    z[ipn4 - i4 - 2] = temp;
                    let temp = z[i4 - 1];
                    z[i4 - 1] = z[ipn4 - i4 - 5];
                    z[ipn4 - i4 - 5] = temp;
                    let temp = z[i4];
                    z[i4] = z[ipn4 - i4 - 4];
                    z[ipn4 - i4 - 4] = temp;
                    i4 += 4;
                }
            }
        }
        // put -(initial shift) into dmin
        s.dmin = -fmax(0.0, qmin - 2.0 * qmin.sqrt() * emax.sqrt());
        // now i0:n0 is unreduced; pp = 0 for ping, pp = 1 for pong, pp = 2 indicates
        // that flipping was applied to the z array and that the tests for deflation upon
        // entry in dlasq3 should not be performed
        let nbig = 100 * (s.n0 - i0 + 1);
        let mut finished = false;
        for _iwhilb in 1..=nbig {
            if i0 > s.n0 { finished = true; break; }
            // while submatrix unfinished take a good dqds step
            dlasq3(i0, z.0, &mut s, ieee);
            s.pp = 1 - s.pp;
            // when emin is very small check for splits
            if s.pp == 0 && s.n0 - i0 >= 3 {
                if z[4 * s.n0] <= tol2 * s.qmax || z[4 * s.n0 - 1] <= tol2 * s.sigma {
                    let mut splt = i0 - 1;
                    s.qmax = z[4 * i0 - 3];
                    emin = z[4 * i0 - 1];
                    let mut oldemn = z[4 * i0];
                    let mut i4 = 4 * i0;
                    while i4 <= 4 * (s.n0 - 3) {
                        if z[i4] <= tol2 * z[i4 - 3] || z[i4 - 1] <= tol2 * s.sigma {
                            z[i4 - 1] = -s.sigma;
                            splt = i4 / 4;
                            s.qmax = 0.0;
                            emin = z[i4 + 3];
                            oldemn = z[i4 + 4];
                        } else {
                            s.qmax = fmax(s.qmax, z[i4 + 1]);
                            emin = fmin(emin, z[i4 - 1]);
                            oldemn = fmin(oldemn, z[i4]);
                        }
                        i4 += 4;
                    }
                    z[4 * s.n0 - 1] = emin;
                    z[4 * s.n0] = oldemn;
                    i0 = splt + 1;
                }
            }
        }
        if !finished {
            // maximum number of iterations exceeded: restore the shift sigma and place
            // the new d(k) and e(k) in the qd array, as the initial qd array is defined
            let mut i1 = i0;
            let mut n1;
            loop {
                let mut tempq = z[4 * i0 - 3];
                z[4 * i0 - 3] += s.sigma;
                for k in i0 + 1..=s.n0 {
                    let tempe = z[4 * k - 5];
                    z[4 * k - 5] *= tempq / z[4 * k - 7];
                    tempq = z[4 * k - 3];
                    z[4 * k - 3] = z[4 * k - 3] + s.sigma + tempe - z[4 * k - 5];
                }
                // prepare to do this on the previous block if there is one
                if i1 > 1 {
                    n1 = i1 - 1;
                    while i1 >= 2 && z[4 * i1 - 5] >= 0.0 { i1 -= 1; }
                    s.sigma = -z[4 * n1 - 1];
                } else {
                    break;
                }
            }
            for k in 1..=n {
                z[2 * k - 1] = z[4 * k - 3];
                // only the block 1..n0 is unfinished, the rest of the e's must be zero
                if k < s.n0 { z[2 * k] = z[4 * k - 1]; } else { z[2 * k] = 0.0; }
            }
            return 2;
        }
    }
    3
}

/// `DLASQ3` (dlasq3.f): checks for deflation, computes a shift (`dlasq4`) and makes a dqds
/// step (`dlasq5`), or a dqd step (`dlasq6`) when the dqds step fails.
pub fn dlasq3(i0: i32, z: &mut [f64], s: &mut Sq, ieee: bool) {
    let mut z = M(z);
    let n0in = s.n0;
    let eps = EPS;
    let tol = eps * HUNDRD;
    let tol2 = tol * tol;
    // check for deflation
    loop {
        if s.n0 < i0 { return; }
        // which of the labels 20, 30 (then 40 or 50) and 40 is next
        let mut nn = 0;
        let to20;
        let mut to40 = false;
        if s.n0 == i0 {
            to20 = true;
        } else {
            nn = 4 * s.n0 + s.pp;
            if s.n0 == i0 + 1 {
                to20 = false;
                to40 = true;
            } else if z[nn - 5] > tol2 * (s.sigma + z[nn - 3]) && z[nn - 2 * s.pp - 4] > tol2 * z[nn - 7] {
                // 30: check whether e(n0-2) is negligible, 2 eigenvalues
                to20 = false;
                if z[nn - 9] > tol2 * s.sigma && z[nn - 2 * s.pp - 8] > tol2 * z[nn - 11] { break; }
                to40 = true;
            } else {
                to20 = true;
            }
        }
        if to20 {
            // e(n0-1) is negligible, 1 eigenvalue
            z[4 * s.n0 - 3] = z[4 * s.n0 + s.pp - 3] + s.sigma;
            s.n0 -= 1;
            continue;
        }
        debug_assert!(to40);
        if z[nn - 3] > z[nn - 7] {
            let t = z[nn - 3];
            z[nn - 3] = z[nn - 7];
            z[nn - 7] = t;
        }
        let mut t = 0.5 * ((z[nn - 7] - z[nn - 3]) + z[nn - 5]);
        if z[nn - 5] > z[nn - 3] * tol2 && t != 0.0 {
            let mut sv = z[nn - 3] * (z[nn - 5] / t);
            if sv <= t {
                sv = z[nn - 3] * (z[nn - 5] / (t * (1.0 + (1.0 + sv / t).sqrt())));
            } else {
                sv = z[nn - 3] * (z[nn - 5] / (t + t.sqrt() * (t + sv).sqrt()));
            }
            t = z[nn - 7] + (sv + z[nn - 5]);
            z[nn - 3] = z[nn - 3] * (z[nn - 7] / t);
            z[nn - 7] = t;
        }
        z[4 * s.n0 - 7] = z[nn - 7] + s.sigma;
        z[4 * s.n0 - 3] = z[nn - 3] + s.sigma;
        s.n0 -= 2;
    }
    // 50
    if s.pp == 2 { s.pp = 0; }
    let (n0, pp) = (s.n0, s.pp);
    // reverse the qd array, if warranted
    if s.dmin <= 0.0 || n0 < n0in {
        if CBIAS * z[4 * i0 + pp - 3] < z[4 * n0 + pp - 3] {
            let ipn4 = 4 * (i0 + n0);
            let mut j4 = 4 * i0;
            while j4 <= 2 * (i0 + n0 - 1) {
                let temp = z[j4 - 3];
                z[j4 - 3] = z[ipn4 - j4 - 3];
                z[ipn4 - j4 - 3] = temp;
                let temp = z[j4 - 2];
                z[j4 - 2] = z[ipn4 - j4 - 2];
                z[ipn4 - j4 - 2] = temp;
                let temp = z[j4 - 1];
                z[j4 - 1] = z[ipn4 - j4 - 5];
                z[ipn4 - j4 - 5] = temp;
                let temp = z[j4];
                z[j4] = z[ipn4 - j4 - 4];
                z[ipn4 - j4 - 4] = temp;
                j4 += 4;
            }
            if n0 - i0 <= 4 {
                z[4 * n0 + pp - 1] = z[4 * i0 + pp - 1];
                z[4 * n0 - pp] = z[4 * i0 - pp];
            }
            s.dmin2 = fmin(s.dmin2, z[4 * n0 + pp - 1]);
            z[4 * n0 + pp - 1] = fmin(fmin(z[4 * n0 + pp - 1], z[4 * i0 + pp - 1]), z[4 * i0 + pp + 3]);
            z[4 * n0 - pp] = fmin(fmin(z[4 * n0 - pp], z[4 * i0 - pp]), z[4 * i0 - pp + 4]);
            s.qmax = fmax(fmax(s.qmax, z[4 * i0 + pp - 3]), z[4 * i0 + pp + 1]);
            s.dmin = -0.0;
        }
    }
    // choose a shift
    dlasq4(i0, n0, z.0, pp, n0in, s.dmin, s.dmin1, s.dmin2, s.dn, s.dn1, s.dn2, &mut s.tau, &mut s.ttype, &mut s.g);
    // call dqds until dmin > 0
    let good; // true at label 90 without a dqd step
    loop {
        // 70
        dlasq5(i0, n0, z.0, pp, &mut s.tau, s.sigma, &mut s.dmin, &mut s.dmin1, &mut s.dmin2, &mut s.dn, &mut s.dn1, &mut s.dn2, ieee, eps);
        s.ndiv += n0 - i0 + 2;
        s.iter += 1;
        // check status
        if s.dmin >= 0.0 && s.dmin1 >= 0.0 {
            // success
            good = true;
            break;
        } else if s.dmin < 0.0 && s.dmin1 > 0.0 && z[4 * (n0 - 1) - pp] < tol * (s.sigma + s.dn1) && s.dn.abs() < tol * s.sigma {
            // convergence hidden by negative dn
            z[4 * (n0 - 1) - pp + 2] = 0.0;
            s.dmin = 0.0;
            good = true;
            break;
        } else if s.dmin < 0.0 {
            // tau too big: select new tau and try again
            s.nfail += 1;
            if s.ttype < -22 {
                // failed twice: play it safe
                s.tau = 0.0;
            } else if s.dmin1 > 0.0 {
                // late failure: gives excellent shift
                s.tau = (s.tau + s.dmin) * (1.0 - 2.0 * eps);
                s.ttype -= 11;
            } else {
                // early failure: divide by 4
                s.tau *= 0.25;
                s.ttype -= 12;
            }
        } else if s.dmin.is_nan() {
            // NaN
            if s.tau == 0.0 { good = false; break; }
            s.tau = 0.0;
        } else {
            // possible underflow: play it safe
            good = false;
            break;
        }
    }
    if !good {
        // 80: risk of underflow
        dlasq6(i0, n0, z.0, pp, &mut s.dmin, &mut s.dmin1, &mut s.dmin2, &mut s.dn, &mut s.dn1, &mut s.dn2);
        s.ndiv += n0 - i0 + 2;
        s.iter += 1;
        s.tau = 0.0;
    }
    // 90
    if s.tau < s.sigma {
        s.desig += s.tau;
        let t = s.sigma + s.desig;
        s.desig -= t - s.sigma;
        s.sigma = t;
    } else {
        let t = s.sigma + s.tau;
        s.desig = s.sigma - (t - s.tau) + s.desig;
        s.sigma = t;
    }
}

/// `DLASQ4` (dlasq4.f): an approximation `tau` to the smallest eigenvalue from the values of
/// `d` of the previous transform. Where the Fortran routine returns before it sets `TAU`,
/// `tau` keeps its value.
#[allow(clippy::too_many_arguments)]
pub fn dlasq4(i0: i32, n0: i32, z: &[f64], pp: i32, n0in: i32, dmin: f64, dmin1: f64, dmin2: f64, dn: f64, dn1: f64, dn2: f64, tau: &mut f64, ttype: &mut i32, g: &mut f64) {
    const CNST1: f64 = 0.5630;
    const CNST2: f64 = 1.010;
    const CNST3: f64 = 1.050;
    const QURTR: f64 = 0.250;
    const THIRD: f64 = 0.3330;
    const HALF: f64 = 0.50;
    let z = super::V(z);
    // a negative dmin forces the shift to take that absolute value; ttype records the
    // type of shift
    if dmin <= 0.0 {
        *tau = -dmin;
        *ttype = -1;
        return;
    }
    let nn = 4 * n0 + pp;
    let mut s = 0.0;
    if n0in == n0 {
        // no eigenvalues deflated
        if dmin == dn || dmin == dn1 {
            let mut b1 = z[nn - 3].sqrt() * z[nn - 5].sqrt();
            let mut b2 = z[nn - 7].sqrt() * z[nn - 9].sqrt();
            let mut a2 = z[nn - 7] + z[nn - 5];
            if dmin == dn && dmin1 == dn1 {
                // cases 2 and 3
                let gap2 = dmin2 - a2 - dmin2 * QURTR;
                let gap1 = if gap2 > 0.0 && gap2 > b2 { a2 - dn - (b2 / gap2) * b2 } else { a2 - dn - (b1 + b2) };
                if gap1 > 0.0 && gap1 > b1 {
                    s = fmax(dn - (b1 / gap1) * b1, HALF * dmin);
                    *ttype = -2;
                } else {
                    s = 0.0;
                    if dn > b1 { s = dn - b1; }
                    if a2 > (b1 + b2) { s = fmin(s, a2 - (b1 + b2)); }
                    s = fmax(s, THIRD * dmin);
                    *ttype = -3;
                }
            } else {
                // case 4
                *ttype = -4;
                s = QURTR * dmin;
                let gam;
                let mut np;
                if dmin == dn {
                    gam = dn;
                    a2 = 0.0;
                    if z[nn - 5] > z[nn - 7] { return; }
                    b2 = z[nn - 5] / z[nn - 7];
                    np = nn - 9;
                } else {
                    np = nn - 2 * pp;
                    gam = dn1;
                    if z[np - 4] > z[np - 2] { return; }
                    a2 = z[np - 4] / z[np - 2];
                    if z[nn - 9] > z[nn - 11] { return; }
                    b2 = z[nn - 9] / z[nn - 11];
                    np = nn - 13;
                }
                // approximate contribution to norm squared from i < nn-1
                a2 += b2;
                let mut i4 = np;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == 0.0 { break; }
                    b1 = b2;
                    if z[i4] > z[i4 - 2] { return; }
                    b2 *= z[i4] / z[i4 - 2];
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 { break; }
                    i4 -= 4;
                }
                a2 *= CNST3;
                // Rayleigh quotient residual bound
                if a2 < CNST1 { s = gam * (1.0 - a2.sqrt()) / (1.0 + a2); }
            }
        } else if dmin == dn2 {
            // case 5
            *ttype = -5;
            s = QURTR * dmin;
            // compute contribution to norm squared from i > nn-2
            let np = nn - 2 * pp;
            let mut b1 = z[np - 2];
            let mut b2 = z[np - 6];
            let gam = dn2;
            if z[np - 8] > b2 || z[np - 4] > b1 { return; }
            let mut a2 = (z[np - 8] / b2) * (1.0 + z[np - 4] / b1);
            // approximate contribution to norm squared from i < nn-2
            if n0 - i0 > 2 {
                b2 = z[nn - 13] / z[nn - 15];
                a2 += b2;
                let mut i4 = nn - 17;
                while i4 >= 4 * i0 - 1 + pp {
                    if b2 == 0.0 { break; }
                    b1 = b2;
                    if z[i4] > z[i4 - 2] { return; }
                    b2 *= z[i4] / z[i4 - 2];
                    a2 += b2;
                    if HUNDRD * fmax(b2, b1) < a2 || CNST1 < a2 { break; }
                    i4 -= 4;
                }
                a2 *= CNST3;
            }
            if a2 < CNST1 { s = gam * (1.0 - a2.sqrt()) / (1.0 + a2); }
        } else {
            // case 6, no information to guide us
            if *ttype == -6 {
                *g += THIRD * (1.0 - *g);
            } else if *ttype == -18 {
                *g = QURTR * THIRD;
            } else {
                *g = QURTR;
            }
            s = *g * dmin;
            *ttype = -6;
        }
    } else if n0in == n0 + 1 {
        // one eigenvalue just deflated: use dmin1, dn1 for dmin and dn
        if dmin1 == dn1 && dmin2 == dn2 {
            // cases 7 and 8
            *ttype = -7;
            s = THIRD * dmin1;
            if z[nn - 5] > z[nn - 7] { return; }
            let mut b1 = z[nn - 5] / z[nn - 7];
            let mut b2 = b1;
            if b2 != 0.0 {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    let a2 = b1;
                    if z[i4] > z[i4 - 2] { return; }
                    b1 *= z[i4] / z[i4 - 2];
                    b2 += b1;
                    if HUNDRD * fmax(b1, a2) < b2 { break; }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin1 / (1.0 + b2 * b2);
            let gap2 = HALF * dmin2 - a2;
            if gap2 > 0.0 && gap2 > b2 * a2 {
                s = fmax(s, a2 * (1.0 - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (1.0 - CNST2 * b2));
                *ttype = -8;
            }
        } else {
            // case 9
            s = QURTR * dmin1;
            if dmin1 == dn1 { s = HALF * dmin1; }
            *ttype = -9;
        }
    } else if n0in == n0 + 2 {
        // two eigenvalues deflated: use dmin2, dn2 for dmin and dn
        if dmin2 == dn2 && 2.0 * z[nn - 5] < z[nn - 7] {
            // cases 10 and 11
            *ttype = -10;
            s = THIRD * dmin2;
            if z[nn - 5] > z[nn - 7] { return; }
            let mut b1 = z[nn - 5] / z[nn - 7];
            let mut b2 = b1;
            if b2 != 0.0 {
                let mut i4 = 4 * n0 - 9 + pp;
                while i4 >= 4 * i0 - 1 + pp {
                    if z[i4] > z[i4 - 2] { return; }
                    b1 *= z[i4] / z[i4 - 2];
                    b2 += b1;
                    if HUNDRD * b1 < b2 { break; }
                    i4 -= 4;
                }
            }
            b2 = (CNST3 * b2).sqrt();
            let a2 = dmin2 / (1.0 + b2 * b2);
            let gap2 = z[nn - 7] + z[nn - 9] - z[nn - 11].sqrt() * z[nn - 9].sqrt() - a2;
            if gap2 > 0.0 && gap2 > b2 * a2 {
                s = fmax(s, a2 * (1.0 - CNST2 * a2 * (b2 / gap2) * b2));
            } else {
                s = fmax(s, a2 * (1.0 - CNST2 * b2));
            }
        } else {
            s = QURTR * dmin2;
            *ttype = -11;
        }
    } else if n0in > n0 + 2 {
        // case 12, more than two eigenvalues deflated: no information
        s = 0.0;
        *ttype = -12;
    }
    *tau = s;
}

/// `DLASQ5` (dlasq5.f): one dqds transform in ping-pong form with the shift `tau`, which is
/// set to zero when it is negligible. `dnm1` and `dnm2` are the `d(n0-1)` and `d(n0-2)`.
#[allow(clippy::too_many_arguments)]
pub fn dlasq5(i0: i32, n0: i32, z: &mut [f64], pp: i32, tau: &mut f64, sigma: f64, dmin: &mut f64, dmin1: &mut f64, dmin2: &mut f64, dn: &mut f64, dnm1: &mut f64, dnm2: &mut f64, ieee: bool, eps: f64) {
    let mut z = M(z);
    if (n0 - i0 - 1) <= 0 { return; }
    let dthresh = eps * (sigma + *tau);
    if *tau < dthresh * 0.5 { *tau = 0.0; }
    let tau = *tau;
    // with a shift that is zero, a d below the threshold is set to zero
    let thresh = tau == 0.0;
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[j4 + 4];
    let mut d = z[j4] - tau;
    *dmin = d;
    *dmin1 = -z[j4];
    if ieee {
        // code for IEEE arithmetic
        if pp == 0 {
            j4 = 4 * i0;
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 2] = d + z[j4 - 1];
                let temp = z[j4 + 1] / z[j4 - 2];
                d = d * temp - tau;
                if thresh && d < dthresh { d = 0.0; }
                *dmin = fmin(*dmin, d);
                z[j4] = z[j4 - 1] * temp;
                emin = fmin(z[j4], emin);
                j4 += 4;
            }
        } else {
            j4 = 4 * i0;
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 3] = d + z[j4];
                let temp = z[j4 + 2] / z[j4 - 3];
                d = d * temp - tau;
                if thresh && d < dthresh { d = 0.0; }
                *dmin = fmin(*dmin, d);
                z[j4 - 1] = z[j4] * temp;
                emin = fmin(z[j4 - 1], emin);
                j4 += 4;
            }
        }
        // unroll the last two steps
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm2 + z[j4p2];
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]) - tau;
        *dmin = fmin(*dmin, *dnm1);
        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm1 + z[j4p2];
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]) - tau;
        *dmin = fmin(*dmin, *dn);
    } else {
        // code for non IEEE arithmetic
        if pp == 0 {
            j4 = 4 * i0;
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 2] = d + z[j4 - 1];
                if d < 0.0 {
                    return;
                } else {
                    z[j4] = z[j4 + 1] * (z[j4 - 1] / z[j4 - 2]);
                    d = z[j4 + 1] * (d / z[j4 - 2]) - tau;
                }
                if thresh && d < dthresh { d = 0.0; }
                *dmin = fmin(*dmin, d);
                emin = fmin(emin, z[j4]);
                j4 += 4;
            }
        } else {
            j4 = 4 * i0;
            while j4 <= 4 * (n0 - 3) {
                z[j4 - 3] = d + z[j4];
                if d < 0.0 {
                    return;
                } else {
                    z[j4 - 1] = z[j4 + 2] * (z[j4] / z[j4 - 3]);
                    d = z[j4 + 2] * (d / z[j4 - 3]) - tau;
                }
                if thresh && d < dthresh { d = 0.0; }
                *dmin = fmin(*dmin, d);
                emin = fmin(emin, z[j4 - 1]);
                j4 += 4;
            }
        }
        // unroll the last two steps
        *dnm2 = d;
        *dmin2 = *dmin;
        j4 = 4 * (n0 - 2) - pp;
        let mut j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm2 + z[j4p2];
        if *dnm2 < 0.0 {
            return;
        } else {
            z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
            *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]) - tau;
        }
        *dmin = fmin(*dmin, *dnm1);
        *dmin1 = *dmin;
        j4 += 4;
        j4p2 = j4 + 2 * pp - 1;
        z[j4 - 2] = *dnm1 + z[j4p2];
        if *dnm1 < 0.0 {
            return;
        } else {
            z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
            *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]) - tau;
        }
        *dmin = fmin(*dmin, *dn);
    }
    z[j4 + 2] = *dn;
    z[4 * n0 - pp] = emin;
}

/// `DLASQ6` (dlasq6.f): one dqd transform (the shift is zero) in ping-pong form, with
/// protection against underflow and overflow.
#[allow(clippy::too_many_arguments)]
pub fn dlasq6(i0: i32, n0: i32, z: &mut [f64], pp: i32, dmin: &mut f64, dmin1: &mut f64, dmin2: &mut f64, dn: &mut f64, dnm1: &mut f64, dnm2: &mut f64) {
    let mut z = M(z);
    if (n0 - i0 - 1) <= 0 { return; }
    let mut j4 = 4 * i0 + pp - 3;
    let mut emin = z[j4 + 4];
    let mut d = z[j4];
    *dmin = d;
    if pp == 0 {
        j4 = 4 * i0;
        while j4 <= 4 * (n0 - 3) {
            z[j4 - 2] = d + z[j4 - 1];
            if z[j4 - 2] == 0.0 {
                z[j4] = 0.0;
                d = z[j4 + 1];
                *dmin = d;
                emin = 0.0;
            } else if SAFMIN * z[j4 + 1] < z[j4 - 2] && SAFMIN * z[j4 - 2] < z[j4 + 1] {
                let temp = z[j4 + 1] / z[j4 - 2];
                z[j4] = z[j4 - 1] * temp;
                d *= temp;
            } else {
                z[j4] = z[j4 + 1] * (z[j4 - 1] / z[j4 - 2]);
                d = z[j4 + 1] * (d / z[j4 - 2]);
            }
            *dmin = fmin(*dmin, d);
            emin = fmin(emin, z[j4]);
            j4 += 4;
        }
    } else {
        j4 = 4 * i0;
        while j4 <= 4 * (n0 - 3) {
            z[j4 - 3] = d + z[j4];
            if z[j4 - 3] == 0.0 {
                z[j4 - 1] = 0.0;
                d = z[j4 + 2];
                *dmin = d;
                emin = 0.0;
            } else if SAFMIN * z[j4 + 2] < z[j4 - 3] && SAFMIN * z[j4 - 3] < z[j4 + 2] {
                let temp = z[j4 + 2] / z[j4 - 3];
                z[j4 - 1] = z[j4] * temp;
                d *= temp;
            } else {
                z[j4 - 1] = z[j4 + 2] * (z[j4] / z[j4 - 3]);
                d = z[j4 + 2] * (d / z[j4 - 3]);
            }
            *dmin = fmin(*dmin, d);
            emin = fmin(emin, z[j4 - 1]);
            j4 += 4;
        }
    }
    // unroll the last two steps
    *dnm2 = d;
    *dmin2 = *dmin;
    j4 = 4 * (n0 - 2) - pp;
    let mut j4p2 = j4 + 2 * pp - 1;
    z[j4 - 2] = *dnm2 + z[j4p2];
    if z[j4 - 2] == 0.0 {
        z[j4] = 0.0;
        *dnm1 = z[j4p2 + 2];
        *dmin = *dnm1;
        emin = 0.0;
    } else if SAFMIN * z[j4p2 + 2] < z[j4 - 2] && SAFMIN * z[j4 - 2] < z[j4p2 + 2] {
        let temp = z[j4p2 + 2] / z[j4 - 2];
        z[j4] = z[j4p2] * temp;
        *dnm1 = *dnm2 * temp;
    } else {
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dnm1 = z[j4p2 + 2] * (*dnm2 / z[j4 - 2]);
    }
    *dmin = fmin(*dmin, *dnm1);
    *dmin1 = *dmin;
    j4 += 4;
    j4p2 = j4 + 2 * pp - 1;
    z[j4 - 2] = *dnm1 + z[j4p2];
    if z[j4 - 2] == 0.0 {
        z[j4] = 0.0;
        *dn = z[j4p2 + 2];
        *dmin = *dn;
        emin = 0.0;
    } else if SAFMIN * z[j4p2 + 2] < z[j4 - 2] && SAFMIN * z[j4 - 2] < z[j4p2 + 2] {
        let temp = z[j4p2 + 2] / z[j4 - 2];
        z[j4] = z[j4p2] * temp;
        *dn = *dnm1 * temp;
    } else {
        z[j4] = z[j4p2 + 2] * (z[j4p2] / z[j4 - 2]);
        *dn = z[j4p2 + 2] * (*dnm1 / z[j4 - 2]);
    }
    *dmin = fmin(*dmin, *dn);
    z[j4 + 2] = *dn;
    z[4 * n0 - pp] = emin;
}
