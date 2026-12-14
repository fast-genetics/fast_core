// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The upper tail of the chi-square distribution with one degree of freedom, as GCTA 1.95.4
//! computes it.
//!
//! GCTA calls `StatFunc::pchisq(x, 1)`, which is DCDFLIB's `cdfchi` -> `cumchi` -> `cumgam`
//! -> `gratio` with shape a = 0.5. For that shape `gratio` only uses `erf1` (x < 0.25) and
//! `erfc1` (x >= 0.25). This crate repeats those routines operation for operation, as GCTA's
//! release build runs them on x86-64 (no fused multiply-add). `exp` is glibc 2.39's
//! (`fast_libm`), so every platform gives the same bits.
//!
//! The answer key (`tests/pchisq1_fixture.tsv`) is made from GCTA's own copy of DCDFLIB by
//! `validation/dcdflib/make_key.sh`. DCDFLIB is in the public domain.

use fast_libm::exp as c_exp;
const C: f64 = 0.564189583547756;
const A: [f64; 5] = [
    0.771058495001320e-04,
    -0.133733772997339e-02,
    0.323076579225834e-01,
    0.479137145607681e-01,
    0.128379167095513e+00,
];
const B: [f64; 3] = [0.301048631703895e-02, 0.538971687740286e-01, 0.375795757275549e+00];
const P: [f64; 8] = [
    -1.36864857382717e-07,
    5.64195517478974e-01,
    7.21175825088309e+00,
    4.31622272220567e+01,
    1.52989285046940e+02,
    3.39320816734344e+02,
    4.51918953711873e+02,
    3.00459261020162e+02,
];
const Q: [f64; 8] = [
    1.00000000000000e+00,
    1.27827273196294e+01,
    7.70001529352295e+01,
    2.77585444743988e+02,
    6.38980264465631e+02,
    9.31354094850610e+02,
    7.90950925327898e+02,
    3.00459260956983e+02,
];
const R: [f64; 5] = [
    2.10144126479064e+00,
    2.62370141675169e+01,
    2.13688200555087e+01,
    4.65807828718470e+00,
    2.82094791773523e-01,
];
const S: [f64; 4] = [9.41537750555460e+01, 1.87114811799590e+02, 9.90191814623914e+01, 1.80124575948747e+01];

/// DCDFLIB erf1.
fn erf1(x: f64) -> f64 {
    let ax = x.abs();
    if !(ax > 0.5) {
        let t = x * x;
        let top = (((A[0] * t + A[1]) * t + A[2]) * t + A[3]) * t + A[4] + 1.0;
        let bot = ((B[0] * t + B[1]) * t + B[2]) * t + 1.0;
        return x * (top / bot);
    }
    if !(ax > 4.0) {
        let top = ((((((P[0] * ax + P[1]) * ax + P[2]) * ax + P[3]) * ax + P[4]) * ax + P[5]) * ax + P[6]) * ax + P[7];
        let bot = ((((((Q[0] * ax + Q[1]) * ax + Q[2]) * ax + Q[3]) * ax + Q[4]) * ax + Q[5]) * ax + Q[6]) * ax + Q[7];
        let mut e = 0.5 + (0.5 - c_exp(-(x * x)) * top / bot);
        if x < 0.0 {
            e = -e;
        }
        return e;
    }
    if !(ax >= 5.8) {
        let x2 = x * x;
        let t = 1.0 / x2;
        let top = (((R[0] * t + R[1]) * t + R[2]) * t + R[3]) * t + R[4];
        let bot = (((S[0] * t + S[1]) * t + S[2]) * t + S[3]) * t + 1.0;
        let mut e = (C - top / (x2 * bot)) / ax;
        e = 0.5 + (0.5 - c_exp(-x2) * e);
        if x < 0.0 {
            e = -e;
        }
        return e;
    }
    // fifdsign(1.0, x)
    if x < 0.0 {
        -1.0
    } else {
        1.0
    }
}

/// DCDFLIB exparg(1): the largest negative w for which exp(w) can be computed.
fn exparg1() -> f64 {
    // base 2, minimum exponent -1021: m = -1021 - 1
    let lnb: f64 = 0.69314718055995;
    0.99999 * ((-1022.0f64) * lnb)
}

/// DCDFLIB erfc1 with ind = 0.
fn erfc1_ind0(x: f64) -> f64 {
    let ax = x.abs();
    let mut erfc1: f64;
    if !(ax > 0.5) {
        let t = x * x;
        let top = (((A[0] * t + A[1]) * t + A[2]) * t + A[3]) * t + A[4] + 1.0;
        let bot = ((B[0] * t + B[1]) * t + B[2]) * t + 1.0;
        return 0.5 + (0.5 - x * (top / bot));
    }
    if !(ax > 4.0) {
        let top = ((((((P[0] * ax + P[1]) * ax + P[2]) * ax + P[3]) * ax + P[4]) * ax + P[5]) * ax + P[6]) * ax + P[7];
        let bot = ((((((Q[0] * ax + Q[1]) * ax + Q[2]) * ax + Q[3]) * ax + Q[4]) * ax + Q[5]) * ax + Q[6]) * ax + Q[7];
        erfc1 = top / bot;
    } else {
        if x <= -5.6 {
            return 2.0;
        }
        if x > 100.0 {
            return 0.0;
        }
        if x * x > -exparg1() {
            return 0.0;
        }
        // pow(1.0/x, 2.0): compilers expand a square to a multiplication
        let y = 1.0 / x;
        let t = y * y;
        let top = (((R[0] * t + R[1]) * t + R[2]) * t + R[3]) * t + R[4];
        let bot = (((S[0] * t + S[1]) * t + S[2]) * t + S[3]) * t + 1.0;
        erfc1 = (C - t * top / bot) / ax;
    }
    let w = x * x;
    let t = w;
    let e = w - t;
    erfc1 = (0.5 + (0.5 - e)) * c_exp(-t) * erfc1;
    if x < 0.0 {
        erfc1 = 2.0 - erfc1;
    }
    erfc1
}

/// `StatFunc::pchisq(x, 1)`: P(chi-square with 1 df > x). Returns -9 for x < 0, as GCTA does.
pub fn pchisq1(x: f64) -> f64 {
    if x < 0.0 {
        return -9.0;
    }
    // cdfchi, which = 1: argument checks pass for x >= 0 (and for NaN), df = 1
    // cumchi
    let a: f64 = 0.5;
    let xx = x * 0.5;
    // cumgam
    if xx <= 0.0 {
        return 1.0;
    }
    // gratio(a, xx, ans, qans, 0)
    if a * xx == 0.0 {
        // S420: x <= a -> ans = 0, qans = 1
        return 1.0;
    }
    if xx >= 0.25 {
        erfc1_ind0(xx.sqrt())
    } else {
        let ans = erf1(xx.sqrt());
        0.5 + (0.5 - ans)
    }
}

/// DCDFLIB built without optimisation, as PWCoCo 1.1.1's README builds its own copy (no `-O`).
/// The code is the same, but without optimisation g++ calls glibc's `pow` for `pow(1.0/x, 2.0)`
/// in `erfc1`, where at `-O3` it multiplies; glibc's `pow` (here `fast_libm::pow`) is not always
/// the correctly rounded square. Of the 24,826 arguments of the key one gives another last bit
/// than [`crate::pchisq1`] (`tests/pchisq1_o0_fixture.tsv`, made by
/// `validation/dcdflib/make_key_o0.sh`). The functions above are left as they are; this module
/// repeats the two that change.
pub mod o0 {
    use super::{erf1, exparg1, C, P, Q, R, S};
    use fast_libm::exp as c_exp;

    /// DCDFLIB erfc1 with ind = 0, with `pow(1.0/x, 2.0)` by glibc's `pow`.
    fn erfc1_ind0(x: f64) -> f64 {
        let ax = x.abs();
        let mut erfc1: f64;
        if !(ax > 0.5) {
            return super::erfc1_ind0(x);
        }
        if !(ax > 4.0) {
            let top = ((((((P[0] * ax + P[1]) * ax + P[2]) * ax + P[3]) * ax + P[4]) * ax + P[5]) * ax + P[6]) * ax + P[7];
            let bot = ((((((Q[0] * ax + Q[1]) * ax + Q[2]) * ax + Q[3]) * ax + Q[4]) * ax + Q[5]) * ax + Q[6]) * ax + Q[7];
            erfc1 = top / bot;
        } else {
            if x <= -5.6 {
                return 2.0;
            }
            if x > 100.0 {
                return 0.0;
            }
            if x * x > -exparg1() {
                return 0.0;
            }
            let t = fast_libm::pow(1.0 / x, 2.0);
            let top = (((R[0] * t + R[1]) * t + R[2]) * t + R[3]) * t + R[4];
            let bot = (((S[0] * t + S[1]) * t + S[2]) * t + S[3]) * t + 1.0;
            erfc1 = (C - t * top / bot) / ax;
        }
        let w = x * x;
        let t = w;
        let e = w - t;
        erfc1 = (0.5 + (0.5 - e)) * c_exp(-t) * erfc1;
        if x < 0.0 {
            erfc1 = 2.0 - erfc1;
        }
        erfc1
    }

    /// PWCoCo's `pchisq(x, 1)` (`src/helper_funcs.cpp`, the same code as GCTA's
    /// `StatFunc::pchisq`) built without optimisation: P(chi-square with 1 df > x), -9 for x < 0.
    pub fn pchisq1(x: f64) -> f64 {
        if x < 0.0 {
            return -9.0;
        }
        let a: f64 = 0.5;
        let xx = x * 0.5;
        if xx <= 0.0 {
            return 1.0;
        }
        if a * xx == 0.0 {
            return 1.0;
        }
        if xx >= 0.25 {
            erfc1_ind0(xx.sqrt())
        } else {
            let ans = erf1(xx.sqrt());
            0.5 + (0.5 - ans)
        }
    }
}
