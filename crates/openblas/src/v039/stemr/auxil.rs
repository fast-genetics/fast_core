// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The small routines of LAPACK 3.9.0 that the tridiagonal eigensolvers call: `dlasrt`,
//! `dlanst`, `dlae2`, `dlaev2`, `dlapy2`, `dlascl`, `dlaruv` and `dlarnv`.
use super::{fmax, fmin, M, SAFMIN};

/// `DLASRT(ID, N, D, INFO)` (dlasrt.f): sorts `d` in decreasing (`id == b'D'`) or increasing
/// (`b'I'`) order, by quicksort with insertion sort for pieces of at most 21 numbers.
pub fn dlasrt(id: u8, n: i32, d: &mut [f64]) {
    const SELECT: i32 = 20;
    let mut d = M(d);
    let dir = if id == b'D' { 0 } else { 1 };
    if n <= 1 { return; }
    let mut stack = [[0i32; 2]; 33];
    let mut stkpnt = 1usize;
    stack[1] = [1, n];
    loop {
        let start = stack[stkpnt][0];
        let endd = stack[stkpnt][1];
        stkpnt -= 1;
        if endd - start <= SELECT && endd - start > 0 {
            // insertion sort
            if dir == 0 {
                for i in start + 1..=endd {
                    let mut j = i;
                    while j >= start + 1 {
                        if d[j] > d[j - 1] { let dmnmx = d[j]; d[j] = d[j - 1]; d[j - 1] = dmnmx; } else { break; }
                        j -= 1;
                    }
                }
            } else {
                for i in start + 1..=endd {
                    let mut j = i;
                    while j >= start + 1 {
                        if d[j] < d[j - 1] { let dmnmx = d[j]; d[j] = d[j - 1]; d[j - 1] = dmnmx; } else { break; }
                        j -= 1;
                    }
                }
            }
        } else if endd - start > SELECT {
            // the pivot: the median of the first, the last and the middle number
            let d1 = d[start];
            let d2 = d[endd];
            let mut i = (start + endd) / 2;
            let d3 = d[i];
            let dmnmx = if d1 < d2 {
                if d3 < d1 { d1 } else if d3 < d2 { d3 } else { d2 }
            } else if d3 < d2 { d2 } else if d3 < d1 { d3 } else { d1 };
            i = start - 1;
            let mut j = endd + 1;
            if dir == 0 {
                loop {
                    loop { j -= 1; if !(d[j] < dmnmx) { break; } }
                    loop { i += 1; if !(d[i] > dmnmx) { break; } }
                    if i < j { let tmp = d[i]; d[i] = d[j]; d[j] = tmp; } else { break; }
                }
            } else {
                loop {
                    loop { j -= 1; if !(d[j] > dmnmx) { break; } }
                    loop { i += 1; if !(d[i] < dmnmx) { break; } }
                    if i < j { let tmp = d[i]; d[i] = d[j]; d[j] = tmp; } else { break; }
                }
            }
            if j - start > endd - j - 1 {
                stkpnt += 1; stack[stkpnt] = [start, j];
                stkpnt += 1; stack[stkpnt] = [j + 1, endd];
            } else {
                stkpnt += 1; stack[stkpnt] = [j + 1, endd];
                stkpnt += 1; stack[stkpnt] = [start, j];
            }
        }
        if stkpnt == 0 { break; }
    }
}

/// `DLANST('M', N, D, E)` (dlanst.f): the largest absolute value of a symmetric tridiagonal
/// matrix, a NaN if it holds one.
pub fn dlanst_m(n: i32, d: &[f64], e: &[f64]) -> f64 {
    if n <= 0 { return 0.0; }
    let mut anorm = d[(n - 1) as usize].abs();
    for i in 0..(n - 1) as usize {
        let mut sum = d[i].abs();
        if anorm < sum || sum.is_nan() { anorm = sum; }
        sum = e[i].abs();
        if anorm < sum || sum.is_nan() { anorm = sum; }
    }
    anorm
}

/// `DLAE2(A, B, C, RT1, RT2)` (dlae2.f): the eigenvalues of the 2 by 2 symmetric matrix
/// `[a b; b c]`, `rt1` the one of larger absolute value.
pub fn dlae2(a: f64, b: f64, c: f64) -> (f64, f64) {
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab { let q = ab / adf; adf * (1.0 + q * q).sqrt() }
        else if adf < ab { let q = adf / ab; ab * (1.0 + q * q).sqrt() }
        else { ab * 2.0f64.sqrt() };
    if sm < 0.0 {
        let rt1 = 0.5 * (sm - rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b)
    } else if sm > 0.0 {
        let rt1 = 0.5 * (sm + rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b)
    } else {
        (0.5 * rt, -0.5 * rt)
    }
}

/// `DLAEV2(A, B, C, RT1, RT2, CS1, SN1)` (dlaev2.f): the eigenvalues of `[a b; b c]` and
/// the unit eigenvector `(cs1, sn1)` of `rt1`. Returns `(rt1, rt2, cs1, sn1)`.
pub fn dlaev2(a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab { let q = ab / adf; adf * (1.0 + q * q).sqrt() }
        else if adf < ab { let q = adf / ab; ab * (1.0 + q * q).sqrt() }
        else { ab * 2.0f64.sqrt() };
    let (rt1, rt2, sgn1);
    if sm < 0.0 {
        rt1 = 0.5 * (sm - rt);
        sgn1 = -1;
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
    } else if sm > 0.0 {
        rt1 = 0.5 * (sm + rt);
        sgn1 = 1;
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
    } else {
        rt1 = 0.5 * rt;
        rt2 = -0.5 * rt;
        sgn1 = 1;
    }
    let (cs, sgn2) = if df >= 0.0 { (df + rt, 1) } else { (df - rt, -1) };
    let acs = cs.abs();
    let (mut cs1, mut sn1);
    if acs > ab {
        let ct = -tb / cs;
        sn1 = 1.0 / (1.0 + ct * ct).sqrt();
        cs1 = ct * sn1;
    } else if ab == 0.0 {
        cs1 = 1.0;
        sn1 = 0.0;
    } else {
        let tn = -cs / tb;
        cs1 = 1.0 / (1.0 + tn * tn).sqrt();
        sn1 = tn * cs1;
    }
    if sgn1 == sgn2 {
        let tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }
    (rt1, rt2, cs1, sn1)
}

/// `DLAPY2(X, Y)` (dlapy2.f): `sqrt(x**2 + y**2)` without unnecessary overflow.
pub fn dlapy2(x: f64, y: f64) -> f64 {
    let x_is_nan = x.is_nan();
    let y_is_nan = y.is_nan();
    let mut r = 0.0;
    if x_is_nan { r = x; }
    if y_is_nan { r = y; }
    if !(x_is_nan || y_is_nan) {
        let xabs = x.abs();
        let yabs = y.abs();
        let w = fmax(xabs, yabs);
        let z = fmin(xabs, yabs);
        if z == 0.0 { r = w; } else { let q = z / w; r = w * (1.0 + q * q).sqrt(); }
    }
    r
}

/// `DLASCL('G', 0, 0, CFROM, CTO, M, 1, A, LDA, INFO)` (dlascl.f) for a vector: every
/// element times `cto / cfrom`, in steps that neither overflow nor underflow.
pub fn dlascl_g(cfrom: f64, cto: f64, m: i32, a: &mut [f64]) {
    if m <= 0 { return; }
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
        for x in a[..m as usize].iter_mut() { *x *= mul; }
        if done { break; }
    }
}

/// The multipliers of `DLARUV` (dlaruv.f): row `i` is the multiplier of the generator to
/// the power `i`, in four digits of base 4096.
#[rustfmt::skip]
const MM: [[i32; 4]; 128] = [
    [494, 322, 2508, 2549], [2637, 789, 3754, 1145], [255, 1440, 1766, 2253], [2008, 752, 3572, 305],
    [1253, 2859, 2893, 3301], [3344, 123, 307, 1065], [4084, 1848, 1297, 3133], [1739, 643, 3966, 2913],
    [3143, 2405, 758, 3285], [3468, 2638, 2598, 1241], [688, 2344, 3406, 1197], [1657, 46, 2922, 3729],
    [1238, 3814, 1038, 2501], [3166, 913, 2934, 1673], [1292, 3649, 2091, 541], [3422, 339, 2451, 2753],
    [1270, 3808, 1580, 949], [2016, 822, 1958, 2361], [154, 2832, 2055, 1165], [2862, 3078, 1507, 4081],
    [697, 3633, 1078, 2725], [1706, 2970, 3273, 3305], [491, 637, 17, 3069], [931, 2249, 854, 3617],
    [1444, 2081, 2916, 3733], [444, 4019, 3971, 409], [3577, 1478, 2889, 2157], [3944, 242, 3831, 1361],
    [2184, 481, 2621, 3973], [1661, 2075, 1541, 1865], [3482, 4058, 893, 2525], [657, 622, 736, 1409],
    [3023, 3376, 3992, 3445], [3618, 812, 787, 3577], [1267, 234, 2125, 77], [1828, 641, 2364, 3761],
    [164, 4005, 2460, 2149], [3798, 1122, 257, 1449], [3087, 3135, 1574, 3005], [2400, 2640, 3912, 225],
    [2870, 2302, 1216, 85], [3876, 40, 3248, 3673], [1905, 1832, 3401, 3117], [1593, 2247, 2124, 3089],
    [1797, 2034, 2762, 1349], [1234, 2637, 149, 2057], [3460, 1287, 2245, 413], [328, 1691, 166, 65],
    [2861, 496, 466, 1845], [1950, 1597, 4018, 697], [617, 2394, 1399, 3085], [2070, 2584, 190, 3441],
    [3331, 1843, 2879, 1573], [769, 336, 153, 3689], [1558, 1472, 2320, 2941], [2412, 2407, 18, 929],
    [2800, 433, 712, 533], [189, 2096, 2159, 2841], [287, 1761, 2318, 4077], [2045, 2810, 2091, 721],
    [1227, 566, 3443, 2821], [2838, 442, 1510, 2249], [209, 41, 449, 2397], [2770, 1238, 1956, 2817],
    [3654, 1086, 2201, 245], [3993, 603, 3137, 1913], [192, 840, 3399, 1997], [2253, 3168, 1321, 3121],
    [3491, 1499, 2271, 997], [2889, 1084, 3667, 1833], [2857, 3438, 2703, 2877], [2094, 2408, 629, 1633],
    [1818, 1589, 2365, 981], [688, 2391, 2431, 2009], [1407, 288, 1113, 941], [634, 26, 3922, 2449],
    [3231, 512, 2554, 197], [815, 1456, 184, 2441], [3524, 171, 2099, 285], [1914, 1677, 3228, 1473],
    [516, 2657, 4012, 2741], [164, 2270, 1921, 3129], [303, 2587, 3452, 909], [2144, 2961, 3901, 2801],
    [3480, 1970, 572, 421], [119, 1817, 3309, 4073], [3357, 676, 3171, 2813], [837, 1410, 817, 2337],
    [2826, 3723, 3039, 1429], [2332, 2803, 1696, 1177], [2089, 3185, 1256, 1901], [3780, 184, 3715, 81],
    [1700, 663, 2077, 1669], [3712, 499, 3019, 2633], [150, 3784, 1497, 2269], [2000, 1631, 1101, 129],
    [3375, 1925, 717, 1141], [1621, 3912, 51, 249], [3090, 1398, 981, 3917], [3765, 1349, 1978, 2481],
    [1149, 1441, 1813, 3941], [3146, 2224, 3881, 2217], [33, 2411, 76, 2749], [3082, 1907, 3846, 3041],
    [2741, 3192, 3694, 1877], [359, 2786, 1682, 345], [3316, 382, 124, 2861], [1749, 37, 1660, 1809],
    [185, 759, 3997, 3141], [2784, 2948, 479, 2825], [2202, 1862, 1141, 157], [2199, 3802, 886, 2881],
    [1364, 2423, 3514, 3637], [1244, 2051, 1301, 1465], [2020, 2295, 3604, 2829], [3160, 1332, 1888, 2161],
    [2785, 1832, 1836, 3365], [2772, 2405, 1990, 361], [1217, 3638, 2058, 2685], [1822, 3661, 692, 3745],
    [1245, 327, 1194, 2325], [2252, 3660, 20, 3609], [3904, 716, 3285, 3821], [2774, 1842, 2046, 3537],
    [997, 3987, 2107, 517], [2573, 1368, 3508, 3017], [1148, 1848, 3525, 2141], [545, 2366, 3801, 1537],
];

/// `DLARUV(ISEED, N, X)` (dlaruv.f): `n <= 128` numbers uniform in (0, 1) from the
/// multiplicative congruential generator with modulus 2**48; `iseed` is advanced.
pub fn dlaruv(iseed: &mut [i32; 4], n: i32, x: &mut [f64]) {
    const IPW2: i32 = 4096;
    const R: f64 = 1.0 / 4096.0;
    let mut i1 = iseed[0];
    let mut i2 = iseed[1];
    let mut i3 = iseed[2];
    let mut i4 = iseed[3];
    let (mut it1, mut it2, mut it3, mut it4) = (0, 0, 0, 0);
    for i in 0..n.min(128) as usize {
        loop {
            // multiply the seed by the i-th power of the multiplier modulo 2**48
            it4 = i4 * MM[i][3];
            it3 = it4 / IPW2;
            it4 -= IPW2 * it3;
            it3 = it3 + i3 * MM[i][3] + i4 * MM[i][2];
            it2 = it3 / IPW2;
            it3 -= IPW2 * it2;
            it2 = it2 + i2 * MM[i][3] + i3 * MM[i][2] + i4 * MM[i][1];
            it1 = it2 / IPW2;
            it2 -= IPW2 * it1;
            it1 = it1 + i1 * MM[i][3] + i2 * MM[i][2] + i3 * MM[i][1] + i4 * MM[i][0];
            it1 %= IPW2;
            x[i] = R * (it1 as f64 + R * (it2 as f64 + R * (it3 as f64 + R * it4 as f64)));
            if x[i] == 1.0 {
                // a number that rounds to 1 is not returned: the seed is moved on
                i1 += 2;
                i2 += 2;
                i3 += 2;
                i4 += 2;
            } else {
                break;
            }
        }
    }
    *iseed = [it1, it2, it3, it4];
}

/// `DLARNV(IDIST, ISEED, N, X)` (dlarnv.f) for `idist` 1 (uniform in (0, 1)) and 2
/// (uniform in (-1, 1)).
pub fn dlarnv(idist: i32, iseed: &mut [i32; 4], n: i32, x: &mut [f64]) {
    const LV: i32 = 128;
    let mut u = [0.0f64; 128];
    let mut iv = 1;
    while iv <= n {
        let il = (LV / 2).min(n - iv + 1);
        dlaruv(iseed, il, &mut u);
        for i in 1..=il {
            let k = (iv + i - 2) as usize;
            if idist == 1 { x[k] = u[(i - 1) as usize]; } else { x[k] = 2.0 * u[(i - 1) as usize] - 1.0; }
        }
        iv += LV / 2;
    }
}
