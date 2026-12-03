// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The part of scipy 1.15.0's `scipy/special/cdflib.c` (SciPy's C rewrite of the Fortran
//! CDFLIB, whose incomplete beta function is ACM TOMS 708 by Didonato and Morris) that
//! `scipy.special.stdtr` runs: `cdft_which1`, `cumt`, `cumbet`, `bratio` and every routine
//! `bratio` calls, operation for operation. `pow(x, 2)` is `x * x`, as GCC compiles it.
//! Where the C calls `exp`, `log` or `pow`, the port calls glibc's (`fast_libm`).
//!
//! `cumt` always calls `bratio` with b = 1/2, so only the branch of `bratio` for
//! min(a, b) <= 1 is reached (with `bpser`, `bup`, `brcmp1`, `bgrat`, `grat1`, `fpser`,
//! `apser`); `bfrac`, `basym` and `brcomp`, for min(a, b) > 1, are ported but no answer key
//! reaches them.

use fast_libm::{exp, log, pow};

const PI: f64 = 3.1415926535897932384626433832795028841971693993751;
const EPS: f64 = 2.220446049250313e-16; // spmpar[0]

fn alnrel(a: f64) -> f64 {
    const P: [f64; 3] = [-0.129418923021993e+01, 0.405303492862024e+00, -0.178874546012214e-01];
    const Q: [f64; 3] = [-0.162752256355323e+01, 0.747811014037616e+00, -0.845104217945565e-01];
    if a.abs() > 0.375 {
        log(1. + a)
    } else {
        let t = a / (a + 2.);
        let t2 = t * t;
        let mut w = ((P[2] * t2 + P[1]) * t2 + P[0]) * t2 + 1.;
        w /= ((Q[2] * t2 + Q[1]) * t2 + Q[0]) * t2 + 1.;
        2. * t * w
    }
}

const CARR: [f64; 6] = [0.833333333333333e-01, -0.277777777760991e-02, 0.793650666825390e-03,
    -0.595202931351870e-03, 0.837308034031215e-03, -0.165322962780713e-02];

fn algdiv(a: f64, b: f64) -> f64 {
    let (h, c, x, d);
    if a > b {
        h = b / a;
        c = 1. / (1. + h);
        x = h / (1. + h);
        d = a + (b - 0.5);
    } else {
        h = a / b;
        c = h / (1. + h);
        x = 1. / (1. + h);
        d = b + (a - 0.5);
    }
    let x2 = x * x;
    let s3 = 1. + (x + x2);
    let s5 = 1. + (x + x2 * s3);
    let s7 = 1. + (x + x2 * s5);
    let s9 = 1. + (x + x2 * s7);
    let s11 = 1. + (x + x2 * s9);
    let t = (1. / b) * (1. / b);
    let mut w = (((((CARR[5] * s11) * t + CARR[4] * s9) * t + CARR[3] * s7) * t + CARR[2] * s5) * t + CARR[1] * s3) * t
        + CARR[0];
    w *= c / b;
    let u = d * alnrel(a / b);
    let v = a * (log(b) - 1.);
    if u > v { (w - v) - u } else { (w - u) - v }
}

fn bcorr(a0: f64, b0: f64) -> f64 {
    let a = f64::min(a0, b0);
    let b = f64::max(a0, b0);
    let h = a / b;
    let c = h / (1. + h);
    let x = 1. / (1. + h);
    let x2 = x * x;
    let s3 = 1. + (x + x2);
    let s5 = 1. + (x + x2 * s3);
    let s7 = 1. + (x + x2 * s5);
    let s9 = 1. + (x + x2 * s7);
    let s11 = 1. + (x + x2 * s9);
    let mut t = (1. / b) * (1. / b);
    let mut w = (((((CARR[5] * s11) * t + CARR[4] * s9) * t + CARR[3] * s7) * t + CARR[2] * s5) * t + CARR[1] * s3) * t
        + CARR[0];
    w *= c / b;
    t = (1. / a) * (1. / a);
    ((((((CARR[5]) * t + CARR[4]) * t + CARR[3]) * t + CARR[2]) * t + CARR[1]) * t + CARR[0]) / a + w
}

fn gamln1(a: f64) -> f64 {
    const P: [f64; 7] = [0.577215664901533e+00, 0.844203922187225e+00, -0.168860593646662e+00, -0.780427615533591e+00,
        -0.402055799310489e+00, -0.673562214325671e-01, -0.271935708322958e-02];
    const Q: [f64; 6] = [0.288743195473681e+01, 0.312755088914843e+01, 0.156875193295039e+01, 0.361951990101499e+00,
        0.325038868253937e-01, 0.667465618796164e-03];
    const R: [f64; 6] = [0.422784335098467e+00, 0.848044614534529e+00, 0.565221050691933e+00, 0.156513060486551e+00,
        0.170502484022650e-01, 0.497958207639485e-03];
    const S: [f64; 5] = [0.124313399877507e+01, 0.548042109832463e+00, 0.101552187439830e+00, 0.713309612391000e-02,
        0.116165475989616e-03];
    if a < 0.6 {
        let top = (((((P[6] * a + P[5]) * a + P[4]) * a + P[3]) * a + P[2]) * a + P[1]) * a + P[0];
        let bot = (((((Q[5] * a + Q[4]) * a + Q[3]) * a + Q[2]) * a + Q[1]) * a + Q[0]) * a + 1.;
        let w = top / bot;
        -a * w
    } else {
        let x = (a - 0.5) - 0.5;
        let top = ((((R[5] * x + R[4]) * x + R[3]) * x + R[2]) * x + R[1]) * x + R[0];
        let bot = ((((S[4] * x + S[3]) * x + S[2]) * x + S[1]) * x + S[0]) * x + 1.;
        let w = top / bot;
        x * w
    }
}

fn gamln(a: f64) -> f64 {
    const D: f64 = 0.418938533204673;
    const C: [f64; 6] = [0.833333333333333e-01, -0.277777777760991e-02, 0.793650666825390e-03, -0.595202931351870e-03,
        0.837308034031215e-03, -0.165322962780713e-02];
    if a <= 0.8 {
        return gamln1(a) - log(a);
    }
    if a <= 2.25 {
        let t = (a - 0.5) - 0.5;
        return gamln1(t);
    }
    if a < 10. {
        let n = (a - 1.25) as i32;
        let mut t = a;
        let mut w = 1.0;
        for _ in 0..n {
            t -= 1.0;
            w *= t;
        }
        return gamln1(t - 1.) + log(w);
    }
    let t = (1. / a) * (1. / a);
    let w = (((((C[5] * t + C[4]) * t + C[3]) * t + C[2]) * t + C[1]) * t + C[0]) / a;
    (D + w) + (a - 0.5) * (log(a) - 1.)
}

fn gsumln(a: f64, b: f64) -> f64 {
    let x = a + b - 2.;
    if x <= 0.25 {
        return gamln1(1. + x);
    }
    if x <= 1.25 {
        return gamln1(x) + alnrel(x);
    }
    gamln1(x - 1.) + log(x * (1. + x))
}

fn betaln(a0: f64, b0: f64) -> f64 {
    const E: f64 = 0.918938533204673;
    let mut a = f64::min(a0, b0);
    let mut b = f64::max(a0, b0);
    if a >= 8.0 {
        let w = bcorr(a, b);
        let h = a / b;
        let c = h / (1. + h);
        let u = -(a - 0.5) * log(c);
        let v = b * alnrel(h);
        return if u > v { (((-0.5 * log(b) + E) + w) - v) - u } else { (((-0.5 * log(b) + E) + w) - u) - v };
    }
    if a < 1. {
        return if b > 8. { gamln(a) + algdiv(a, b) } else { gamln(a) + (gamln(b) - gamln(a + b)) };
    }
    let mut w = 0.;
    if a <= 2. {
        if b <= 2. {
            return gamln(a) + gamln(b) - gsumln(a, b);
        }
        if b >= 8. {
            return gamln(a) + algdiv(a, b);
        }
        w = 0.;
    }
    if a > 2. {
        if b <= 1000. {
            let n = (a - 1.) as i32;
            w = 1.;
            for _ in 0..n {
                a -= 1.0;
                let h = a / b;
                w *= h / (1. + h);
            }
            w = log(w);
            if b >= 8.0 {
                return w + gamln(a) + algdiv(a, b);
            }
        } else {
            let n = (a - 1.) as i32;
            w = 1.0;
            for _ in 0..n {
                a -= 1.0;
                w *= a / (1. + (a / b));
            }
            return (log(w) - n as f64 * log(b)) + (gamln(a) + algdiv(a, b));
        }
    }
    let n = (b - 1.) as i32;
    let mut z = 1.0;
    for _ in 0..n {
        b -= 1.0;
        z *= b / (a + b);
    }
    w + log(z) + (gamln(a) + gamln(b) - gsumln(a, b))
}

fn gam1(a: f64) -> f64 {
    const P: [f64; 7] = [0.577215664901533e+00, -0.409078193005776e+00, -0.230975380857675e+00, 0.597275330452234e-01,
        0.766968181649490e-02, -0.514889771323592e-02, 0.589597428611429e-03];
    const Q: [f64; 5] = [0.100000000000000e+01, 0.427569613095214e+00, 0.158451672430138e+00, 0.261132021441447e-01,
        0.423244297896961e-02];
    const R: [f64; 9] = [-0.422784335098468e+00, -0.771330383816272e+00, -0.244757765222226e+00, 0.118378989872749e+00,
        0.930357293360349e-03, -0.118290993445146e-01, 0.223047661158249e-02, 0.266505979058923e-03,
        -0.132674909766242e-03];
    const S: [f64; 2] = [0.273076135303957e+00, 0.559398236957378e-01];
    let d = a - 0.5;
    let t = if d > 0. { d - 0.5 } else { a };
    if t == 0.0 {
        return 0.0;
    }
    if t < 0. {
        let top = (((((((R[8] * t + R[7]) * t + R[6]) * t + R[5]) * t + R[4]) * t + R[3]) * t + R[2]) * t + R[1]) * t
            + R[0];
        let bot = (S[1] * t + S[0]) * t + 1.0;
        let w = top / bot;
        return if d > 0.0 { t * w / a } else { a * ((w + 0.5) + 0.5) };
    }
    let top = (((((P[6] * t + P[5]) * t + P[4]) * t + P[3]) * t + P[2]) * t + P[1]) * t + P[0];
    let bot = ((((Q[4] * t + Q[3]) * t + Q[2]) * t + Q[1]) * t) + 1.0;
    let w = top / bot;
    if d > 0.0 { (t / a) * ((w - 0.5) - 0.5) } else { a * w }
}

/// psi of cdflib, for x >= 0.5 only (the branch for x < 0.5 calls `tan`, which no argument
/// that `bratio` receives from `cumt` reaches).
fn psi(xx: f64) -> f64 {
    const P1: [f64; 7] = [0.895385022981970e-02, 0.477762828042627e+01, 0.142441585084029e+03, 0.118645200713425e+04,
        0.363351846806499e+04, 0.413810161269013e+04, 0.130560269827897e+04];
    const Q1: [f64; 6] = [0.448452573429826e+02, 0.520752771467162e+03, 0.221000799247830e+04, 0.364127349079381e+04,
        0.190831076596300e+04, 0.691091682714533e-05];
    const P2: [f64; 4] = [-0.212940445131011e+01, -0.701677227766759e+01, -0.448616543918019e+01, -0.648157123766197e+00];
    const Q2: [f64; 4] = [0.322703493791143e+02, 0.892920700481861e+02, 0.546117738103215e+02, 0.777788548522962e+01];
    const DX0: f64 = 1.461632144968362341262659542325721325;
    const XMAX1: f64 = 4503599627370496.0;
    let x = xx;
    let mut aug = 0.0;
    assert!(!(x < 0.5), "cdflib psi of an argument below 0.5 is not ported");
    if x <= 3.0 {
        let mut den = x;
        let mut upper = P1[0] * x;
        for i in 0..5 {
            den = (den + Q1[i]) * x;
            upper = (upper + P1[i + 1]) * x;
        }
        den = (upper + P1[6]) / (den + Q1[5]);
        let xmx0 = x - DX0;
        (den * xmx0) + aug
    } else {
        if x < XMAX1 {
            let w = 1. / (x * x);
            let mut den = w;
            let mut upper = P2[0] * w;
            for i in 0..3 {
                den = (den + Q2[i]) * w;
                upper = (upper + P2[i + 1]) * w;
            }
            aug += upper / (den + Q2[3]) - 0.5 / x;
        }
        aug + log(x)
    }
}

fn rexp(x: f64) -> f64 {
    const P: [f64; 2] = [0.914041914819518e-09, 0.238082361044469e-01];
    const Q: [f64; 4] = [-0.499999999085958e+00, 0.107141568980644e+00, -0.119041179760821e-01, 0.595130811860248e-03];
    if x.abs() <= 0.15 {
        x * (((P[1] * x + P[0]) * x + 1.) / ((((Q[3] * x + Q[2]) * x + Q[1]) * x + Q[0]) * x + 1.))
    } else {
        let w = exp(x);
        if x > 0. { w * (0.5 + (0.5 - 1. / w)) } else { (w - 0.5) - 0.5 }
    }
}

fn rlog1(x: f64) -> f64 {
    const A: f64 = 0.566749439387324e-01;
    const B: f64 = 0.456512608815524e-01;
    const P0: f64 = 0.333333333333333e+00;
    const P1: f64 = -0.224696413112536e+00;
    const P2: f64 = 0.620886815375787e-02;
    const Q1: f64 = -0.127408923933623e+01;
    const Q2: f64 = 0.354508718369557e+00;
    if (-0.39 <= x) && (x <= 0.57) {
        let (h, w1);
        if (-0.18 <= x) && (x <= 0.18) {
            h = x;
            w1 = 0.0;
        } else if x < -0.18 {
            h = (x + 0.3) / 0.7;
            w1 = A - h * 0.3;
        } else {
            h = 0.75 * x - 0.25;
            w1 = B + h / 3.0;
        }
        let r = h / (h + 2.);
        let t = r * r;
        let w = ((P2 * t + P1) * t + P0) / ((Q2 * t + Q1) * t + 1.);
        2. * t * (1. / (1. - r) - r * w) + w1
    } else {
        x - log((x + 0.5) + 0.5)
    }
}

const ERF_C: f64 = 0.564189583547756;
const ERF_A: [f64; 5] = [0.771058495001320e-04, -0.133733772997339e-02, 0.323076579225834e-01, 0.479137145607681e-01,
    0.128379167095513e+00];
const ERF_B: [f64; 3] = [0.301048631703895e-02, 0.538971687740286e-01, 0.375795757275549e+00];
const ERF_P: [f64; 8] = [-1.36864857382717e-07, 5.64195517478974e-01, 7.21175825088309e+00, 4.31622272220567e+01,
    1.52989285046940e+02, 3.39320816734344e+02, 4.51918953711873e+02, 3.00459261020162e+02];
const ERF_Q: [f64; 8] = [1.00000000000000e+00, 1.27827273196294e+01, 7.70001529352295e+01, 2.77585444743988e+02,
    6.38980264465631e+02, 9.31354094850610e+02, 7.90950925327898e+02, 3.00459260956983e+02];
const ERF_R: [f64; 5] = [2.10144126479064e+00, 2.62370141675169e+01, 2.13688200555087e+01, 4.65807828718470e+00,
    2.82094791773523e-01];
const ERF_S: [f64; 4] = [9.41537750555460e+01, 1.87114811799590e+02, 9.90191814623914e+01, 1.80124575948747e+01];

fn erf_pq(ax: f64) -> (f64, f64) {
    let (p, q) = (&ERF_P, &ERF_Q);
    let top = ((((((p[0] * ax + p[1]) * ax + p[2]) * ax + p[3]) * ax + p[4]) * ax + p[5]) * ax + p[6]) * ax + p[7];
    let bot = ((((((q[0] * ax + q[1]) * ax + q[2]) * ax + q[3]) * ax + q[4]) * ax + q[5]) * ax + q[6]) * ax + q[7];
    (top, bot)
}

fn cdflib_erf(x: f64) -> f64 {
    let (a, b, r, s) = (&ERF_A, &ERF_B, &ERF_R, &ERF_S);
    let ax = x.abs();
    if ax <= 0.5 {
        let t = x * x;
        let top = ((((a[0] * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4]) + 1.0;
        let bot = ((b[0] * t + b[1]) * t + b[2]) * t + 1.0;
        return x * (top / bot);
    }
    if ax <= 4.0 {
        let (top, bot) = erf_pq(ax);
        let t = 0.5 + (0.5 - exp(-x * x) * (top / bot));
        return if x < 0. { -t } else { t };
    }
    if ax < 5.8 {
        let t = (1. / x) * (1. / x);
        let top = (((r[0] * t + r[1]) * t + r[2]) * t + r[3]) * t + r[4];
        let bot = (((s[0] * t + s[1]) * t + s[2]) * t + s[3]) * t + 1.0;
        let t = 0.5 + (0.5 - exp(-x * x) * (ERF_C - top / (x * x * bot)) / ax);
        return if x < 0. { -t } else { t };
    }
    if x < 0. { -1. } else { 1. }
}

fn erfc1(ind: i32, x: f64) -> f64 {
    let (a, b, r, s) = (&ERF_A, &ERF_B, &ERF_R, &ERF_S);
    if x <= -5.6 {
        return if ind == 0 { 2.0 } else { 2. * exp(x * x) };
    }
    if (ind == 0) && (x > 26.64) {
        return 0.0;
    }
    let ax = x.abs();
    let mut result;
    if ax <= 0.5 {
        let t = x * x;
        let top = ((((a[0]) * t + a[1]) * t + a[2]) * t + a[3]) * t + a[4] + 1.0;
        let bot = (((b[0]) * t + b[1]) * t + b[2]) * t + 1.0;
        result = 0.5 + (0.5 - x * (top / bot));
        return if ind == 0 { result } else { result * exp(t) };
    } else if (0.5 < ax) && (ax <= 4.0) {
        let (top, bot) = erf_pq(ax);
        result = top / bot;
    } else {
        let t = (1. / x) * (1. / x);
        let top = (((r[0] * t + r[1]) * t + r[2]) * t + r[3]) * t + r[4];
        let bot = (((s[0] * t + s[1]) * t + s[2]) * t + s[3]) * t + 1.0;
        result = (ERF_C - t * (top / bot)) / ax;
    }
    if ind == 0 {
        result *= exp(-(x * x));
        if x < 0. { 2.0 - result } else { result }
    } else if x < 0. {
        2.0 * exp(x * x) - result
    } else {
        result
    }
}

fn esum(mu: i32, x: f64) -> f64 {
    let m = mu as f64;
    if x > 0.0 {
        if (mu > 0) || (m + x < 0.) { exp(m) * exp(x) } else { exp(m + x) }
    } else if (mu < 0) || (m + x > 0.) {
        exp(m) * exp(x)
    } else {
        exp(m + x)
    }
}

fn fpser(a: f64, b: f64, x: f64, eps: f64) -> f64 {
    let mut result = 1.0;
    if !(a <= 1e-3 * eps) {
        result = 0.0;
        let t = a * log(x);
        if t < -708. {
            return result;
        }
        result = exp(t);
    }
    result *= b / a;
    let tol = eps / a;
    let mut an = a + 1.0;
    let mut t = x;
    let mut s = t / an;
    loop {
        an += 1.;
        t *= x;
        let c = t / an;
        s += c;
        if !(c.abs() > tol) {
            break;
        }
    }
    result * (1. + a * s)
}

fn apser(a: f64, b: f64, x: f64, eps: f64) -> f64 {
    const G: f64 = 0.577215664901532860606512090082;
    let bx = b * x;
    let mut t = x - bx;
    let c = if b * eps > 0.02 { log(bx) + G + t } else { log(x) + psi(b) + G + t };
    let tol = 5. * eps * c.abs();
    let mut j = 1.0;
    let mut s = 0.0;
    loop {
        j += 1.;
        t *= x - bx / j;
        let aj = t / j;
        s += aj;
        if aj.abs() <= tol {
            break;
        }
    }
    -a * (c + s)
}

fn bpser(a: f64, b: f64, x: f64, eps: f64) -> f64 {
    let mut result = 0.0;
    if x == 0.0 {
        return 0.0;
    }
    let a0 = f64::min(a, b);
    if a0 < 1.0 {
        let mut b0 = f64::max(a, b);
        if b0 <= 1.0 {
            result = pow(x, a);
            if result == 0.0 {
                return 0.0;
            }
            let apb = a + b;
            let z = if apb > 1.0 {
                let u = a + b - 1.0;
                (1. + gam1(u)) / apb
            } else {
                1. + gam1(apb)
            };
            let c = (1. + gam1(a)) * (1. + gam1(b)) / z;
            result *= c * (b / apb);
        } else if b0 < 8. {
            let mut u = gamln1(a0);
            let m = (b0 - 1.0) as i32;
            if m > 0 {
                let mut c = 1.0;
                for _ in 0..m {
                    b0 -= 1.0;
                    c *= b0 / (a0 + b0);
                }
                u += log(c);
            }
            let z = a * log(x) - u;
            b0 -= 1.0;
            let apb = a0 + b0;
            let t = if apb > 1.0 {
                let u = a0 + b0 - 1.0;
                (1. + gam1(u)) / apb
            } else {
                1. + gam1(apb)
            };
            result = exp(z) * (a0 / a) * (1. + gam1(b0)) / t;
        } else if b0 >= 8. {
            let u = gamln1(a0) + algdiv(a0, b0);
            let z = a * log(x) - u;
            result = (a0 / a) * exp(z);
        }
    } else {
        let z = a * log(x) - betaln(a, b);
        result = exp(z) / a;
    }
    if (result == 0.) || (a <= 0.1 * eps) {
        return result;
    }
    let mut ssum = 0.0;
    let mut n = 0.;
    let mut c = 1.0;
    let tol = eps / a;
    loop {
        n += 1.0;
        c *= (0.5 + (0.5 - b / n)) * x;
        let w = c / (a + n);
        ssum += w;
        if !(w.abs() > tol) {
            break;
        }
    }
    result * (1. + a * ssum)
}

/// The part of `brcmp1` and `brcomp` for min(a, b) >= 8 up to the final exponential: returns
/// -(a u + b v) and x0.
fn brc_large(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    let (h, x0, y0, lmbda);
    if a > b {
        h = b / a;
        x0 = 1. / (1. + h);
        y0 = h / (1. + h);
        lmbda = (a + b) * y - b;
    } else {
        h = a / b;
        x0 = h / (1. + h);
        y0 = 1. / (1. + h);
        lmbda = a - (a + b) * x;
    }
    let mut e = -lmbda / a;
    let u = if e.abs() > 0.6 { e - log(x / x0) } else { rlog1(e) };
    e = lmbda / b;
    let v = if e.abs() > 0.6 { e - log(y / y0) } else { rlog1(e) };
    (-(a * u + b * v), x0)
}

fn brcmp1(mu: i32, a: f64, b: f64, x: f64, y: f64) -> f64 {
    let r2pi = 1. / (2. * PI).sqrt();
    let a0 = f64::min(a, b);
    if a0 >= 8.0 {
        let (arg, x0) = brc_large(a, b, x, y);
        let z = esum(mu, arg);
        return r2pi * (b * x0).sqrt() * z * exp(-bcorr(a, b));
    }
    let (mut lnx, mut lny) = (1., 1.);
    if (x > 0.375) && (y > 0.375) {
        lnx = log(x);
        lny = log(y);
    } else if (x > 0.375) && (y <= 0.375) {
        lnx = alnrel(-y);
        lny = log(y);
    } else if x <= 0.375 {
        lnx = log(x);
        lny = alnrel(-x);
    }
    let mut z = a * lnx + b * lny;
    if a0 >= 1.0 {
        z -= betaln(a, b);
        return esum(mu, z);
    }
    let mut b0 = f64::max(a, b);
    if b0 >= 8.0 {
        let u = gamln1(a0) + algdiv(a0, b0);
        return a0 * esum(mu, z - u);
    }
    if b0 > 1.0 {
        let mut u = gamln1(a0);
        let n = (b0 - 1.) as i32;
        if n >= 1 {
            let mut c = 1.;
            for _ in 0..n {
                b0 -= 1.;
                c *= b0 / (a0 + b0);
            }
            u += log(c);
        }
        z -= u;
        b0 -= 1.;
        let apb = a0 + b0;
        let t = if apb > 1.0 {
            let u = a0 + b0 - 1.;
            (1. + gam1(u)) / apb
        } else {
            1. + gam1(apb)
        };
        return a0 * esum(mu, z) * (1. + gam1(b0)) / t;
    }
    if esum(mu, z) == 0.0 {
        return 0.0;
    }
    let apb = a + b;
    let t = exp(z);
    let z = if apb > 1.0 {
        let u = a + b - 1.0;
        (1. + gam1(u)) / apb
    } else {
        1. + gam1(apb)
    };
    let c = (1. + gam1(a)) * (1. + gam1(b)) / z;
    t * (a0 * c) / (1. + a0 / b0)
}

fn brcomp(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let r2pi = 1. / (2. * PI).sqrt();
    if (x == 0.) || (y == 0.) {
        return 0.;
    }
    let a0 = f64::min(a, b);
    if a0 >= 8. {
        let (arg, x0) = brc_large(a, b, x, y);
        let z = exp(arg);
        return r2pi * (b * x0).sqrt() * z * exp(-bcorr(a, b));
    }
    let (lnx, lny);
    if x <= 0.375 {
        lnx = log(x);
        lny = alnrel(-x);
    } else {
        lnx = if y > 0.375 { log(x) } else { alnrel(-y) };
        lny = log(y);
    }
    let mut z = a * lnx + b * lny;
    if a0 >= 1.0 {
        z -= betaln(a, b);
        return exp(z);
    }
    let mut b0 = f64::max(a, b);
    if b0 >= 8.0 {
        let u = gamln1(a0) + algdiv(a0, b0);
        return a0 * exp(z - u);
    }
    if b0 > 1.0 {
        let mut u = gamln1(a0);
        let n = (b0 - 1.) as i32;
        if n >= 1 {
            let mut c = 1.0;
            for _ in 0..n {
                b0 -= 1.0;
                c *= b0 / (a0 + b0);
            }
            u += log(c);
        }
        z -= u;
        b0 -= 1.0;
        let apb = a0 + b0;
        let t = if apb > 1.0 {
            let u = a0 + b0 - 1.0;
            (1. + gam1(u)) / apb
        } else {
            1. + gam1(apb)
        };
        return a0 * exp(z) * (1. + gam1(b0)) / t;
    }
    if exp(z) == 0. {
        return 0.0;
    }
    let apb = a + b;
    let t = exp(z);
    let z = if apb > 1.0 {
        let u = a + b - 1.0;
        (1. + gam1(u)) / apb
    } else {
        1. + gam1(apb)
    };
    let c = (1. + gam1(a)) * (1. + gam1(b)) / z;
    t * (a0 * c) / (1. + a0 / b0)
}

fn bup(a: f64, b: f64, x: f64, y: f64, n: i32, eps: f64) -> f64 {
    let apb = a + b;
    let ap1 = a + 1.;
    let mut d = 1.;
    let mut mu = 0;
    if !((n == 1) || (a < 1.) || (apb < 1.1 * ap1)) {
        mu = 708;
        d = exp(-708.);
    }
    let result = brcmp1(mu, a, b, x, y) / a;
    if (n == 1) || (result == 0.) {
        return result;
    }
    let nm1 = n - 1;
    let mut w = d;
    let mut k;
    if b <= 1. {
        for i in 0..n - 1 {
            d *= ((apb + i as f64) / (ap1 + i as f64)) * x;
            w += d;
            if d <= eps * w {
                break;
            }
        }
        return result * w;
    }
    if y > 1e-4 {
        let r = (b - 1.) * x / y - a;
        if r < 1. {
            for i in 0..n - 1 {
                d *= ((apb + i as f64) / (ap1 + i as f64)) * x;
                w += d;
                if d <= eps * w {
                    break;
                }
            }
            return result * w;
        }
        k = nm1;
        let t = nm1 as f64;
        if r < t {
            k = r as i32;
        }
    } else {
        k = nm1;
    }
    for i in 0..k {
        d *= ((apb + i as f64) / (ap1 + i as f64)) * x;
        w += d;
    }
    if k == nm1 {
        return result * w;
    }
    for i in k..n - 1 {
        d *= ((apb + i as f64) / (ap1 + i as f64)) * x;
        w += d;
        if d <= eps * w {
            break;
        }
    }
    result * w
}

fn bfrac(a: f64, b: f64, x: f64, y: f64, lmbda: f64, eps: f64) -> f64 {
    let c = 1. + lmbda;
    let c0 = b / a;
    let c1 = 1. + (1. / a);
    let yp1 = y + 1.;
    let mut n = 0.;
    let mut p = 1.;
    let mut s = a + 1.;
    let mut an = 0.;
    let mut bn = 1.;
    let mut anp1 = 1.;
    let mut bnp1 = c / c1;
    let mut r = c1 / c;
    let result = brcomp(a, b, x, y);
    if result == 0.0 {
        return 0.;
    }
    loop {
        n += 1.0;
        let mut t = n / a;
        let w = n * (b - n) * x;
        let mut e = a / s;
        let alpha = (p * (p + c0) * e * e) * (w * x);
        e = (1. + t) / (c1 + t + t);
        let beta = n + (w / s) + e * (c + n * yp1);
        p = 1. + t;
        s += 2.;
        t = alpha * an + beta * anp1;
        an = anp1;
        anp1 = t;
        t = alpha * bn + beta * bnp1;
        bn = bnp1;
        bnp1 = t;
        let r0 = r;
        r = anp1 / bnp1;
        if !((r - r0).abs() > eps * r) {
            break;
        }
        an /= bnp1;
        bn /= bnp1;
        anp1 = r;
        bnp1 = 1.0;
    }
    result * r
}

fn grat1(a: f64, x: f64, r: f64, eps: f64) -> (f64, f64) {
    if a * x == 0. {
        return if x > a { (1.0, 0.0) } else { (0.0, 1.0) };
    }
    if a == 0.5 {
        if x < 0.25 {
            let p = cdflib_erf(x.sqrt());
            return (p, 0.5 + (0.5 - p));
        } else {
            let q = erfc1(0, x.sqrt());
            return (0.5 + (0.5 - q), q);
        }
    }
    if x < 1.1 {
        let mut an = 3.0;
        let mut c = x;
        let mut ssum = x / (a + 3.);
        let tol = 0.1 * eps / (a + 1.);
        loop {
            an += 1.;
            c *= -(x / an);
            let t = c / (a + an);
            ssum += t;
            if t.abs() <= tol {
                break;
            }
        }
        let j = a * x * ((ssum / 6. - 0.5 / (a + 2.)) * x + 1. / (a + 1.));
        let z = a * log(x);
        let h = gam1(a);
        let g = 1. + h;
        if ((x >= 0.25) && (a >= x / 2.59)) || ((x < 0.25) && (z <= -0.13394)) {
            let w = exp(z);
            let p = w * g * (0.5 + (0.5 - j));
            let q = 0.5 + (0.5 - p);
            return (p, q);
        } else {
            let l = rexp(z);
            let w = 0.5 + (0.5 + l);
            let q = (w * j - l) * g - h;
            if q < 0.0 {
                return (1.0, 0.0);
            }
            let p = 0.5 + (0.5 - q);
            return (p, q);
        }
    }
    let mut a2nm1 = 1.0;
    let mut a2n = 1.0;
    let mut b2nm1 = x;
    let mut b2n = x + (1. - a);
    let mut c = 1.0;
    let an0;
    loop {
        a2nm1 = x * a2n + c * a2nm1;
        b2nm1 = x * b2n + c * b2nm1;
        let am0 = a2nm1 / b2nm1;
        c = c + 1.;
        let cma = c - a;
        a2n = a2nm1 + cma * a2n;
        b2n = b2nm1 + cma * b2n;
        let a0 = a2n / b2n;
        if !((a0 - am0).abs() >= eps * a0) {
            an0 = a0;
            break;
        }
    }
    let q = r * an0;
    let p = 0.5 + (0.5 - q);
    (p, q)
}

/// bgrat: returns (w, ierr).
fn bgrat(a: f64, b: f64, x: f64, y: f64, w: f64, eps: f64) -> (f64, i32) {
    let mut c = [0.0f64; 30];
    let mut d = [0.0f64; 30];
    let bm1 = (b - 0.5) - 0.5;
    let nu = a + bm1 * 0.5;
    let lnx = if y > 0.375 { log(x) } else { alnrel(-y) };
    let z = -nu * lnx;
    if (b * z) == 0.0 {
        return (w, 1);
    }
    let mut r = b * (1. + gam1(b)) * exp(b * log(z));
    r *= exp(a * lnx) * exp(0.5 * bm1 * lnx);
    let mut u = algdiv(b, a) + b * log(nu);
    u = r * exp(-u);
    if u == 0.0 {
        return (w, 1);
    }
    let q = grat1(b, z, r, eps).1;
    let v = 0.25 * ((1. / nu) * (1. / nu));
    let t2 = 0.25 * lnx * lnx;
    let l = w / u;
    let mut j = q / r;
    let mut ssum = j;
    let mut t = 1.;
    let mut cn = 1.;
    let mut n2 = 0.;
    for n in 1..=30usize {
        let bp2n = b + n2;
        j = (bp2n * (bp2n + 1.) * j + (z + bp2n + 1.) * t) * v;
        n2 += 2.;
        t *= t2;
        cn *= 1. / (n2 * (n2 + 1.));
        c[n - 1] = cn;
        let mut s = 0.0;
        if n > 1 {
            let mut coef = b - n as f64;
            for i in 1..n {
                s += coef * c[i - 1] * d[n - i - 1];
                coef += b;
            }
        }
        d[n - 1] = bm1 * cn + s / n as f64;
        let dj = d[n - 1] * j;
        ssum += dj;
        if ssum <= 0. {
            return (w, 1);
        }
        if !(dj.abs() > eps * (ssum + l)) {
            break;
        }
    }
    (w + u * ssum, 0)
}

fn basym(a: f64, b: f64, lmbda: f64, eps: f64) -> f64 {
    let mut a0 = [0.0f64; 21];
    let mut b0 = [0.0f64; 21];
    let mut c = [0.0f64; 21];
    let mut d = [0.0f64; 21];
    let e0 = 2. / PI.sqrt();
    let e1 = pow(2.0, -3. / 2.);
    let num = 20usize;
    let (h, r0, r1, w0);
    if a < b {
        h = a / b;
        r0 = 1. / (1. + h);
        r1 = (b - a) / b;
        w0 = 1. / (a * (1. + h)).sqrt();
    } else {
        h = b / a;
        r0 = 1. / (1. + h);
        r1 = (b - a) / a;
        w0 = 1. / (b * (1. + h)).sqrt();
    }
    let f = a * rlog1(-lmbda / a) + b * rlog1(lmbda / b);
    let t = exp(-f);
    if t == 0.0 {
        return 0.0;
    }
    let z0 = f.sqrt();
    let z = 0.5 * (z0 / e1);
    let z2 = f + f;
    a0[0] = (2. / 3.) * r1;
    c[0] = -0.5 * a0[0];
    d[0] = -c[0];
    let mut j0 = (0.5 / e0) * erfc1(1, z0);
    let mut j1 = e1;
    let mut ssum = j0 + d[0] * w0 * j1;
    let mut s = 1.0;
    let h2 = h * h;
    let mut hn = 1.0;
    let mut w = w0;
    let mut znm1 = z;
    let mut zn = z2;
    let mut n = 2usize;
    while n <= num {
        hn *= h2;
        a0[n - 1] = 2. * r0 * (1. + h * hn) / (n as f64 + 2.);
        s += hn;
        a0[n] = 2. * r1 * s / (n as f64 + 3.);
        for i in n..=n + 1 {
            let r = -0.5 * (i as f64 + 1.);
            b0[0] = r * a0[0];
            for m in 2..=i {
                let mut bsum = 0.0;
                for j in 1..m {
                    let mmj = m - j;
                    bsum += (j as f64 * r - mmj as f64) * a0[j - 1] * b0[mmj - 1];
                }
                b0[m - 1] = r * a0[m - 1] + bsum / m as f64;
            }
            c[i - 1] = b0[i - 1] / (i as f64 + 1.);
            let mut dsum = 0.0;
            for j in 1..i {
                let imj = i - j;
                dsum += d[imj - 1] * c[j - 1];
            }
            d[i - 1] = -(dsum + c[i - 1]);
        }
        j0 = e1 * znm1 + (n as f64 - 1.) * j0;
        j1 = e1 * zn + n as f64 * j1;
        znm1 *= z2;
        zn *= z2;
        w *= w0;
        let t0 = d[n - 1] * w * j0;
        w *= w0;
        let t1 = d[n] * w * j1;
        ssum += t0 + t1;
        if (t0.abs() + t1.abs()) <= eps * ssum {
            break;
        }
        n += 2;
    }
    let u = exp(-bcorr(a, b));
    e0 * t * u * ssum
}

/// TOMS 708's BRATIO: (I_x(a, b), 1 - I_x(a, b), ierr).
pub(crate) fn bratio(a: f64, b: f64, x: f64, y: f64) -> (f64, f64, i32) {
    let mut w = 0.;
    let mut w1 = 0.;
    let eps = f64::max(EPS, 1e-15);
    if (a < 0.) || (b < 0.) {
        return (w, w1, 1);
    } else if (a == 0.) && (b == 0.) {
        return (w, w1, 2);
    } else if (x < 0.) || (x > 1.) {
        return (w, w1, 3);
    } else if (y < 0.) || (y > 1.) {
        return (w, w1, 4);
    } else if (((x + y) - 0.5) - 0.5).abs() > 3. * eps {
        return (w, w1, 5);
    } else if x == 0. {
        return if a == 0. { (w, w1, 6) } else { (0.0, 1.0, 0) };
    } else if y == 0. {
        return if b == 0. { (w, w1, 7) } else { (1.0, 0.0, 0) };
    } else if a == 0. {
        return (1.0, 0.0, 0);
    } else if b == 0. {
        return (0.0, 1.0, 0);
    } else if f64::max(a, b) < 1e-3 * eps {
        return (b / (a + b), a / (a + b), 0);
    }
    let mut ind = 0;
    let mut a0 = a;
    let mut b0 = b;
    let mut x0 = x;
    let mut y0 = y;
    let done = |ind: i32, w: f64, w1: f64| if ind == 0 { (w, w1, 0) } else { (w1, w, 0) };
    if f64::min(a0, b0) <= 1.0 {
        if !(x <= 0.5) {
            ind = 1;
            a0 = b;
            b0 = a;
            x0 = y;
            y0 = x;
        }
        if b0 < f64::min(eps, eps * a0) {
            w = fpser(a0, b0, x0, eps);
            w1 = 0.5 + (0.5 - w);
            return done(ind, w, w1);
        }
        if (a0 < f64::min(eps, eps * b0)) && (b0 * x0 <= 1.) {
            w1 = apser(a0, b0, x0, eps);
            w = 0.5 + (0.5 - w1);
            return done(ind, w, w1);
        }
        if f64::max(a0, b0) <= 1.0 {
            if (pow(x0, a0) <= 0.9) || (a0 >= f64::min(0.2, b0)) {
                w = bpser(a0, b0, x0, eps);
                w1 = 0.5 + (0.5 - w);
                return done(ind, w, w1);
            }
            if x0 >= 0.3 {
                w1 = bpser(b0, a0, y0, eps);
                w = 0.5 + (0.5 - w1);
                return done(ind, w, w1);
            }
            let n = 20;
            w1 = bup(b0, a0, y0, x0, n, eps);
            b0 += n as f64;
            w1 = bgrat(b0, a0, y0, x0, w1, 15. * eps).0;
            w = 0.5 + (0.5 - w1);
            done(ind, w, w1)
        } else {
            if b0 <= 1.0 {
                w = bpser(a0, b0, x0, eps);
                w1 = 0.5 + (0.5 - w);
                return done(ind, w, w1);
            }
            if x0 >= 0.3 {
                w1 = bpser(b0, a0, y0, eps);
                w = 0.5 + (0.5 - w1);
                return done(ind, w, w1);
            }
            if x0 >= 0.1 {
                if b0 > 15. {
                    w1 = bgrat(b0, a0, y0, x0, w1, 15. * eps).0;
                } else {
                    let n = 20;
                    w1 = bup(b0, a0, y0, x0, n, eps);
                    b0 += n as f64;
                    w1 = bgrat(b0, a0, y0, x0, w1, 15. * eps).0;
                }
                w = 0.5 + (0.5 - w1);
                return done(ind, w, w1);
            }
            if pow(x0 * b0, a0) <= 0.7 {
                w = bpser(a0, b0, x0, eps);
                w1 = 0.5 + (0.5 - w);
                return done(ind, w, w1);
            }
            if b0 > 15. {
                w1 = bgrat(b0, a0, y0, x0, w1, 15. * eps).0;
                w = 0.5 + (0.5 - w1);
                return done(ind, w, w1);
            }
            let n = 20;
            w1 = bup(b0, a0, y0, x0, n, eps);
            b0 += n as f64;
            w1 = bgrat(b0, a0, y0, x0, w1, 15. * eps).0;
            w = 0.5 + (0.5 - w1);
            done(ind, w, w1)
        }
    } else {
        let mut lmbda = if a > b { (a + b) * y - b } else { a - (a + b) * x };
        if lmbda < 0.0 {
            ind = 1;
            a0 = b;
            b0 = a;
            x0 = y;
            y0 = x;
            lmbda = lmbda.abs();
        }
        if (b0 < 40.) && (b0 * x0 <= 0.7) {
            w = bpser(a0, b0, x0, eps);
            w1 = 0.5 + (0.5 - w);
            return done(ind, w, w1);
        }
        if b0 < 40. {
            let mut n = b0 as i32;
            b0 -= n as f64;
            if b0 == 0. {
                n -= 1;
                b0 = 1.0;
            }
            w = bup(b0, a0, y0, x0, n, eps);
            if x0 <= 0.7 {
                w += bpser(a0, b0, x0, eps);
                w1 = 0.5 + (0.5 - w);
                return done(ind, w, w1);
            } else {
                if a0 <= 15. {
                    let n = 20;
                    w += bup(a0, b0, x0, y0, n, eps);
                    a0 += n as f64;
                }
                w = bgrat(a0, b0, x0, y0, w, 15. * eps).0;
                w1 = 0.5 + (0.5 - w);
                return done(ind, w, w1);
            }
        }
        if a0 > b0 {
            if (b0 <= 100.) || (lmbda > 0.03 * b0) {
                w = bfrac(a0, b0, x0, y0, lmbda, 15.0 * eps);
            } else {
                w = basym(a0, b0, lmbda, 100. * eps);
            }
            w1 = 0.5 + (0.5 - w);
            return done(ind, w, w1);
        }
        if (a0 <= 100.) || (lmbda > 0.03 * a0) {
            w = bfrac(a0, b0, x0, y0, lmbda, 15.0 * eps);
        } else {
            w = basym(a0, b0, lmbda, 100. * eps);
        }
        w1 = 0.5 + (0.5 - w);
        done(ind, w, w1)
    }
}

/// cumbet: (cum, ccum).
fn cumbet(x: f64, y: f64, a: f64, b: f64) -> (f64, f64) {
    if x <= 0.0 {
        return (0.0, 1.0);
    }
    if y <= 0.0 {
        return (1.0, 0.0);
    }
    let r = bratio(a, b, x, y);
    (r.0, r.1)
}

/// cumt: the t distribution function and its complement, (cum, ccum).
pub(crate) fn cumt(t: f64, df: f64) -> (f64, f64) {
    let tt = t * t;
    let dfptt = df + tt;
    let xx = df / dfptt;
    let yy = tt / dfptt;
    let (a, oma) = cumbet(xx, yy, 0.5 * df, 0.5);
    if t > 0.0 {
        let ccum = 0.5 * a;
        (oma + ccum, ccum)
    } else {
        let cum = 0.5 * a;
        (cum, oma + cum)
    }
}

/// scipy.special.stdtr(df, t) (`stdtr` of `_cdflib_wrappers.pxd`): for df = +inf, cephes'
/// ndtr; NaN for a NaN argument; else `cdft_which1`, which returns NaN (an error) for df <= 0.
pub fn stdtr(df: f64, t: f64) -> f64 {
    if df.is_infinite() && df > 0. {
        return if t.is_nan() { f64::NAN } else { crate::cephes::ndtr(t) };
    }
    if df.is_nan() || t.is_nan() {
        return f64::NAN;
    }
    if !(df > 0.0) {
        return f64::NAN;
    }
    cumt(t, df).0
}
