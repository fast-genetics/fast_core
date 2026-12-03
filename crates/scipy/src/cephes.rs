// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The cephes functions of scipy 1.15.0 (`scipy/special/xsf/cephes/`, Stephen L. Moshier's
//! Cephes Math Library as SciPy changed it) that `scipy.stats.chi2` and `scipy.stats.norm`
//! rest on, operation for operation: `polevl.h`, `gamma.h` (`Gamma`, `lgam`), `zeta.h`,
//! `unity.h` (`log1p`, `log1pmx`, `expm1`, `lgam1p`), `lanczos.h`, `ndtr.h` (`erf`, `erfc`,
//! `ndtr`), `ndtri.h`, `igam.h` (`igam`, `igamc`), `igami.h` (`igami`, `igamci`) and `chdtr.h`
//! (`chdtrc`, `chdtri`). Where the C++ calls `std::exp`, `std::log`, `std::pow`,
//! `std::log1p` or `std::sin`, the port calls glibc's (`fast_libm`). Error reporting
//! (`set_error`) is not reproduced: only the values. GCC computes `std::exp(1)` when it
//! compiles (the constant `EXP1`).

use crate::igam_coeff;
use fast_libm::{exp, log, log1p, pow, sin};

pub(crate) const MACHEP: f64 = 1.11022302462515654042E-16;
pub(crate) const MAXLOG: f64 = 7.09782712893383996732E2;
const SQRTPI: f64 = 2.50662827463100050242E0;
const LOGPI: f64 = 1.14472988584940017414;
const MAXGAM: f64 = 171.624376956302725;
const SCIPY_EULER: f64 = 0.577215664901532860606512090082402431;
const M_PI: f64 = std::f64::consts::PI;
const M_SQRT1_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const M_SQRT2: f64 = std::f64::consts::SQRT_2;

// ---------------------------------------------------------------- polevl.h

pub(crate) fn polevl(x: f64, coef: &[f64], n: usize) -> f64 {
    let mut ans = coef[0];
    for c in &coef[1..=n] {
        ans = ans * x + c;
    }
    ans
}

pub(crate) fn p1evl(x: f64, coef: &[f64], n: usize) -> f64 {
    let mut ans = x + coef[0];
    for c in &coef[1..n] {
        ans = ans * x + c;
    }
    ans
}

/// ratevl with M = N (its only use, in lanczos.h), where `std::pow(x, M - N)` is 1.
fn ratevl_mn(x: f64, num: &[f64; 13], denom: &[f64; 13]) -> f64 {
    let absx = x.abs();
    let (mut num_ans, mut denom_ans);
    if absx > 1. {
        let y = 1. / x;
        num_ans = num[12];
        for i in (0..12).rev() {
            num_ans = num_ans * y + num[i];
        }
        denom_ans = denom[12];
        for i in (0..12).rev() {
            denom_ans = denom_ans * y + denom[i];
        }
        1.0 * num_ans / denom_ans
    } else {
        let y = x;
        num_ans = num[0];
        for c in &num[1..] {
            num_ans = num_ans * y + c;
        }
        denom_ans = denom[0];
        for c in &denom[1..] {
            denom_ans = denom_ans * y + c;
        }
        num_ans / denom_ans
    }
}

// ---------------------------------------------------------------- trig.h

fn sinpi(mut x: f64) -> f64 {
    let mut s = 1.0;
    if x < 0.0 {
        x = -x;
        s = -1.0;
    }
    let r = x % 2.0;
    if r < 0.5 {
        s * sin(M_PI * r)
    } else if r > 1.5 {
        s * sin(M_PI * (r - 2.0))
    } else {
        -s * sin(M_PI * (r - 1.0))
    }
}

// ---------------------------------------------------------------- gamma.h

const GAMMA_P: [f64; 7] = [1.60119522476751861407E-4, 1.19135147006586384913E-3, 1.04213797561761569935E-2,
    4.76367800457137231464E-2, 2.07448227648435975150E-1, 4.94214826801497100753E-1, 9.99999999999999996796E-1];
const GAMMA_Q: [f64; 8] = [-2.31581873324120129819E-5, 5.39605580493303397842E-4, -4.45641913851797240494E-3,
    1.18139785222060435552E-2, 3.58236398605498653373E-2, -2.34591795718243348568E-1, 7.14304917030273074085E-2,
    1.00000000000000000320E0];
const GAMMA_STIR: [f64; 5] = [7.87311395793093628397E-4, -2.29549961613378126380E-4, -2.68132617805781232825E-3,
    3.47222221605458667310E-3, 8.33333333333482257126E-2];
const MAXSTIR: f64 = 143.01608;

fn stirf(x: f64) -> f64 {
    if x >= MAXGAM {
        return f64::INFINITY;
    }
    let mut w = 1.0 / x;
    w = 1.0 + w * polevl(w, &GAMMA_STIR, 4);
    let mut y = exp(x);
    if x > MAXSTIR {
        let v = pow(x, 0.5 * x - 0.25);
        y = v * (v / y);
    } else {
        y = pow(x, x - 0.5) / y;
    }
    SQRTPI * y * w
}

/// The gamma function (`Gamma` of gamma.h).
pub(crate) fn gamma(mut x: f64) -> f64 {
    let mut sgngam = 1.0;
    if !x.is_finite() {
        if x > 0. {
            return x;
        }
        return f64::NAN;
    }
    if x == 0. {
        return f64::INFINITY.copysign(x);
    }
    let mut q = x.abs();
    let mut p;
    let mut z;
    if q > 33.0 {
        if x < 0.0 {
            p = q.floor();
            if p == q {
                return f64::NAN;
            }
            let i = p as i32;
            if (i & 1) == 0 {
                sgngam = -1.0;
            }
            z = q - p;
            if z > 0.5 {
                p += 1.0;
                z = q - p;
            }
            z = q * sinpi(z);
            if z == 0.0 {
                return sgngam * f64::INFINITY;
            }
            z = z.abs();
            z = M_PI / (z * stirf(q));
        } else {
            z = stirf(x);
        }
        return sgngam * z;
    }
    z = 1.0;
    while x >= 3.0 {
        x -= 1.0;
        z *= x;
    }
    let small = 'outer: {
        while x < 0.0 {
            if x > -1.0E-9 {
                break 'outer true;
            }
            z /= x;
            x += 1.0;
        }
        while x < 2.0 {
            if x < 1.0e-9 {
                break 'outer true;
            }
            z /= x;
            x += 1.0;
        }
        false
    };
    if small {
        if x == 0.0 {
            return f64::NAN;
        }
        return z / ((1.0 + 0.5772156649015329 * x) * x);
    }
    if x == 2.0 {
        return z;
    }
    x -= 2.0;
    p = polevl(x, &GAMMA_P, 6);
    q = polevl(x, &GAMMA_Q, 7);
    z * p / q
}

const GAMMA_A: [f64; 5] = [8.11614167470508450300E-4, -5.95061904284301438324E-4, 7.93650340457716943945E-4,
    -2.77777777730099687205E-3, 8.33333333333331927722E-2];
const GAMMA_B: [f64; 6] = [-1.37825152569120859100E3, -3.88016315134637840924E4, -3.31612992738871184744E5,
    -1.16237097492762307383E6, -1.72173700820839662146E6, -8.53555664245765465627E5];
const GAMMA_C: [f64; 6] = [-3.51815701436523470549E2, -1.70642106651881159223E4, -2.20528590553854454839E5,
    -1.13933444367982507207E6, -2.53252307177582951285E6, -2.01889141433532773231E6];
const LS2PI: f64 = 0.91893853320467274178;
const MAXLGM: f64 = 2.556348e305;

fn lgam_large_x(x: f64) -> f64 {
    let q = (x - 0.5) * log(x) - x + LS2PI;
    if x > 1.0e8 {
        return q;
    }
    let mut p = 1.0 / (x * x);
    p = ((7.9365079365079365079365e-4 * p - 2.7777777777777777777778e-3) * p + 0.0833333333333333333333) / x;
    q + p
}

fn lgam_sgn(mut x: f64, sign: &mut i32) -> f64 {
    *sign = 1;
    if !x.is_finite() {
        return x;
    }
    if x < -34.0 {
        let q = -x;
        let w = lgam_sgn(q, sign);
        let mut p = q.floor();
        if p == q {
            return f64::INFINITY;
        }
        let i = p as i32;
        *sign = if (i & 1) == 0 { -1 } else { 1 };
        let mut z = q - p;
        if z > 0.5 {
            p += 1.0;
            z = p - q;
        }
        z = q * sinpi(z);
        if z == 0.0 {
            return f64::INFINITY;
        }
        return LOGPI - log(z) - w;
    }
    if x < 13.0 {
        let mut z = 1.0;
        let mut p = 0.0;
        let mut u = x;
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        while u < 2.0 {
            if u == 0.0 {
                return f64::INFINITY;
            }
            z /= u;
            p += 1.0;
            u = x + p;
        }
        if z < 0.0 {
            *sign = -1;
            z = -z;
        } else {
            *sign = 1;
        }
        if u == 2.0 {
            return log(z);
        }
        p -= 2.0;
        x = x + p;
        p = x * polevl(x, &GAMMA_B, 5) / p1evl(x, &GAMMA_C, 6);
        return log(z) + p;
    }
    if x > MAXLGM {
        return *sign as f64 * f64::INFINITY;
    }
    if x >= 1000.0 {
        return lgam_large_x(x);
    }
    let q = (x - 0.5) * log(x) - x + LS2PI;
    let p = 1.0 / (x * x);
    q + polevl(p, &GAMMA_A, 4) / x
}

/// log|Γ(x)| (`lgam` of gamma.h).
pub(crate) fn lgam(x: f64) -> f64 {
    let mut sign = 0;
    lgam_sgn(x, &mut sign)
}

// ---------------------------------------------------------------- zeta.h

const ZETA_A: [f64; 12] = [12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9, 7.47242496e10,
    -2.950130727918164224e12, 1.1646782814350067249e14, -4.5979787224074726105e15, 1.8152105401943546773e17,
    -7.1661652561756670113e18];

/// The Hurwitz zeta function (`zeta` of zeta.h).
pub(crate) fn zeta(x: f64, q: f64) -> f64 {
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x < 1.0 {
        return f64::NAN;
    }
    if q <= 0.0 {
        if q == q.floor() {
            return f64::INFINITY;
        }
        if x != x.floor() {
            return f64::NAN;
        }
    }
    if q > 1e8 {
        return (1. / (x - 1.) + 1. / (2. * q)) * pow(q, 1. - x);
    }
    let mut s = pow(q, -x);
    let mut a = q;
    let mut i = 0;
    let mut b = 0.0;
    while (i < 9) || (a <= 9.0) {
        i += 1;
        a += 1.0;
        b = pow(a, -x);
        s += b;
        if (b / s).abs() < MACHEP {
            return s;
        }
    }
    let w = a;
    s += b * w / (x - 1.0);
    s -= 0.5 * b;
    a = 1.0;
    let mut k = 0.0;
    for za in ZETA_A {
        a *= x + k;
        b /= w;
        let mut t = a * b / za;
        s = s + t;
        t = (t / s).abs();
        if t < MACHEP {
            return s;
        }
        k += 1.0;
        a *= x + k;
        b /= w;
        k += 1.0;
    }
    s
}

// ---------------------------------------------------------------- unity.h

const UNITY_LP: [f64; 7] = [4.5270000862445199635215E-5, 4.9854102823193375972212E-1, 6.5787325942061044846969E0,
    2.9911919328553073277375E1, 6.0949667980987787057556E1, 5.7112963590585538103336E1, 2.0039553499201281259648E1];
const UNITY_LQ: [f64; 6] = [1.5062909083469192043167E1, 8.3047565967967209469434E1, 2.2176239823732856465394E2,
    3.0909872225312059774938E2, 2.1642788614495947685003E2, 6.0118660497603843919306E1];

/// cephes' own log(1 + x) (`log1p` of unity.h, not the C library's).
fn cephes_log1p(x: f64) -> f64 {
    let mut z = 1.0 + x;
    if (z < M_SQRT1_2) || (z > M_SQRT2) {
        return log(z);
    }
    z = x * x;
    z = -0.5 * z + x * (z * polevl(x, &UNITY_LP, 6) / p1evl(x, &UNITY_LQ, 6));
    x + z
}

/// log(1 + x) - x.
pub(crate) fn log1pmx(x: f64) -> f64 {
    if x.abs() < 0.5 {
        let mut xfac = x;
        let mut res = 0.0;
        let mut n: u64 = 2;
        while n < 500 {
            xfac *= -x;
            let term = xfac / n as f64;
            res += term;
            if term.abs() < MACHEP * res.abs() {
                break;
            }
            n += 1;
        }
        res
    } else {
        cephes_log1p(x) - x
    }
}

const UNITY_EP: [f64; 3] = [1.2617719307481059087798E-4, 3.0299440770744196129956E-2, 9.9999999999999999991025E-1];
const UNITY_EQ: [f64; 4] = [3.0019850513866445504159E-6, 2.5244834034968410419224E-3, 2.2726554820815502876593E-1,
    2.0000000000000000000897E0];

/// cephes' own exp(x) - 1 (`expm1` of unity.h).
fn cephes_expm1(x: f64) -> f64 {
    if !x.is_finite() {
        if x.is_nan() || x > 0. {
            return x;
        }
        return -1.0;
    }
    if (x < -0.5) || (x > 0.5) {
        return exp(x) - 1.0;
    }
    let xx = x * x;
    let mut r = x * polevl(xx, &UNITY_EP, 2);
    r = r / (polevl(xx, &UNITY_EQ, 3) - r);
    r + r
}

fn lgam1p_taylor(x: f64) -> f64 {
    if x == 0. {
        return 0.;
    }
    let mut res = -SCIPY_EULER * x;
    let mut xfac = -x;
    for n in 2..42 {
        xfac *= -x;
        let coeff = zeta(n as f64, 1.) * xfac / n as f64;
        res += coeff;
        if coeff.abs() < MACHEP * res.abs() {
            break;
        }
    }
    res
}

/// lgam(x + 1).
pub(crate) fn lgam1p(x: f64) -> f64 {
    if x.abs() <= 0.5 {
        lgam1p_taylor(x)
    } else if (x - 1.).abs() < 0.5 {
        log(x) + lgam1p_taylor(x - 1.)
    } else {
        lgam(x + 1.)
    }
}

// ---------------------------------------------------------------- lanczos.h

const LANCZOS_SUM_EXPG_SCALED_NUM: [f64; 13] = [0.006061842346248906525783753964555936883222,
    0.5098416655656676188125178644804694509993, 19.51992788247617482847860966235652136208,
    449.9445569063168119446858607650988409623, 6955.999602515376140356310115515198987526,
    75999.29304014542649875303443598909137092, 601859.6171681098786670226533699352302507,
    3481712.15498064590882071018964774556468, 14605578.08768506808414169982791359218571,
    43338889.32467613834773723740590533316085, 86363131.28813859145546927288977868422342,
    103794043.1163445451906271053616070238554, 56906521.91347156388090791033559122686859];
const LANCZOS_SUM_EXPG_SCALED_DENOM: [f64; 13] = [1., 66., 1925., 32670., 357423., 2637558., 13339535., 45995730.,
    105258076., 150917976., 120543840., 39916800., 0.];
pub(crate) const LANCZOS_G: f64 = 6.024680040776729583740234375;

fn lanczos_sum_expg_scaled(x: f64) -> f64 { ratevl_mn(x, &LANCZOS_SUM_EXPG_SCALED_NUM, &LANCZOS_SUM_EXPG_SCALED_DENOM) }

// ---------------------------------------------------------------- ndtr.h

const NDTR_P: [f64; 9] = [2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0,
    4.86371970985681366614E1, 1.96520832956077098242E2, 5.26445194995477358631E2, 9.34528527171957607540E2,
    1.02755188689515710272E3, 5.57535335369399327526E2];
const NDTR_Q: [f64; 8] = [1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2,
    9.75708501743205489753E2, 1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3,
    5.57535340817727675546E2];
const NDTR_R: [f64; 6] = [5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0,
    6.16021097993053585195E0, 7.40974269950448939160E0, 2.97886665372100240670E0];
const NDTR_S: [f64; 6] = [2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1,
    1.70814450747565897222E1, 9.60896809063285878198E0, 3.36907645100081516050E0];
const NDTR_T: [f64; 5] = [9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3,
    7.00332514112805075473E3, 5.55923013010394962768E4];
const NDTR_U: [f64; 5] = [3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3,
    2.26290000613890934246E4, 4.92673942608635921086E4];

/// The complementary error function (`erfc` of ndtr.h).
pub(crate) fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = if a < 0.0 { -a } else { a };
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let mut z = -a * a;
    if z >= -MAXLOG {
        z = exp(z);
        let (p, q) = if x < 8.0 {
            (polevl(x, &NDTR_P, 8), p1evl(x, &NDTR_Q, 8))
        } else {
            (polevl(x, &NDTR_R, 5), p1evl(x, &NDTR_S, 6))
        };
        let mut y = (z * p) / q;
        if a < 0. {
            y = 2.0 - y;
        }
        if y != 0.0 {
            return y;
        }
    }
    if a < 0. { 2.0 } else { 0.0 }
}

/// The error function (`erf` of ndtr.h).
pub(crate) fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return -erf(-x);
    }
    if x.abs() > 1.0 {
        return 1.0 - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &NDTR_T, 4) / p1evl(z, &NDTR_U, 5)
}

/// The standard normal distribution function (`ndtr` of ndtr.h).
pub fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * M_SQRT1_2;
    let z = x.abs();
    if z < 1.0 {
        0.5 + 0.5 * erf(x)
    } else {
        let mut y = 0.5 * erfc(z);
        if x > 0. {
            y = 1.0 - y;
        }
        y
    }
}

// ---------------------------------------------------------------- ndtri.h

const NDTRI_P0: [f64; 5] = [-5.99633501014107895267E1, 9.80010754185999661536E1, -5.66762857469070293439E1,
    1.39312609387279679503E1, -1.23916583867381258016E0];
const NDTRI_Q0: [f64; 8] = [1.95448858338141759834E0, 4.67627912898881538453E0, 8.63602421390890590575E1,
    -2.25462687854119370527E2, 2.00260212380060660359E2, -8.20372256168333339912E1, 1.59056225126211695515E1,
    -1.18331621121330003142E0];
const NDTRI_P1: [f64; 9] = [4.05544892305962419923E0, 3.15251094599893866154E1, 5.71628192246421288162E1,
    4.40805073893200834700E1, 1.46849561928858024014E1, 2.18663306850790267539E0, -1.40256079171354495875E-1,
    -3.50424626827848203418E-2, -8.57456785154685413611E-4];
const NDTRI_Q1: [f64; 8] = [1.57799883256466749731E1, 4.53907635128879210584E1, 4.13172038254672030440E1,
    1.50425385692907503408E1, 2.50464946208309415979E0, -1.42182922854787788574E-1, -3.80806407691578277194E-2,
    -9.33259480895457427372E-4];
const NDTRI_P2: [f64; 9] = [3.23774891776946035970E0, 6.91522889068984211695E0, 3.93881025292474443415E0,
    1.33303460815807542389E0, 2.01485389549179081538E-1, 1.23716634817820021358E-2, 3.01581553508235416007E-4,
    2.65806974686737550832E-6, 6.23974539184983293730E-9];
const NDTRI_Q2: [f64; 8] = [6.02427039364742014255E0, 3.67983563856160859403E0, 1.37702099489081330271E0,
    2.16236993594496635890E-1, 1.34204006088543189037E-2, 3.28014464682127739104E-4, 2.89247864745380683936E-6,
    6.79019408009981274425E-9];

/// The inverse of `ndtr` (`ndtri` of ndtri.h).
pub fn ndtri(y0: f64) -> f64 {
    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if y0 < 0.0 || y0 > 1.0 {
        return f64::NAN;
    }
    let mut code = 1;
    let mut y = y0;
    if y > (1.0 - 0.13533528323661269189) {
        y = 1.0 - y;
        code = 0;
    }
    if y > 0.13533528323661269189 {
        y = y - 0.5;
        let y2 = y * y;
        let mut x = y + y * (y2 * polevl(y2, &NDTRI_P0, 4) / p1evl(y2, &NDTRI_Q0, 8));
        x = x * SQRTPI;
        return x;
    }
    let mut x = (-2.0 * log(y)).sqrt();
    let x0 = x - log(x) / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &NDTRI_P1, 8) / p1evl(z, &NDTRI_Q1, 8)
    } else {
        z * polevl(z, &NDTRI_P2, 8) / p1evl(z, &NDTRI_Q2, 8)
    };
    x = x0 - x1;
    if code != 0 {
        x = -x;
    }
    x
}

// ---------------------------------------------------------------- igam.h

const IGAM_MAXITER: i32 = 2000;
const IGAM_SMALL: f64 = 20.;
const IGAM_LARGE: f64 = 200.;
const IGAM_SMALLRATIO: f64 = 0.3;
const IGAM_LARGERATIO: f64 = 4.5;
const IGAM_BIG: f64 = 4.503599627370496e15;
const IGAM_BIGINV: f64 = 2.22044604925031308085e-16;
/// `std::exp(1)`, which GCC computes when it compiles (the correctly rounded e).
const EXP1: f64 = std::f64::consts::E;

/// x^a e^-x / Γ(a).
pub(crate) fn igam_fac(a: f64, x: f64) -> f64 {
    if (a - x).abs() > 0.4 * a.abs() {
        let ax = a * log(x) - x - lgam(a);
        if ax < -MAXLOG {
            return 0.0;
        }
        return exp(ax);
    }
    let fac = a + LANCZOS_G - 0.5;
    let mut res = (fac / EXP1).sqrt() / lanczos_sum_expg_scaled(a);
    if (a < 200.) && (x < 200.) {
        res *= exp(a - x) * pow(x / fac, a);
    } else {
        let num = x - a - LANCZOS_G + 0.5;
        res *= exp(a * log1pmx(num / fac) + x * (0.5 - LANCZOS_G) / fac);
    }
    res
}

fn igamc_continued_fraction(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut y = 1.0 - a;
    let mut z = x + y + 1.0;
    let mut c = 0.0;
    let mut pkm2 = 1.0;
    let mut qkm2 = x;
    let mut pkm1 = x + 1.0;
    let mut qkm1 = z * x;
    let mut ans = pkm1 / qkm1;
    for _ in 0..IGAM_MAXITER {
        c += 1.0;
        y += 1.0;
        z += 2.0;
        let yc = y * c;
        let pk = pkm1 * z - pkm2 * yc;
        let qk = qkm1 * z - qkm2 * yc;
        let t;
        if qk != 0. {
            let r = pk / qk;
            t = ((ans - r) / r).abs();
            ans = r;
        } else {
            t = 1.0;
        }
        pkm2 = pkm1;
        pkm1 = pk;
        qkm2 = qkm1;
        qkm1 = qk;
        if pk.abs() > IGAM_BIG {
            pkm2 *= IGAM_BIGINV;
            pkm1 *= IGAM_BIGINV;
            qkm2 *= IGAM_BIGINV;
            qkm1 *= IGAM_BIGINV;
        }
        if t <= MACHEP {
            break;
        }
    }
    ans * ax
}

fn igam_series(a: f64, x: f64) -> f64 {
    let ax = igam_fac(a, x);
    if ax == 0.0 {
        return 0.0;
    }
    let mut r = a;
    let mut c = 1.0;
    let mut ans = 1.0;
    for _ in 0..IGAM_MAXITER {
        r += 1.0;
        c *= x / r;
        ans += c;
        if c <= MACHEP * ans {
            break;
        }
    }
    ans * ax / a
}

fn igamc_series(a: f64, x: f64) -> f64 {
    let mut fac = 1.;
    let mut sum = 0.;
    for n in 1..IGAM_MAXITER {
        fac *= -x / n as f64;
        let term = fac / (a + n as f64);
        sum += term;
        if term.abs() <= MACHEP * sum.abs() {
            break;
        }
    }
    let logx = log(x);
    let term = -cephes_expm1(a * logx - lgam1p(a));
    term - exp(a * logx - lgam(a)) * sum
}

fn asymptotic_series(a: f64, x: f64, igam: bool) -> f64 {
    let mut maxpow = 0;
    let lambda = x / a;
    let sigma = (x - a) / a;
    let mut absoldterm = f64::INFINITY;
    let mut etapow = [0.0f64; igam_coeff::N];
    etapow[0] = 1.;
    let mut sum = 0.;
    let mut afac = 1.;
    let sgn: f64 = if igam { -1. } else { 1. };
    let eta = if lambda > 1. {
        (-2. * log1pmx(sigma)).sqrt()
    } else if lambda < 1. {
        -(-2. * log1pmx(sigma)).sqrt()
    } else {
        0.
    };
    let mut res = 0.5 * erfc(sgn * eta * (a / 2.).sqrt());
    for k in 0..igam_coeff::K {
        let mut ck = igam_coeff::D[k][0];
        for n in 1..igam_coeff::N {
            if n > maxpow {
                etapow[n] = eta * etapow[n - 1];
                maxpow += 1;
            }
            let ckterm = igam_coeff::D[k][n] * etapow[n];
            ck += ckterm;
            if ckterm.abs() < MACHEP * ck.abs() {
                break;
            }
        }
        let term = ck * afac;
        let absterm = term.abs();
        if absterm > absoldterm {
            break;
        }
        sum += term;
        if absterm < MACHEP * sum.abs() {
            break;
        }
        absoldterm = absterm;
        afac /= a;
    }
    res += sgn * exp(-0.5 * a * eta * eta) * sum / (2. * M_PI * a).sqrt();
    res
}

/// The regularised lower incomplete gamma function P(a, x) (`igam`).
pub fn igam(a: f64, x: f64) -> f64 {
    if x < 0. || a < 0. {
        return f64::NAN;
    } else if a == 0. {
        return if x > 0. { 1. } else { f64::NAN };
    } else if x == 0. {
        return 0.;
    } else if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 0. };
    } else if x.is_infinite() {
        return 1.;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > IGAM_SMALL) && (a < IGAM_LARGE) && (absxma_a < IGAM_SMALLRATIO) {
        return asymptotic_series(a, x, true);
    } else if (a > IGAM_LARGE) && (absxma_a < IGAM_LARGERATIO / a.sqrt()) {
        return asymptotic_series(a, x, true);
    }
    if (x > 1.0) && (x > a) {
        return 1.0 - igamc(a, x);
    }
    igam_series(a, x)
}

/// The regularised upper incomplete gamma function Q(a, x) (`igamc`, scipy's `gammaincc`).
pub fn igamc(a: f64, x: f64) -> f64 {
    if x < 0. || a < 0. {
        return f64::NAN;
    } else if a == 0. {
        return if x > 0. { 0. } else { f64::NAN };
    } else if x == 0. {
        return 1.;
    } else if a.is_infinite() {
        return if x.is_infinite() { f64::NAN } else { 1. };
    } else if x.is_infinite() {
        return 0.;
    }
    let absxma_a = (x - a).abs() / a;
    if (a > IGAM_SMALL) && (a < IGAM_LARGE) && (absxma_a < IGAM_SMALLRATIO) {
        return asymptotic_series(a, x, false);
    } else if (a > IGAM_LARGE) && (absxma_a < IGAM_LARGERATIO / a.sqrt()) {
        return asymptotic_series(a, x, false);
    }
    if x > 1.1 {
        if x < a { 1.0 - igam_series(a, x) } else { igamc_continued_fraction(a, x) }
    } else if x <= 0.5 {
        if -0.4 / log(x) < a { 1.0 - igam_series(a, x) } else { igamc_series(a, x) }
    } else if x * 1.1 < a {
        1.0 - igam_series(a, x)
    } else {
        igamc_series(a, x)
    }
}

// ---------------------------------------------------------------- igami.h

fn find_inverse_s(p: f64, q: f64) -> f64 {
    const A: [f64; 4] = [0.213623493715853, 4.28342155967104, 11.6616720288968, 3.31125922108741];
    const B: [f64; 5] = [0.3611708101884203e-1, 1.27364489782223, 6.40691597760039, 6.61053765625462, 1.];
    let t = if p < 0.5 { (-2. * log(p)).sqrt() } else { (-2. * log(q)).sqrt() };
    let mut s = t - polevl(t, &A, 3) / polevl(t, &B, 4);
    if p < 0.5 {
        s = -s;
    }
    s
}

fn didonato_sn(a: f64, x: f64, n: u32, tolerance: f64) -> f64 {
    let mut sum = 1.0;
    if n >= 1 {
        let mut partial = x / (a + 1.);
        sum += partial;
        for i in 2..=n {
            partial *= x / (a + i as f64);
            sum += partial;
            if partial < tolerance {
                break;
            }
        }
    }
    sum
}

/// DiDonato and Morris, Eq 25 (written twice in the C++, identically).
fn didonato_eq25(a: f64, y: f64) -> f64 {
    let c1 = (a - 1.) * log(y);
    let c1_2 = c1 * c1;
    let c1_3 = c1_2 * c1;
    let c1_4 = c1_2 * c1_2;
    let a_2 = a * a;
    let a_3 = a_2 * a;
    let c2 = (a - 1.) * (1. + c1);
    let c3 = (a - 1.) * (-(c1_2 / 2.) + (a - 2.) * c1 + (3. * a - 5.) / 2.);
    let c4 = (a - 1.) * ((c1_3 / 3.) - (3. * a - 5.) * c1_2 / 2. + (a_2 - 6. * a + 7.) * c1
        + (11. * a_2 - 46. * a + 47.) / 6.);
    let c5 = (a - 1.) * (-(c1_4 / 4.) + (11. * a - 17.) * c1_3 / 6. + (-3. * a_2 + 13. * a - 13.) * c1_2
        + (2. * a_3 - 25. * a_2 + 72. * a - 61.) * c1 / 2.
        + (25. * a_3 - 195. * a_2 + 477. * a - 379.) / 12.);
    let y_2 = y * y;
    let y_3 = y_2 * y;
    let y_4 = y_2 * y_2;
    y + c1 + (c2 / y) + (c3 / y_2) + (c4 / y_3) + (c5 / y_4)
}

fn find_inverse_gamma(a: f64, p: f64, q: f64) -> f64 {
    let result;
    if a == 1. {
        result = if q > 0.9 { -log1p(-p) } else { -log(q) };
    } else if a < 1. {
        let g = gamma(a);
        let b = q * g;
        if (b > 0.6) || ((b >= 0.45) && (a >= 0.3)) {
            let u = if (b * q > 1e-8) && (q > 1e-5) {
                pow(p * g * a, 1. / a)
            } else {
                exp((-q / a) - SCIPY_EULER)
            };
            result = u / (1. - (u / (a + 1.)));
        } else if (a < 0.3) && (b >= 0.35) {
            let t = exp(-SCIPY_EULER - b);
            let u = t * exp(t);
            result = t * exp(u);
        } else if (b > 0.15) || (a >= 0.3) {
            let y = -log(b);
            let u = y - (1. - a) * log(y);
            result = y - (1. - a) * log(u) - log(1. + (1. - a) / (1. + u));
        } else if b > 0.1 {
            let y = -log(b);
            let u = y - (1. - a) * log(y);
            result = y - (1. - a) * log(u)
                - log((u * u + 2. * (3. - a) * u + (2. - a) * (3. - a)) / (u * u + (5. - a) * u + 2.));
        } else {
            result = didonato_eq25(a, -log(b));
        }
    } else {
        let s = find_inverse_s(p, q);
        let s_2 = s * s;
        let s_3 = s_2 * s;
        let s_4 = s_2 * s_2;
        let s_5 = s_4 * s;
        let ra = a.sqrt();
        let mut w = a + s * ra + (s_2 - 1.) / 3.;
        w += (s_3 - 7. * s) / (36. * ra);
        w -= (3. * s_4 + 7. * s_2 - 16.) / (810. * a);
        w += (9. * s_5 + 256. * s_3 - 433. * s) / (38880. * a * ra);
        if (a >= 500.) && ((1. - w / a).abs() < 1e-6) {
            result = w;
        } else if p > 0.5 {
            if w < 3. * a {
                result = w;
            } else {
                let d = f64::max(2., a * (a - 1.));
                let lg = lgam(a);
                let lb = log(q) + lg;
                if lb < -d * 2.3 {
                    result = didonato_eq25(a, -lb);
                } else {
                    let u = -lb + (a - 1.) * log(w) - log(1. + (1. - a) / (1. + w));
                    result = -lb + (a - 1.) * log(u) - log(1. + (1. - a) / (1. + u));
                }
            }
        } else {
            let mut z = w;
            let ap1 = a + 1.;
            let ap2 = a + 2.;
            if w < 0.15 * ap1 {
                let v = log(p) + lgam(ap1);
                z = exp((v + w) / a);
                let mut s = log1p(z / ap1 * (1. + z / ap2));
                z = exp((v + z - s) / a);
                s = log1p(z / ap1 * (1. + z / ap2));
                z = exp((v + z - s) / a);
                s = log1p(z / ap1 * (1. + z / ap2 * (1. + z / (a + 3.))));
                z = exp((v + z - s) / a);
            }
            if (z <= 0.01 * ap1) || (z > 0.7 * ap1) {
                result = z;
            } else {
                let ls = log(didonato_sn(a, z, 100, 1e-4));
                let v = log(p) + lgam(ap1);
                z = exp((v + z - ls) / a);
                result = z * (1. - (a * log(z) - z - v + ls) / (a - z));
            }
        }
    }
    result
}

/// The inverse of `igam` in x (`igami`, scipy's `gammaincinv`).
pub fn igami(a: f64, p: f64) -> f64 {
    if a.is_nan() || p.is_nan() {
        return f64::NAN;
    } else if (a < 0.) || (p < 0.) || (p > 1.) {
        // set_error, and the C++ goes on
    } else if p == 0.0 {
        return 0.0;
    } else if p == 1.0 {
        return f64::INFINITY;
    } else if p > 0.9 {
        return igamci(a, 1. - p);
    }
    let mut x = find_inverse_gamma(a, p, 1. - p);
    for _ in 0..3 {
        let fac = igam_fac(a, x);
        if fac == 0.0 {
            return x;
        }
        let f_fp = (igam(a, x) - p) * x / fac;
        let fpp_fp = -1.0 + (a - 1.) / x;
        if fpp_fp.is_infinite() {
            x = x - f_fp;
        } else {
            x = x - f_fp / (1.0 - 0.5 * f_fp * fpp_fp);
        }
    }
    x
}

/// The inverse of `igamc` in x (`igamci`, scipy's `gammainccinv`).
pub fn igamci(a: f64, q: f64) -> f64 {
    if a.is_nan() || q.is_nan() {
        return f64::NAN;
    } else if (a < 0.0) || (q < 0.0) || (q > 1.0) {
        // set_error, and the C++ goes on
    } else if q == 0.0 {
        return f64::INFINITY;
    } else if q == 1.0 {
        return 0.0;
    } else if q > 0.9 {
        return igami(a, 1. - q);
    }
    let mut x = find_inverse_gamma(a, 1. - q, q);
    for _ in 0..3 {
        let fac = igam_fac(a, x);
        if fac == 0.0 {
            return x;
        }
        let f_fp = (igamc(a, x) - q) * x / (-fac);
        let fpp_fp = -1.0 + (a - 1.) / x;
        if fpp_fp.is_infinite() {
            x = x - f_fp;
        } else {
            x = x - f_fp / (1.0 - 0.5 * f_fp * fpp_fp);
        }
    }
    x
}

// ---------------------------------------------------------------- chdtr.h

/// The upper tail of the chi-squared distribution (`chdtrc`, scipy.special.chdtrc).
pub fn chdtrc(df: f64, x: f64) -> f64 {
    if x < 0.0 {
        return 1.0;
    }
    igamc(df / 2.0, x / 2.0)
}

/// The inverse of `chdtrc` in x (`chdtri`, scipy.special.chdtri).
pub fn chdtri(df: f64, y: f64) -> f64 {
    if (y < 0.0) || (y > 1.0) {
        return f64::NAN;
    }
    let x = igamci(0.5 * df, y);
    2.0 * x
}
