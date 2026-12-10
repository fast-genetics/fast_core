// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The special functions of GSL 2.6 that its distribution functions rest on (`specfunc/`), in
//! the library's order of operations: every function gives the value and the error estimate
//! of the `gsl_sf_*_e` function it is named after, and its status.
//!
//! `exp`, `log` and `sin` are glibc's (fast_libm). `sqrt` is the processor's. The pinned
//! library was compiled without fused multiply-adds, and nothing here has one.
//!
//! Not ported: the logarithm of the gamma function at a negative argument within 0.015 of an
//! integer -2, -3, ... (`lngamma_sgn_sing` with N >= 2, which needs the polygamma functions).
//! The functions stop with a panic there; no argument of the distribution functions of
//! [`super::cdf`] with positive degrees of freedom leads to it.
use super::{Errors, Status};
use fast_libm::{exp, log, sin};

/// `gsl_sf_result`: a value and the library's estimate of its absolute error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SfResult {
    pub val: f64,
    pub err: f64,
}

const DBL_EPSILON: f64 = 2.2204460492503131e-16;
const SQRT_DBL_EPSILON: f64 = 1.4901161193847656e-08;
const ROOT4_DBL_EPSILON: f64 = 1.2207031250000000e-04;
const ROOT5_DBL_EPSILON: f64 = 7.4009597974140505e-04;
const ROOT6_DBL_EPSILON: f64 = 2.4607833005759251e-03;
const DBL_MIN: f64 = 2.2250738585072014e-308;
const SQRT_DBL_MAX: f64 = 1.3407807929942596e+154;
const LOG_DBL_MIN: f64 = -7.0839641853226408e+02;
const LOG_DBL_MAX: f64 = 7.0978271289338397e+02;
const M_E: f64 = 2.71828182845904523536028747135;
const M_SQRT2: f64 = 1.41421356237309504880168872421;
const M_PI: f64 = 3.14159265358979323846264338328;
const M_SQRTPI: f64 = 1.77245385090551602729816748334;
const M_LN2: f64 = 0.69314718055994530941723212146;
const M_LNPI: f64 = 1.14472988584940017414342735135;
const M_EULER: f64 = 0.57721566490153286060651209008;
const LOG_ROOT_TWO_PI: f64 = 0.9189385332046727418;
/// `GSL_NAN`, which is C's `NAN`: the positive quiet NaN.
pub(crate) const GSL_NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

const fn r(val: f64, err: f64) -> SfResult { SfResult { val, err } }
#[inline(always)]
fn fabs(x: f64) -> f64 { x.abs() }
/// `GSL_SIGN(x)`.
#[inline(always)]
fn sign(x: f64) -> f64 { if x >= 0.0 { 1.0 } else { -1.0 } }
/// `GSL_ERROR_SELECT_2`.
#[inline(always)]
fn select2(a: Status, b: Status) -> Status { if a != Status::Success { a } else { b } }
/// `DOMAIN_ERROR(result)`.
#[inline]
fn domain_error(e: &mut Errors) -> (Status, SfResult) { (e.raise(Status::Edom), r(GSL_NAN, GSL_NAN)) }

/// `cheb_series` of specfunc/chebyshev.h.
struct Cheb {
    c: &'static [f64],
    order: usize,
    a: f64,
    b: f64,
}

/// `cheb_eval_e` of specfunc/cheb_eval.c.
fn cheb_eval_e(cs: &Cheb, x: f64) -> SfResult {
    let mut d = 0.0;
    let mut dd = 0.0;
    let y = (2.0 * x - cs.a - cs.b) / (cs.b - cs.a);
    let y2 = 2.0 * y;
    let mut e = 0.0;
    let mut j = cs.order;
    while j >= 1 {
        let temp = d;
        d = y2 * d - dd + cs.c[j];
        e += fabs(y2 * temp) + fabs(dd) + fabs(cs.c[j]);
        dd = temp;
        j -= 1;
    }
    {
        let temp = d;
        d = y * d - dd + 0.5 * cs.c[0];
        e += fabs(y * temp) + fabs(dd) + 0.5 * fabs(cs.c[0]);
    }
    r(d, DBL_EPSILON * e + fabs(cs.c[cs.order]))
}

// ---------------------------------------------------------------------------------------
// specfunc/exp.c

/// `gsl_sf_exp_err_e` of specfunc/exp.c: exp(x) for an x known to within dx.
pub fn exp_err_e(x: f64, dx: f64, e: &mut Errors) -> (Status, SfResult) {
    let adx = fabs(dx);
    if x + adx > LOG_DBL_MAX {
        (e.raise(Status::Eovrflw), r(f64::INFINITY, f64::INFINITY))
    } else if x - adx < LOG_DBL_MIN {
        (e.raise(Status::Eundrflw), r(0.0, DBL_MIN))
    } else {
        let ex = exp(x);
        let edx = exp(adx);
        let a = edx - 1.0 / edx;
        let mut err = ex * if DBL_EPSILON > a { DBL_EPSILON } else { a };
        err += 2.0 * DBL_EPSILON * fabs(ex);
        (Status::Success, r(ex, err))
    }
}

/// `gsl_sf_exprel_n_CF_e` of specfunc/exp.c (`exprel_n_CF`): the continued fraction of the
/// N-relative exponential, for a real N.
pub fn exprel_n_cf_e(big_n: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    const RECUR_BIG: f64 = SQRT_DBL_MAX;
    let maxiter = 5000;
    let mut n: i32 = 1;
    let mut anm2 = 1.0;
    let mut bnm2 = 0.0;
    let mut anm1 = 0.0;
    let mut bnm1 = 1.0;
    let a1 = 1.0;
    let b1 = 1.0;
    let a2 = -x;
    let b2 = big_n + 1.0;
    let mut an_ = b1 * anm1 + a1 * anm2;
    let mut bn_ = b1 * bnm1 + a1 * bnm2;
    n += 1;
    anm2 = anm1;
    bnm2 = bnm1;
    anm1 = an_;
    bnm1 = bn_;
    an_ = b2 * anm1 + a2 * anm2;
    bn_ = b2 * bnm1 + a2 * bnm2;
    let mut f = an_ / bn_;
    while n < maxiter {
        n += 1;
        anm2 = anm1;
        bnm2 = bnm1;
        anm1 = an_;
        bnm1 = bn_;
        let an = if n & 1 != 0 { ((n - 1) / 2) as f64 * x } else { -(big_n + (n / 2) as f64 - 1.0) * x };
        let bn = big_n + n as f64 - 1.0;
        an_ = bn * anm1 + an * anm2;
        bn_ = bn * bnm1 + an * bnm2;
        if fabs(an_) > RECUR_BIG || fabs(bn_) > RECUR_BIG {
            an_ /= RECUR_BIG;
            bn_ /= RECUR_BIG;
            anm1 /= RECUR_BIG;
            bnm1 /= RECUR_BIG;
            // (the original also scales Anm2 and Bnm2, which the next step overwrites)
        }
        let old_f = f;
        f = an_ / bn_;
        let del = old_f / f;
        if fabs(del - 1.0) < 2.0 * DBL_EPSILON { break; }
    }
    let res = r(f, 4.0 * (n as f64 + 1.0) * DBL_EPSILON * fabs(f));
    if n == maxiter { (e.raise(Status::Emaxiter), res) } else { (Status::Success, res) }
}

// ---------------------------------------------------------------------------------------
// specfunc/log.c

static LOPX_DATA: [f64; 21] = [
    2.16647910664395270521272590407,
    -0.28565398551049742084877469679,
    0.01517767255690553732382488171,
    -0.00200215904941415466274422081,
    0.00019211375164056698287947962,
    -0.00002553258886105542567601400,
    2.9004512660400621301999384544e-06,
    -3.8873813517057343800270917900e-07,
    4.7743678729400456026672697926e-08,
    -6.4501969776090319441714445454e-09,
    8.2751976628812389601561347296e-10,
    -1.1260499376492049411710290413e-10,
    1.4844576692270934446023686322e-11,
    -2.0328515972462118942821556033e-12,
    2.7291231220549214896095654769e-13,
    -3.7581977830387938294437434651e-14,
    5.1107345870861673561462339876e-15,
    -7.0722150011433276578323272272e-16,
    9.7089758328248469219003866867e-17,
    -1.3492637457521938883731579510e-17,
    1.8657327910677296608121390705e-18,
];
static LOPX_CS: Cheb = Cheb { c: &LOPX_DATA, order: 20, a: -1.0, b: 1.0 };

static LOPXMX_DATA: [f64; 20] = [
    -1.12100231323744103373737274541,
    0.19553462773379386241549597019,
    -0.01467470453808083971825344956,
    0.00166678250474365477643629067,
    -0.00018543356147700369785746902,
    0.00002280154021771635036301071,
    -2.8031253116633521699214134172e-06,
    3.5936568872522162983669541401e-07,
    -4.6241857041062060284381167925e-08,
    6.0822637459403991012451054971e-09,
    -8.0339824424815790302621320732e-10,
    1.0751718277499375044851551587e-10,
    -1.4445310914224613448759230882e-11,
    1.9573912180610336168921438426e-12,
    -2.6614436796793061741564104510e-13,
    3.6402634315269586532158344584e-14,
    -4.9937495922755006545809120531e-15,
    6.8802890218846809524646902703e-16,
    -9.5034129794804273611403251480e-17,
    1.3170135013050997157326965813e-17,
];
static LOPXMX_CS: Cheb = Cheb { c: &LOPXMX_DATA, order: 19, a: -1.0, b: 1.0 };

/// `gsl_sf_log_1plusx_e` of specfunc/log.c: log(1 + x).
pub fn log_1plusx_e(x: f64, e: &mut Errors) -> (Status, SfResult) {
    if x <= -1.0 {
        domain_error(e)
    } else if fabs(x) < ROOT6_DBL_EPSILON {
        let c1 = -0.5;
        let c2 = 1.0 / 3.0;
        let c3 = -1.0 / 4.0;
        let c4 = 1.0 / 5.0;
        let c5 = -1.0 / 6.0;
        let c6 = 1.0 / 7.0;
        let c7 = -1.0 / 8.0;
        let c8 = 1.0 / 9.0;
        let c9 = -1.0 / 10.0;
        let t = c5 + x * (c6 + x * (c7 + x * (c8 + x * c9)));
        let val = x * (1.0 + x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * t)))));
        (Status::Success, r(val, DBL_EPSILON * fabs(val)))
    } else if fabs(x) < 0.5 {
        let t = 0.5 * (8.0 * x + 1.0) / (x + 2.0);
        let c = cheb_eval_e(&LOPX_CS, t);
        (Status::Success, r(x * c.val, fabs(x * c.err)))
    } else {
        let val = log(1.0 + x);
        (Status::Success, r(val, DBL_EPSILON * fabs(val)))
    }
}

/// `gsl_sf_log_1plusx_mx_e` of specfunc/log.c: log(1 + x) - x.
pub fn log_1plusx_mx_e(x: f64, e: &mut Errors) -> (Status, SfResult) {
    if x <= -1.0 {
        domain_error(e)
    } else if fabs(x) < ROOT5_DBL_EPSILON {
        let c1 = -0.5;
        let c2 = 1.0 / 3.0;
        let c3 = -1.0 / 4.0;
        let c4 = 1.0 / 5.0;
        let c5 = -1.0 / 6.0;
        let c6 = 1.0 / 7.0;
        let c7 = -1.0 / 8.0;
        let c8 = 1.0 / 9.0;
        let c9 = -1.0 / 10.0;
        let t = c5 + x * (c6 + x * (c7 + x * (c8 + x * c9)));
        let val = x * x * (c1 + x * (c2 + x * (c3 + x * (c4 + x * t))));
        (Status::Success, r(val, DBL_EPSILON * fabs(val)))
    } else if fabs(x) < 0.5 {
        let t = 0.5 * (8.0 * x + 1.0) / (x + 2.0);
        let c = cheb_eval_e(&LOPXMX_CS, t);
        (Status::Success, r(x * x * c.val, x * x * c.err))
    } else {
        let lterm = log(1.0 + x);
        (Status::Success, r(lterm - x, DBL_EPSILON * (fabs(lterm) + fabs(x))))
    }
}

// ---------------------------------------------------------------------------------------
// specfunc/erfc.c

/// `erfc8_sum` of specfunc/erfc.c.
fn erfc8_sum(x: f64) -> f64 {
    const P: [f64; 6] = [
        2.97886562639399288862,
        7.409740605964741794425,
        6.1602098531096305440906,
        5.019049726784267463450058,
        1.275366644729965952479585264,
        0.5641895835477550741253201704,
    ];
    const Q: [f64; 7] = [
        3.3690752069827527677,
        9.608965327192787870698,
        17.08144074746600431571095,
        12.0489519278551290360340491,
        9.396034016235054150430579648,
        2.260528520767326969591866945,
        1.0,
    ];
    let mut num = P[5];
    for i in (0..=4).rev() { num = x * num + P[i]; }
    let mut den = Q[6];
    for i in (0..=5).rev() { den = x * den + Q[i]; }
    num / den
}

static ERFC_XLT1_DATA: [f64; 20] = [
    1.06073416421769980345174155056,
    -0.42582445804381043569204735291,
    0.04955262679620434040357683080,
    0.00449293488768382749558001242,
    -0.00129194104658496953494224761,
    -0.00001836389292149396270416979,
    0.00002211114704099526291538556,
    -5.23337485234257134673693179020e-7,
    -2.78184788833537885382530989578e-7,
    1.41158092748813114560316684249e-8,
    2.72571296330561699984539141865e-9,
    -2.06343904872070629406401492476e-10,
    -2.14273991996785367924201401812e-11,
    2.22990255539358204580285098119e-12,
    1.36250074650698280575807934155e-13,
    -1.95144010922293091898995913038e-14,
    -6.85627169231704599442806370690e-16,
    1.44506492869699938239521607493e-16,
    2.45935306460536488037576200030e-18,
    -9.29599561220523396007359328540e-19,
];
static ERFC_XLT1_CS: Cheb = Cheb { c: &ERFC_XLT1_DATA, order: 19, a: -1.0, b: 1.0 };

static ERFC_X15_DATA: [f64; 25] = [
    0.44045832024338111077637466616,
    -0.143958836762168335790826895326,
    0.044786499817939267247056666937,
    -0.013343124200271211203618353102,
    0.003824682739750469767692372556,
    -0.001058699227195126547306482530,
    0.000283859419210073742736310108,
    -0.000073906170662206760483959432,
    0.000018725312521489179015872934,
    -4.62530981164919445131297264430e-6,
    1.11558657244432857487884006422e-6,
    -2.63098662650834130067808832725e-7,
    6.07462122724551777372119408710e-8,
    -1.37460865539865444777251011793e-8,
    3.05157051905475145520096717210e-9,
    -6.65174789720310713757307724790e-10,
    1.42483346273207784489792999706e-10,
    -3.00141127395323902092018744545e-11,
    6.22171792645348091472914001250e-12,
    -1.26994639225668496876152836555e-12,
    2.55385883033257575402681845385e-13,
    -5.06258237507038698392265499770e-14,
    9.89705409478327321641264227110e-15,
    -1.90685978789192181051961024995e-15,
    3.50826648032737849245113757340e-16,
];
static ERFC_X15_CS: Cheb = Cheb { c: &ERFC_X15_DATA, order: 24, a: -1.0, b: 1.0 };

static ERFC_X510_DATA: [f64; 20] = [
    1.11684990123545698684297865808,
    0.003736240359381998520654927536,
    -0.000916623948045470238763619870,
    0.000199094325044940833965078819,
    -0.000040276384918650072591781859,
    7.76515264697061049477127605790e-6,
    -1.44464794206689070402099225301e-6,
    2.61311930343463958393485241947e-7,
    -4.61833026634844152345304095560e-8,
    8.00253111512943601598732144340e-9,
    -1.36291114862793031395712122089e-9,
    2.28570483090160869607683087722e-10,
    -3.78022521563251805044056974560e-11,
    6.17253683874528285729910462130e-12,
    -9.96019290955316888445830597430e-13,
    1.58953143706980770269506726000e-13,
    -2.51045971047162509999527428316e-14,
    3.92607828989125810013581287560e-15,
    -6.07970619384160374392535453420e-16,
    9.12600607264794717315507477670e-17,
];
static ERFC_X510_CS: Cheb = Cheb { c: &ERFC_X510_DATA, order: 19, a: -1.0, b: 1.0 };

/// `a * b` with the NaN of x86-64 at every level of optimisation and on every processor: the
/// first NaN operand, made quiet.
#[inline]
fn x86_mul(a: f64, b: f64) -> f64 {
    let r = a * b;
    if !r.is_nan() { r }
    else if a.is_nan() { f64::from_bits(a.to_bits() | 0x0008_0000_0000_0000) }
    else if b.is_nan() { f64::from_bits(b.to_bits() | 0x0008_0000_0000_0000) }
    else { f64::from_bits(0xfff8_0000_0000_0000) }
}

/// `gsl_sf_erfc_e` of specfunc/erfc.c: the complementary error function.
pub fn erfc_e(x: f64) -> SfResult {
    let ax = fabs(x);
    let e_val;
    let e_err;
    if ax <= 1.0 {
        let t = 2.0 * ax - 1.0;
        let c = cheb_eval_e(&ERFC_XLT1_CS, t);
        e_val = c.val;
        e_err = c.err;
    } else if ax <= 5.0 {
        let ex2 = exp(-x * x);
        let t = 0.5 * (ax - 3.0);
        let c = cheb_eval_e(&ERFC_X15_CS, t);
        e_val = ex2 * c.val;
        e_err = ex2 * (c.err + 2.0 * fabs(x) * DBL_EPSILON);
    } else if ax < 10.0 {
        let exterm = exp(-x * x) / ax;
        let t = (2.0 * ax - 15.0) / 5.0;
        let c = cheb_eval_e(&ERFC_X510_CS, t);
        e_val = exterm * c.val;
        e_err = exterm * (c.err + 2.0 * fabs(x) * DBL_EPSILON + DBL_EPSILON);
    } else {
        // erfc8
        let mut v = erfc8_sum(ax);
        // two NaNs of opposite sign meet here when x is a NaN: the library keeps the first
        v = x86_mul(v, exp(-ax * ax));
        e_val = v;
        e_err = (x * x + 1.0) * DBL_EPSILON * fabs(e_val);
    }
    let val = if x < 0.0 { 2.0 - e_val } else { e_val };
    let mut err = e_err;
    err += 2.0 * DBL_EPSILON * fabs(val);
    r(val, err)
}

// ---------------------------------------------------------------------------------------
// specfunc/gamma.c

static GSTAR_A_DATA: [f64; 30] = [
    2.16786447866463034423060819465,
    -0.05533249018745584258035832802,
    0.01800392431460719960888319748,
    -0.00580919269468937714480019814,
    0.00186523689488400339978881560,
    -0.00059746524113955531852595159,
    0.00019125169907783353925426722,
    -0.00006124996546944685735909697,
    0.00001963889633130842586440945,
    -6.3067741254637180272515795142e-06,
    2.0288698405861392526872789863e-06,
    -6.5384896660838465981983750582e-07,
    2.1108698058908865476480734911e-07,
    -6.8260714912274941677892994580e-08,
    2.2108560875880560555583978510e-08,
    -7.1710331930255456643627187187e-09,
    2.3290892983985406754602564745e-09,
    -7.5740371598505586754890405359e-10,
    2.4658267222594334398525312084e-10,
    -8.0362243171659883803428749516e-11,
    2.6215616826341594653521346229e-11,
    -8.5596155025948750540420068109e-12,
    2.7970831499487963614315315444e-12,
    -9.1471771211886202805502562414e-13,
    2.9934720198063397094916415927e-13,
    -9.8026575909753445931073620469e-14,
    3.2116773667767153777571410671e-14,
    -1.0518035333878147029650507254e-14,
    3.4144405720185253938994854173e-15,
    -1.0115153943081187052322643819e-15,
];
static GSTAR_A_CS: Cheb = Cheb { c: &GSTAR_A_DATA, order: 29, a: -1.0, b: 1.0 };

static GSTAR_B_DATA: [f64; 30] = [
    0.0057502277273114339831606096782,
    0.0004496689534965685038254147807,
    -0.0001672763153188717308905047405,
    0.0000615137014913154794776670946,
    -0.0000223726551711525016380862195,
    8.0507405356647954540694800545e-06,
    -2.8671077107583395569766746448e-06,
    1.0106727053742747568362254106e-06,
    -3.5265558477595061262310873482e-07,
    1.2179216046419401193247254591e-07,
    -4.1619640180795366971160162267e-08,
    1.4066283500795206892487241294e-08,
    -4.6982570380537099016106141654e-09,
    1.5491248664620612686423108936e-09,
    -5.0340936319394885789686867772e-10,
    1.6084448673736032249959475006e-10,
    -5.0349733196835456497619787559e-11,
    1.5357154939762136997591808461e-11,
    -4.5233809655775649997667176224e-12,
    1.2664429179254447281068538964e-12,
    -3.2648287937449326771785041692e-13,
    7.1528272726086133795579071407e-14,
    -9.4831735252566034505739531258e-15,
    -2.3124001991413207293120906691e-15,
    2.8406613277170391482590129474e-15,
    -1.7245370321618816421281770927e-15,
    8.6507923128671112154695006592e-16,
    -3.9506563665427555895391869919e-16,
    1.6779342132074761078792361165e-16,
    -6.0483153034414765129837716260e-17,
];
static GSTAR_B_CS: Cheb = Cheb { c: &GSTAR_B_DATA, order: 29, a: -1.0, b: 1.0 };

const LANCZOS_7_C: [f64; 9] = [
    0.99999999999980993227684700473478,
    676.520368121885098567009190444019,
    -1259.13921672240287047156078755283,
    771.3234287776530788486528258894,
    -176.61502916214059906584551354,
    12.507343278686904814458936853,
    -0.13857109526572011689554707,
    9.984369578019570859563e-6,
    1.50563273514931155834e-7,
];

/// `lngamma_lanczos` of specfunc/gamma.c.
fn lngamma_lanczos(mut x: f64) -> SfResult {
    x -= 1.0;
    let mut ag = LANCZOS_7_C[0];
    for k in 1..=8 { ag += LANCZOS_7_C[k] / (x + k as f64); }
    let term1 = (x + 0.5) * log((x + 7.5) / M_E);
    let term2 = LOG_ROOT_TWO_PI + log(ag);
    let val = term1 + (term2 - 7.0);
    let mut err = 2.0 * DBL_EPSILON * (fabs(term1) + fabs(term2) + 7.0);
    err += DBL_EPSILON * fabs(val);
    r(val, err)
}

/// `lngamma_sgn_0` of specfunc/gamma.c: x = eps near zero.
fn lngamma_sgn_0(eps: f64) -> (SfResult, f64) {
    let c1 = -0.07721566490153286061;
    let c2 = -0.01094400467202744461;
    let c3 = 0.09252092391911371098;
    let c4 = -0.01827191316559981266;
    let c5 = 0.01800493109685479790;
    let c6 = -0.00685088537872380685;
    let c7 = 0.00399823955756846603;
    let c8 = -0.00189430621687107802;
    let c9 = 0.00097473237804513221;
    let c10 = -0.00048434392722255893;
    let g6 = c6 + eps * (c7 + eps * (c8 + eps * (c9 + eps * c10)));
    let g = eps * (c1 + eps * (c2 + eps * (c3 + eps * (c4 + eps * (c5 + eps * g6)))));
    let gee = g + 1.0 / (1.0 + eps) + 0.5 * eps;
    let val = log(gee / fabs(eps));
    (r(val, 4.0 * DBL_EPSILON * fabs(val)), sign(eps))
}

/// `lngamma_sgn_sing` of specfunc/gamma.c: x = -N + eps near a negative integer. Only N = 1
/// is ported.
fn lngamma_sgn_sing(n: i32, eps: f64, e: &mut Errors) -> (Status, SfResult, f64) {
    if eps == 0.0 {
        (e.raise(Status::Edom), r(0.0, 0.0), 0.0)
    } else if n == 1 {
        let c0 = 0.07721566490153286061;
        let c1 = 0.08815966957356030521;
        let c2 = -0.00436125434555340577;
        let c3 = 0.01391065882004640689;
        let c4 = -0.00409427227680839100;
        let c5 = 0.00275661310191541584;
        let c6 = -0.00124162645565305019;
        let c7 = 0.00065267976121802783;
        let c8 = -0.00032205261682710437;
        let c9 = 0.00016229131039545456;
        let g5 = c5 + eps * (c6 + eps * (c7 + eps * (c8 + eps * c9)));
        let g = eps * (c0 + eps * (c1 + eps * (c2 + eps * (c3 + eps * (c4 + eps * g5)))));
        let gam_e = g - 1.0 - 0.5 * eps * (1.0 + 3.0 * eps) / (1.0 - eps * eps);
        let val = log(fabs(gam_e) / fabs(eps));
        (Status::Success, r(val, 2.0 * DBL_EPSILON * fabs(val)), if eps > 0.0 { -1.0 } else { 1.0 })
    } else {
        panic!("fast_gsl: lngamma within 0.015 of the negative integer -{n} is not ported (eps {eps:e})");
    }
}

/// `lngamma_1_pade` of specfunc/gamma.c.
fn lngamma_1_pade(eps: f64) -> SfResult {
    let n1 = -1.0017419282349508699871138440;
    let n2 = 1.7364839209922879823280541733;
    let d1 = 1.2433006018858751556055436011;
    let d2 = 5.0456274100274010152489597514;
    let num = (eps + n1) * (eps + n2);
    let den = (eps + d1) * (eps + d2);
    let pade = 2.0816265188662692474880210318 * num / den;
    let c0 = 0.004785324257581753;
    let c1 = -0.01192457083645441;
    let c2 = 0.01931961413960498;
    let c3 = -0.02594027398725020;
    let c4 = 0.03141928755021455;
    let eps5 = eps * eps * eps * eps * eps;
    let corr = eps5 * (c0 + eps * (c1 + eps * (c2 + eps * (c3 + c4 * eps))));
    let val = eps * (pade + corr);
    r(val, 2.0 * DBL_EPSILON * fabs(val))
}

/// `lngamma_2_pade` of specfunc/gamma.c.
fn lngamma_2_pade(eps: f64) -> SfResult {
    let n1 = 1.000895834786669227164446568;
    let n2 = 4.209376735287755081642901277;
    let d1 = 2.618851904903217274682578255;
    let d2 = 10.85766559900983515322922936;
    let num = (eps + n1) * (eps + n2);
    let den = (eps + d1) * (eps + d2);
    let pade = 2.85337998765781918463568869 * num / den;
    let c0 = 0.0001139406357036744;
    let c1 = -0.0001365435269792533;
    let c2 = 0.0001067287169183665;
    let c3 = -0.0000693271800931282;
    let c4 = 0.0000407220927867950;
    let eps5 = eps * eps * eps * eps * eps;
    let corr = eps5 * (c0 + eps * (c1 + eps * (c2 + eps * (c3 + c4 * eps))));
    let val = eps * (pade + corr);
    r(val, 2.0 * DBL_EPSILON * fabs(val))
}

/// `gammastar_ser` of specfunc/gamma.c.
fn gammastar_ser(x: f64) -> SfResult {
    let y = 1.0 / (x * x);
    let c0 = 1.0 / 12.0;
    let c1 = -1.0 / 360.0;
    let c2 = 1.0 / 1260.0;
    let c3 = -1.0 / 1680.0;
    let c4 = 1.0 / 1188.0;
    let c5 = -691.0 / 360360.0;
    let c6 = 1.0 / 156.0;
    let c7 = -3617.0 / 122400.0;
    let ser = c0 + y * (c1 + y * (c2 + y * (c3 + y * (c4 + y * (c5 + y * (c6 + y * c7))))));
    let val = exp(ser / x);
    let m = ser / x;
    r(val, 2.0 * DBL_EPSILON * val * if 1.0 > m { 1.0 } else { m })
}

/// The shared body of `gsl_sf_lngamma_e` and `gsl_sf_lngamma_sgn_e`, which differ in the
/// argument of the sine below 0.5 (pi (1 - x) in the first, pi x in the second).
fn lngamma_both(x: f64, with_sign: bool, e: &mut Errors) -> (Status, SfResult, f64) {
    if fabs(x - 1.0) < 0.01 {
        let mut res = lngamma_1_pade(x - 1.0);
        res.err *= 1.0 / (DBL_EPSILON + fabs(x - 1.0));
        (Status::Success, res, 1.0)
    } else if fabs(x - 2.0) < 0.01 {
        let mut res = lngamma_2_pade(x - 2.0);
        res.err *= 1.0 / (DBL_EPSILON + fabs(x - 2.0));
        (Status::Success, res, 1.0)
    } else if x >= 0.5 {
        (Status::Success, lngamma_lanczos(x), 1.0)
    } else if x == 0.0 {
        let (st, res) = domain_error(e);
        (st, res, 0.0)
    } else if fabs(x) < 0.02 {
        let (res, sgn) = lngamma_sgn_0(x);
        (Status::Success, res, sgn)
    } else if x > -0.5 / (DBL_EPSILON * M_PI) {
        let z = 1.0 - x;
        let s = sin(M_PI * if with_sign { x } else { z });
        let as_ = fabs(s);
        if s == 0.0 {
            let (st, res) = domain_error(e);
            (st, res, 0.0)
        } else if as_ < M_PI * 0.015 {
            if x < i32::MIN as f64 + 2.0 {
                (e.raise(Status::Eround), r(0.0, 0.0), 0.0)
            } else {
                let n = -((x - 0.5) as i32);
                let eps = x + n as f64;
                lngamma_sgn_sing(n, eps, e)
            }
        } else {
            let lg_z = lngamma_lanczos(z);
            let val = M_LNPI - (log(as_) + lg_z.val);
            (Status::Success, r(val, 2.0 * DBL_EPSILON * fabs(val) + lg_z.err), if s > 0.0 { 1.0 } else { -1.0 })
        }
    } else {
        (e.raise(Status::Eround), r(0.0, 0.0), 0.0)
    }
}

/// `gsl_sf_lngamma_e` of specfunc/gamma.c: log|Gamma(x)|.
pub fn lngamma_e(x: f64, e: &mut Errors) -> (Status, SfResult) {
    let (st, res, _) = lngamma_both(x, false, e);
    (st, res)
}

/// `gsl_sf_lngamma_sgn_e` of specfunc/gamma.c: log|Gamma(x)| and the sign of Gamma(x).
pub fn lngamma_sgn_e(x: f64, e: &mut Errors) -> (Status, SfResult, f64) { lngamma_both(x, true, e) }

/// `gsl_sf_lngamma` of specfunc/gamma.c: the value of [`lngamma_e`], whatever its status.
pub fn lngamma(x: f64, e: &mut Errors) -> f64 {
    let (st, res) = lngamma_e(x, e);
    if st != Status::Success { e.raise(st); }
    res.val
}

/// `gsl_sf_gammastar_e` of specfunc/gamma.c: Gamma(x) over its Stirling approximation.
pub fn gammastar_e(x: f64, e: &mut Errors) -> (Status, SfResult) {
    if x <= 0.0 {
        domain_error(e)
    } else if x < 0.5 {
        let (stat_lg, lg) = lngamma_e(x, e);
        let lx = log(x);
        let c = 0.5 * (M_LN2 + M_LNPI);
        let lnr_val = lg.val - (x - 0.5) * lx + x - c;
        let lnr_err = lg.err + 2.0 * DBL_EPSILON * ((x + 0.5) * fabs(lx) + c);
        let (stat_e, res) = exp_err_e(lnr_val, lnr_err, e);
        (select2(stat_lg, stat_e), res)
    } else if x < 2.0 {
        let t = 4.0 / 3.0 * (x - 0.5) - 1.0;
        (Status::Success, cheb_eval_e(&GSTAR_A_CS, t))
    } else if x < 10.0 {
        let t = 0.25 * (x - 2.0) - 1.0;
        let c = cheb_eval_e(&GSTAR_B_CS, t);
        let val = c.val / (x * x) + 1.0 + 1.0 / (12.0 * x);
        let mut err = c.err / (x * x);
        err += 2.0 * DBL_EPSILON * fabs(val);
        (Status::Success, r(val, err))
    } else if x < 1.0 / ROOT4_DBL_EPSILON {
        (Status::Success, gammastar_ser(x))
    } else if x < 1.0 / DBL_EPSILON {
        let xi = 1.0 / x;
        let val = 1.0 + xi / 12.0 * (1.0 + xi / 24.0 * (1.0 - xi * (139.0 / 180.0 + 571.0 / 8640.0 * xi)));
        (Status::Success, r(val, 2.0 * DBL_EPSILON * fabs(val)))
    } else {
        (Status::Success, r(1.0, 1.0 / x))
    }
}

// ---------------------------------------------------------------------------------------
// specfunc/beta.c

/// `isnegint` of specfunc/beta.c.
fn isnegint(x: f64) -> bool { x < 0.0 && x == x.floor() }

/// `gsl_sf_lnbeta_sgn_e` of specfunc/beta.c: log|B(x, y)| and the sign of B(x, y).
pub fn lnbeta_sgn_e(x: f64, y: f64, e: &mut Errors) -> (Status, SfResult, f64) {
    if x == 0.0 || y == 0.0 || isnegint(x) || isnegint(y) {
        let (st, res) = domain_error(e);
        return (st, res, 0.0);
    }
    if x > 0.0 && y > 0.0 {
        let max = if x > y { x } else { y };
        let min = if x < y { x } else { y };
        let rat = min / max;
        if rat < 0.2 {
            let (_, gsx) = gammastar_e(x, e);
            let (_, gsy) = gammastar_e(y, e);
            let (_, gsxy) = gammastar_e(x + y, e);
            let (_, lnopr) = log_1plusx_e(rat, e);
            let lnpre_val = log(gsx.val * gsy.val / gsxy.val * M_SQRT2 * M_SQRTPI);
            let lnpre_err = gsx.err / gsx.val + gsy.err / gsy.val + gsxy.err / gsxy.val;
            let t1 = min * log(rat);
            let t2 = 0.5 * log(min);
            let t3 = (x + y - 0.5) * lnopr.val;
            let lnpow_val = t1 - t2 - t3;
            let mut lnpow_err = DBL_EPSILON * (fabs(t1) + fabs(t2) + fabs(t3));
            lnpow_err += fabs(x + y - 0.5) * lnopr.err;
            let val = lnpre_val + lnpow_val;
            let mut err = lnpre_err + lnpow_err;
            err += 2.0 * DBL_EPSILON * fabs(val);
            return (Status::Success, r(val, err), 1.0);
        }
    }
    let xy = x + y;
    let (stat_gx, lgx, sgx) = lngamma_sgn_e(x, e);
    let (stat_gy, lgy, sgy) = lngamma_sgn_e(y, e);
    let (stat_gxy, lgxy, sgxy) = lngamma_sgn_e(xy, e);
    let sgn = sgx * sgy * sgxy;
    let val = lgx.val + lgy.val - lgxy.val;
    let mut err = lgx.err + lgy.err + lgxy.err;
    err += 2.0 * DBL_EPSILON * (fabs(lgx.val) + fabs(lgy.val) + fabs(lgxy.val));
    err += 2.0 * DBL_EPSILON * fabs(val);
    (select2(stat_gx, select2(stat_gy, stat_gxy)), r(val, err), sgn)
}

/// `gsl_sf_lnbeta_e` of specfunc/beta.c: log B(x, y).
pub fn lnbeta_e(x: f64, y: f64, e: &mut Errors) -> (Status, SfResult) {
    let (status, res, sgn) = lnbeta_sgn_e(x, y, e);
    if sgn == -1.0 { return domain_error(e); }
    (status, res)
}

/// `gsl_sf_lnbeta` of specfunc/beta.c: the value of [`lnbeta_e`], whatever its status.
pub fn lnbeta(x: f64, y: f64, e: &mut Errors) -> f64 {
    let (st, res) = lnbeta_e(x, y, e);
    if st != Status::Success { e.raise(st); }
    res.val
}

// ---------------------------------------------------------------------------------------
// specfunc/gamma_inc.c

/// `gamma_inc_D` of specfunc/gamma_inc.c: x^a e^(-x) / Gamma(a + 1).
fn gamma_inc_d(a: f64, x: f64, e: &mut Errors) -> SfResult {
    if a < 10.0 {
        let (_, lg) = lngamma_e(a + 1.0, e);
        let lnr = a * log(x) - x - lg.val;
        let val = exp(lnr);
        // exp is never negative, so the compiled original takes no absolute value of it, and
        // a NaN keeps its sign here (x infinite: the logarithm above is Inf - Inf)
        let err = if val.is_nan() { val } else { 2.0 * DBL_EPSILON * (fabs(lnr) + 1.0) * val };
        r(val, err)
    } else {
        let mut ln_term;
        if x < 0.5 * a {
            let u = x / a;
            let ln_u = log(u);
            ln_term = r(ln_u - u + 1.0, (fabs(ln_u) + fabs(u) + 1.0) * DBL_EPSILON);
        } else {
            let mu = (x - a) / a;
            ln_term = log_1plusx_mx_e(mu, e).1;
            ln_term.err += DBL_EPSILON * fabs(mu);
        }
        let (_, gstar) = gammastar_e(a, e);
        let term1 = exp(a * ln_term.val) / (2.0 * M_PI * a).sqrt();
        let val = term1 / gstar.val;
        let mut err = 2.0 * DBL_EPSILON * (fabs(a * ln_term.val) + 1.0) * fabs(val);
        err += fabs(a) * ln_term.err * fabs(val);
        err += gstar.err / fabs(gstar.val) * fabs(val);
        r(val, err)
    }
}

/// `gamma_inc_P_series` of specfunc/gamma_inc.c.
fn gamma_inc_p_series(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    let nmax: i32 = 10000;
    let d = gamma_inc_d(a, x, e);
    if x > 0.995 * a && a > 1e5 {
        let (status, cf) = exprel_n_cf_e(a, x, e);
        return (status, r(d.val * cf.val, fabs(d.val * cf.err) + fabs(d.err * cf.val)));
    }
    if x > a + nmax as f64 {
        // The original returns here without a result; none of its callers comes here.
        return (e.raise(Status::Emaxiter), r(GSL_NAN, GSL_NAN));
    }
    let mut sum = 1.0;
    let mut term = 1.0;
    let nlow: i32 = if x > a { (x - a) as i32 } else { 0 };
    let mut n: i32 = 1;
    while n < nlow {
        term *= x / (a + n as f64);
        sum += term;
        n += 1;
    }
    while n < nmax {
        term *= x / (a + n as f64);
        sum += term;
        if fabs(term / sum) < DBL_EPSILON { break; }
        n += 1;
    }
    let tnp1 = (x / (a + n as f64)) * term;
    let remainder = tnp1 / (1.0 - x / (a + n as f64 + 1.0));
    let val = d.val * sum;
    let mut err = d.err * fabs(sum) + fabs(d.val * remainder);
    err += (1.0 + n as f64) * DBL_EPSILON * fabs(val);
    if n == nmax && fabs(remainder / sum) > SQRT_DBL_EPSILON {
        (e.raise(Status::Emaxiter), r(val, err))
    } else {
        (Status::Success, r(val, err))
    }
}

/// `gamma_inc_Q_large_x` of specfunc/gamma_inc.c.
fn gamma_inc_q_large_x(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    let nmax: i32 = 5000;
    let d = gamma_inc_d(a, x, e);
    let mut sum = 1.0;
    let mut term = 1.0;
    let mut last = 1.0;
    let mut n: i32 = 1;
    while n < nmax {
        term *= (a - n as f64) / x;
        if fabs(term / last) > 1.0 { break; }
        if fabs(term / sum) < DBL_EPSILON { break; }
        sum += term;
        last = term;
        n += 1;
    }
    let val = d.val * (a / x) * sum;
    let mut err = d.err * fabs((a / x) * sum);
    // (with x infinite both terms are NaN, and the sum keeps the first one's sign)
    if !err.is_nan() { err += 2.0 * DBL_EPSILON * fabs(val); }
    if n == nmax { (e.raise(Status::Emaxiter), r(val, err)) } else { (Status::Success, r(val, err)) }
}

/// `gamma_inc_Q_asymp_unif` of specfunc/gamma_inc.c: x near a, both large.
fn gamma_inc_q_asymp_unif(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    let rta = a.sqrt();
    let eps = (x - a) / a;
    let (stat_ln, ln_term) = log_1plusx_mx_e(eps, e);
    let eta = sign(eps) * (-2.0 * ln_term.val).sqrt();
    let erfc = erfc_e(eta * rta / M_SQRT2);
    let c0;
    let c1;
    if fabs(eps) < ROOT5_DBL_EPSILON {
        c0 = -1.0 / 3.0 + eps * (1.0 / 12.0 - eps * (23.0 / 540.0 - eps * (353.0 / 12960.0 - eps * 589.0 / 30240.0)));
        c1 = -1.0 / 540.0 - eps / 288.0;
    } else {
        let rt_term = (-2.0 * ln_term.val / (eps * eps)).sqrt();
        let lam = x / a;
        c0 = (1.0 - 1.0 / rt_term) / eps;
        c1 = -(eta * eta * eta * (lam * lam + 10.0 * lam + 1.0) - 12.0 * eps * eps * eps) / (12.0 * eta * eta * eta * eps * eps * eps);
    }
    let big_r = exp(-0.5 * a * eta * eta) / (M_SQRT2 * M_SQRTPI * rta) * (c0 + c1 / a);
    let val = 0.5 * erfc.val + big_r;
    let mut err = DBL_EPSILON * fabs(big_r * 0.5 * a * eta * eta) + 0.5 * erfc.err;
    err += 2.0 * DBL_EPSILON * fabs(val);
    (stat_ln, r(val, err))
}

/// `gamma_inc_F_CF` of specfunc/gamma_inc.c: the continued fraction of Q(a, x).
fn gamma_inc_f_cf(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    let nmax: i32 = 5000;
    let small = DBL_EPSILON * DBL_EPSILON * DBL_EPSILON;
    let mut hn = 1.0;
    let mut cn = 1.0 / small;
    let mut dn = 1.0;
    let mut n: i32 = 2;
    while n < nmax {
        let an = if n & 1 != 0 { 0.5 * (n - 1) as f64 / x } else { (0.5 * n as f64 - a) / x };
        dn = 1.0 + an * dn;
        if fabs(dn) < small { dn = small; }
        cn = 1.0 + an / cn;
        if fabs(cn) < small { cn = small; }
        dn = 1.0 / dn;
        let delta = cn * dn;
        hn *= delta;
        if fabs(delta - 1.0) < DBL_EPSILON { break; }
        n += 1;
    }
    let mut err = 2.0 * DBL_EPSILON * fabs(hn);
    err += DBL_EPSILON * (2.0 + 0.5 * n as f64) * fabs(hn);
    if n == nmax { (e.raise(Status::Emaxiter), r(hn, err)) } else { (Status::Success, r(hn, err)) }
}

/// `gamma_inc_Q_CF` of specfunc/gamma_inc.c.
fn gamma_inc_q_cf(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    let d = gamma_inc_d(a, x, e);
    let (stat_f, f) = gamma_inc_f_cf(a, x, e);
    let val = d.val * (a / x) * f.val;
    let err = d.err * fabs((a / x) * f.val) + fabs(d.val * a / x * f.err);
    (stat_f, r(val, err))
}

/// `gamma_inc_Q_series` of specfunc/gamma_inc.c: small a and x.
fn gamma_inc_q_series(a: f64, x: f64) -> (Status, SfResult) {
    let term1;
    {
        let pg21 = -2.404113806319188570799476;
        let lnx = log(x);
        let el = M_EULER + lnx;
        let c1 = -el;
        let c2 = M_PI * M_PI / 12.0 - 0.5 * el * el;
        let c3 = el * (M_PI * M_PI / 12.0 - el * el / 6.0) + pg21 / 6.0;
        let c4 = -0.04166666666666666667
            * (-1.758243446661483480 + lnx)
            * (-0.764428657272716373 + lnx)
            * (0.723980571623507657 + lnx)
            * (4.107554191916823640 + lnx);
        let c5 = -0.0083333333333333333
            * (-2.06563396085715900 + lnx)
            * (-1.28459889470864700 + lnx)
            * (-0.27583535756454143 + lnx)
            * (1.33677371336239618 + lnx)
            * (5.17537282427561550 + lnx);
        let c6 = -0.0013888888888888889
            * (-2.30814336454783200 + lnx)
            * (-1.65846557706987300 + lnx)
            * (-0.88768082560020400 + lnx)
            * (0.17043847751371778 + lnx)
            * (1.92135970115863890 + lnx)
            * (6.22578557795474900 + lnx);
        let c7 = -0.00019841269841269841
            * (-2.5078657901291800 + lnx)
            * (-1.9478900888958200 + lnx)
            * (-1.3194837322612730 + lnx)
            * (-0.5281322700249279 + lnx)
            * (0.5913834939078759 + lnx)
            * (2.4876819633378140 + lnx)
            * (7.2648160783762400 + lnx);
        let c8 = -0.00002480158730158730
            * (-2.677341544966400 + lnx)
            * (-2.182810448271700 + lnx)
            * (-1.649350342277400 + lnx)
            * (-1.014099048290790 + lnx)
            * (-0.191366955370652 + lnx)
            * (0.995403817918724 + lnx)
            * (3.041323283529310 + lnx)
            * (8.295966556941250 + lnx);
        let c9 = -2.75573192239859e-6
            * (-2.8243487670469080 + lnx)
            * (-2.3798494322701120 + lnx)
            * (-1.9143674728689960 + lnx)
            * (-1.3814529102920370 + lnx)
            * (-0.7294312810261694 + lnx)
            * (0.1299079285269565 + lnx)
            * (1.3873333251885240 + lnx)
            * (3.5857258865210760 + lnx)
            * (9.3214237073814600 + lnx);
        let c10 = -2.75573192239859e-7
            * (-2.9540329644556910 + lnx)
            * (-2.5491366926991850 + lnx)
            * (-2.1348279229279880 + lnx)
            * (-1.6741881076349450 + lnx)
            * (-1.1325949616098420 + lnx)
            * (-0.4590034650618494 + lnx)
            * (0.4399352987435699 + lnx)
            * (1.7702236517651670 + lnx)
            * (4.1231539047474080 + lnx)
            * (10.342627908148680 + lnx);
        term1 = a * (c1 + a * (c2 + a * (c3 + a * (c4 + a * (c5 + a * (c6 + a * (c7 + a * (c8 + a * (c9 + a * c10)))))))));
    }
    let nmax: i32 = 5000;
    let mut t = 1.0;
    let mut sum = 1.0;
    let mut n: i32 = 1;
    while n < nmax {
        t *= -x / (n as f64 + 1.0);
        sum += (a + 1.0) / (a + n as f64 + 1.0) * t;
        if fabs(t / sum) < DBL_EPSILON { break; }
        n += 1;
    }
    // The original does not tell the error handler here; it only returns the code.
    let stat_sum = if n == nmax { Status::Emaxiter } else { Status::Success };
    let term2 = (1.0 - term1) * a / (a + 1.0) * x * sum;
    let val = term1 + term2;
    let mut err = DBL_EPSILON * (fabs(term1) + 2.0 * fabs(term2));
    err += 2.0 * DBL_EPSILON * fabs(val);
    (stat_sum, r(val, err))
}

/// 1 - P as `gsl_sf_gamma_inc_Q_e` forms it from the series.
fn one_minus(stat: Status, p: SfResult) -> (Status, SfResult) {
    let val = 1.0 - p.val;
    let mut err = p.err;
    err += 2.0 * DBL_EPSILON * fabs(val);
    (stat, r(val, err))
}

/// `gsl_sf_gamma_inc_Q_e` of specfunc/gamma_inc.c: the normalised upper incomplete gamma
/// function Q(a, x).
pub fn gamma_inc_q_e(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    if a < 0.0 || x < 0.0 {
        domain_error(e)
    } else if x == 0.0 {
        (Status::Success, r(1.0, 0.0))
    } else if a == 0.0 {
        (Status::Success, r(0.0, 0.0))
    } else if x <= 0.5 * a {
        let (stat_p, p) = gamma_inc_p_series(a, x, e);
        one_minus(stat_p, p)
    } else if a >= 1.0e+06 && (x - a) * (x - a) < a {
        gamma_inc_q_asymp_unif(a, x, e)
    } else if a < 0.2 && x < 5.0 {
        gamma_inc_q_series(a, x)
    } else if a <= x {
        if x <= 1.0e+06 { gamma_inc_q_cf(a, x, e) } else { gamma_inc_q_large_x(a, x, e) }
    } else if x > a - a.sqrt() {
        gamma_inc_q_cf(a, x, e)
    } else {
        let (stat_p, p) = gamma_inc_p_series(a, x, e);
        one_minus(stat_p, p)
    }
}

/// `gsl_sf_gamma_inc_P_e` of specfunc/gamma_inc.c: the normalised lower incomplete gamma
/// function P(a, x).
pub fn gamma_inc_p_e(a: f64, x: f64, e: &mut Errors) -> (Status, SfResult) {
    if a <= 0.0 || x < 0.0 {
        domain_error(e)
    } else if x == 0.0 {
        (Status::Success, r(0.0, 0.0))
    } else if x < 20.0 || x < 0.5 * a {
        gamma_inc_p_series(a, x, e)
    } else if a > 1.0e+06 && (x - a) * (x - a) < a {
        let (stat_q, q) = gamma_inc_q_asymp_unif(a, x, e);
        one_minus(stat_q, q)
    } else if a <= x {
        let (stat_q, q) = if a > 0.2 * x { gamma_inc_q_cf(a, x, e) } else { gamma_inc_q_large_x(a, x, e) };
        one_minus(stat_q, q)
    } else if (x - a) * (x - a) < a {
        let (stat_q, q) = gamma_inc_q_cf(a, x, e);
        one_minus(stat_q, q)
    } else {
        gamma_inc_p_series(a, x, e)
    }
}

/// `gsl_sf_gamma_inc_Q` of specfunc/gamma_inc.c: the value of [`gamma_inc_q_e`], whatever
/// its status.
pub fn gamma_inc_q(a: f64, x: f64, e: &mut Errors) -> f64 {
    let (st, res) = gamma_inc_q_e(a, x, e);
    if st != Status::Success { e.raise(st); }
    res.val
}

/// `gsl_sf_gamma_inc_P` of specfunc/gamma_inc.c: the value of [`gamma_inc_p_e`], whatever
/// its status.
pub fn gamma_inc_p(a: f64, x: f64, e: &mut Errors) -> f64 {
    let (st, res) = gamma_inc_p_e(a, x, e);
    if st != Status::Success { e.raise(st); }
    res.val
}
