// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! R's `integrate()`: follows src/library/stats/R/integrate.R, src/library/stats/src/integrate.c
//! and src/appl/integrate.c of R 4.5.2 (QUADPACK's `dqagse` and `dqagie` with the 21-point
//! and the transformed 15-point Gauss-Kronrod rules, the epsilon algorithm `dqelg` and the
//! ordering `dqpsrt`, as R translated them to C), operation for operation. The integrand is
//! called as R calls it: once per rule with all its points (21, or 15 and for a doubly
//! infinite range 15 more), in R's order.
//!
//! The one function of the C library in it is `pow(x, 1.5)`, [`fast_libm::pow`].

/// What `integrate()` returns: `value`, `abs.error`, `subdivisions` and the error code `ierr`
/// with R's `message` for it.
#[derive(Clone, Debug, PartialEq)]
pub struct Integral {
    pub value: f64,
    pub abs_error: f64,
    pub subdivisions: i32,
    pub ierr: i32,
}
impl Integral {
    /// `message`: "OK" or what went wrong.
    pub fn message(&self) -> &'static str { message(self.ierr) }
}

/// R's text for an error code of QUADPACK.
pub fn message(ierr: i32) -> &'static str {
    match ierr {
        0 => "OK",
        1 => "maximum number of subdivisions reached",
        2 => "roundoff error was detected",
        3 => "extremely bad integrand behaviour",
        4 => "roundoff error is detected in the extrapolation table",
        5 => "the integral is probably divergent",
        _ => "the input is invalid",
    }
}

/// The ways `integrate()` stops with an error.
#[derive(Clone, Debug, PartialEq)]
pub enum IntegrateError {
    /// "invalid parameter values": fewer than one subdivision, or both tolerances too small.
    InvalidParameters,
    /// "a limit is NA or NaN".
    LimitNa,
    /// "non-finite function value".
    NonFinite,
    /// The integrand itself stopped, with its message.
    Function(String),
    /// QUADPACK's error code (6 always; 1 to 5 when `stop.on.error`), with what was computed.
    Quadpack(Integral),
}
impl std::fmt::Display for IntegrateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            IntegrateError::InvalidParameters => write!(f, "invalid parameter values"),
            IntegrateError::LimitNa => write!(f, "a limit is NA or NaN"),
            IntegrateError::NonFinite => write!(f, "non-finite function value"),
            IntegrateError::Function(m) => write!(f, "{m}"),
            IntegrateError::Quadpack(r) => write!(f, "{}", r.message()),
        }
    }
}

const EPMACH: f64 = f64::EPSILON;
const UFLOW: f64 = f64::MIN_POSITIVE;
const OFLOW: f64 = f64::MAX;

/// R's fmax2 and fmin2 (a NaN gives the sum).
fn fmax2(x: f64, y: f64) -> f64 { if x.is_nan() || y.is_nan() { x + y } else if x < y { y } else { x } }
fn fmin2(x: f64, y: f64) -> f64 { if x.is_nan() || y.is_nan() { x + y } else if x < y { x } else { y } }

type Stop = IntegrateError;

/// The integrand on a vector, as `Rintfn` calls it: the values replace the points, and one
/// that is not finite is an error.
fn call<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, vec: &mut [f64]) -> Result<(), Stop> {
    let x = vec.to_vec();
    f(&x, vec).map_err(Stop::Function)?;
    if vec.iter().any(|v| !v.is_finite()) { return Err(Stop::NonFinite); }
    Ok(())
}

/// `integrate(f, lower, upper, subdivisions = , rel.tol = , abs.tol = , stop.on.error = )`.
/// `f(x, y)` writes the integrand at the points `x` into `y`, or returns the message it stops
/// with. R's defaults are 100 subdivisions, `rel.tol = .Machine$double.eps^0.25`
/// ([`REL_TOL`]) and `abs.tol = rel.tol`.
pub fn integrate<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(mut f: F, lower: f64, upper: f64, subdivisions: i32, rel_tol: f64, abs_tol: f64, stop_on_error: bool) -> Result<Integral, IntegrateError> {
    let limit = subdivisions;
    // max(50 * .Machine$double.eps, 0.5e-28)
    if limit < 1 || (abs_tol <= 0. && rel_tol < 50. * EPMACH) { return Err(Stop::InvalidParameters); }
    let r = if lower.is_finite() && upper.is_finite() {
        dqagse(&mut f, lower, upper, abs_tol, rel_tol, limit)?
    } else {
        if lower.is_nan() || upper.is_nan() { return Err(Stop::LimitNa); }
        let (inf, bound) = if lower.is_finite() { (1, lower) } else if upper.is_finite() { (-1, upper) } else { (2, 0.0) };
        dqagie(&mut f, bound, inf, abs_tol, rel_tol, limit)?
    };
    if r.ierr == 6 || (r.ierr > 0 && stop_on_error) { return Err(Stop::Quadpack(r)); }
    Ok(r)
}

/// `.Machine$double.eps^0.25`, the default `rel.tol` (and `abs.tol`).
pub const REL_TOL: f64 = 0.0001220703125;

struct Rule { result: f64, abserr: f64, resabs: f64, resasc: f64 }

fn dqk21<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, a: f64, b: f64) -> Result<Rule, Stop> {
    const WG: [f64; 5] = [0.066671344308688137593568809893332, 0.149451349150580593145776339657697, 0.219086362515982043995534934228163, 0.269266719309996355091226921569469, 0.295524224714752870173892994651338];
    const XGK: [f64; 11] = [
        0.995657163025808080735527280689003, 0.973906528517171720077964012084452, 0.930157491355708226001207180059508, 0.865063366688984510732096688423493,
        0.780817726586416897063717578345042, 0.679409568299024406234327365114874, 0.562757134668604683339000099272694, 0.433395394129247190799265943165784,
        0.294392862701460198131126603103866, 0.14887433898163121088482600112972, 0.,
    ];
    const WGK: [f64; 11] = [
        0.011694638867371874278064396062192, 0.03255816230796472747881897245939, 0.05475589657435199603138130024458, 0.07503967481091995276704314091619,
        0.093125454583697605535065465083366, 0.109387158802297641899210590325805, 0.123491976262065851077958109831074, 0.134709217311473325928054001771707,
        0.142775938577060080797094273138717, 0.147739104901338491374841515972068, 0.149445554002916905664936468389821,
    ];
    let (mut fv1, mut fv2, mut vec) = ([0.0f64; 10], [0.0f64; 10], [0.0f64; 21]);
    let centr = (a + b) * 0.5;
    let hlgth = (b - a) * 0.5;
    let dhlgth = hlgth.abs();
    let mut resg = 0.;
    vec[0] = centr;
    for j in 1..=5usize {
        let jtw = j << 1;
        let absc = hlgth * XGK[jtw - 1];
        vec[(j << 1) - 1] = centr - absc;
        vec[j * 2] = centr + absc;
    }
    for j in 1..=5usize {
        let jtwm1 = (j << 1) - 1;
        let absc = hlgth * XGK[jtwm1 - 1];
        vec[(j << 1) + 9] = centr - absc;
        vec[(j << 1) + 10] = centr + absc;
    }
    call(f, &mut vec)?;
    let fc = vec[0];
    let mut resk = WGK[10] * fc;
    let mut resabs = resk.abs();
    for j in 1..=5usize {
        let jtw = j << 1;
        let fval1 = vec[(j << 1) - 1];
        let fval2 = vec[j * 2];
        fv1[jtw - 1] = fval1;
        fv2[jtw - 1] = fval2;
        let fsum = fval1 + fval2;
        resg += WG[j - 1] * fsum;
        resk += WGK[jtw - 1] * fsum;
        resabs += WGK[jtw - 1] * (fval1.abs() + fval2.abs());
    }
    for j in 1..=5usize {
        let jtwm1 = (j << 1) - 1;
        let fval1 = vec[(j << 1) + 9];
        let fval2 = vec[(j << 1) + 10];
        fv1[jtwm1 - 1] = fval1;
        fv2[jtwm1 - 1] = fval2;
        let fsum = fval1 + fval2;
        resk += WGK[jtwm1 - 1] * fsum;
        resabs += WGK[jtwm1 - 1] * (fval1.abs() + fval2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK[10] * (fc - reskh).abs();
    for j in 1..=10usize {
        resasc += WGK[j - 1] * ((fv1[j - 1] - reskh).abs() + (fv2[j - 1] - reskh).abs());
    }
    let result = resk * hlgth;
    resabs *= dhlgth;
    resasc *= dhlgth;
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0. && abserr != 0. {
        abserr = resasc * fmin2(1., fast_libm::pow(abserr * 200. / resasc, 1.5));
    }
    if resabs > UFLOW / (EPMACH * 50.) {
        abserr = fmax2(EPMACH * 50. * resabs, abserr);
    }
    Ok(Rule { result, abserr, resabs, resasc })
}

fn dqk15i<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, boun: f64, inf: i32, a: f64, b: f64) -> Result<Rule, Stop> {
    const WG: [f64; 8] = [0., 0.129484966168869693270611432679082, 0., 0.27970539148927666790146777142378, 0., 0.381830050505118944950369775488975, 0., 0.417959183673469387755102040816327];
    const XGK: [f64; 8] = [
        0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
        0.58608723546769113029414483825873, 0.405845151377397166906606412076961, 0.207784955007898467600689403773245, 0.,
    ];
    const WGK: [f64; 8] = [
        0.02293532201052922496373200805897, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
        0.16900472663926790282658342659855, 0.190350578064785409913256402421014, 0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
    ];
    let (mut fv1, mut fv2, mut vec, mut vec2) = ([0.0f64; 7], [0.0f64; 7], [0.0f64; 15], [0.0f64; 15]);
    let dinf = inf.min(1) as f64;
    let centr = (a + b) * 0.5;
    let hlgth = (b - a) * 0.5;
    let tabsc1 = boun + dinf * (1. - centr) / centr;
    vec[0] = tabsc1;
    if inf == 2 { vec2[0] = -tabsc1; }
    for j in 1..=7usize {
        let absc = hlgth * XGK[j - 1];
        let absc1 = centr - absc;
        let absc2 = centr + absc;
        let tabsc1 = boun + dinf * (1. - absc1) / absc1;
        let tabsc2 = boun + dinf * (1. - absc2) / absc2;
        vec[(j << 1) - 1] = tabsc1;
        vec[j * 2] = tabsc2;
        if inf == 2 {
            vec2[(j << 1) - 1] = -tabsc1;
            vec2[j * 2] = -tabsc2;
        }
    }
    call(f, &mut vec)?;
    if inf == 2 { call(f, &mut vec2)?; }
    let mut fval1 = vec[0];
    if inf == 2 { fval1 += vec2[0]; }
    let fc = fval1 / centr / centr;
    let mut resg = WG[7] * fc;
    let mut resk = WGK[7] * fc;
    let mut resabs = resk.abs();
    for j in 1..=7usize {
        let absc = hlgth * XGK[j - 1];
        let absc1 = centr - absc;
        let absc2 = centr + absc;
        let mut fval1 = vec[(j << 1) - 1];
        let mut fval2 = vec[j * 2];
        if inf == 2 {
            fval1 += vec2[(j << 1) - 1];
            fval2 += vec2[j * 2];
        }
        fval1 = fval1 / absc1 / absc1;
        fval2 = fval2 / absc2 / absc2;
        fv1[j - 1] = fval1;
        fv2[j - 1] = fval2;
        let fsum = fval1 + fval2;
        resg += WG[j - 1] * fsum;
        resk += WGK[j - 1] * fsum;
        resabs += WGK[j - 1] * (fval1.abs() + fval2.abs());
    }
    let reskh = resk * 0.5;
    let mut resasc = WGK[7] * (fc - reskh).abs();
    for j in 1..=7usize {
        resasc += WGK[j - 1] * ((fv1[j - 1] - reskh).abs() + (fv2[j - 1] - reskh).abs());
    }
    let result = resk * hlgth;
    resasc *= hlgth;
    resabs *= hlgth;
    let mut abserr = ((resk - resg) * hlgth).abs();
    if resasc != 0. && abserr != 0. {
        abserr = resasc * fmin2(1., fast_libm::pow(abserr * 200. / resasc, 1.5));
    }
    if resabs > UFLOW / (EPMACH * 50.) {
        abserr = fmax2(EPMACH * 50. * resabs, abserr);
    }
    Ok(Rule { result, abserr, resabs, resasc })
}

/// `rdqelg`: the epsilon algorithm. `epstab` is indexed from 1 (element 0 unused).
fn dqelg(n: &mut i32, epstab: &mut [f64; 53], result: &mut f64, abserr: &mut f64, res3la: &mut [f64; 4], nres: &mut i32) {
    *nres += 1;
    *abserr = OFLOW;
    *result = epstab[*n as usize];
    if *n >= 3 {
        let limexp = 50;
        epstab[*n as usize + 2] = epstab[*n as usize];
        let newelm = (*n - 1) / 2;
        epstab[*n as usize] = OFLOW;
        let num = *n;
        let mut k1 = *n as usize;
        let mut early = false;
        for i in 1..=newelm {
            let k2 = k1 - 1;
            let k3 = k1 - 2;
            let mut res = epstab[k1 + 2];
            let e0 = epstab[k3];
            let e1 = epstab[k2];
            let e2 = res;
            let e1abs = e1.abs();
            let delta2 = e2 - e1;
            let err2 = delta2.abs();
            let tol2 = fmax2(e2.abs(), e1abs) * EPMACH;
            let delta3 = e1 - e0;
            let err3 = delta3.abs();
            let tol3 = fmax2(e1abs, e0.abs()) * EPMACH;
            if err2 <= tol2 && err3 <= tol3 {
                *result = res;
                *abserr = err2 + err3;
                early = true;
                break;
            }
            let e3 = epstab[k1];
            epstab[k1] = e1;
            let delta1 = e1 - e3;
            let err1 = delta1.abs();
            let tol1 = fmax2(e1abs, e3.abs()) * EPMACH;
            let mut ss = 0.;
            let mut go = false;
            if err1 > tol1 && err2 > tol2 && err3 > tol3 {
                ss = 1. / delta1 + 1. / delta2 - 1. / delta3;
                let epsinf = (ss * e1).abs();
                if epsinf > 1e-4 { go = true; }
            }
            if !go {
                *n = i + i - 1;
                break;
            }
            res = e1 + 1. / ss;
            epstab[k1] = res;
            k1 -= 2;
            let err_a = err2 + (res - e2).abs() + err3;
            if err_a <= *abserr {
                *abserr = err_a;
                *result = res;
            }
        }
        if !early {
            if *n == limexp { *n = (limexp / 2 << 1) - 1; }
            let mut ib = if num / 2 << 1 == num { 2usize } else { 1 };
            let ie = newelm + 1;
            for _ in 1..=ie {
                let ib2 = ib + 2;
                epstab[ib] = epstab[ib2];
                ib = ib2;
            }
            if num != *n {
                let mut indx = (num - *n + 1) as usize;
                for i in 1..=*n as usize {
                    epstab[i] = epstab[indx];
                    indx += 1;
                }
            }
            if *nres >= 4 {
                *abserr = (*result - res3la[3]).abs() + (*result - res3la[2]).abs() + (*result - res3la[1]).abs();
                res3la[1] = res3la[2];
                res3la[2] = res3la[3];
                res3la[3] = *result;
            } else {
                res3la[*nres as usize] = *result;
                *abserr = OFLOW;
            }
        }
    }
    *abserr = fmax2(*abserr, EPMACH * 5. * result.abs());
}

/// `rdqpsrt`: keeps the order of the error estimates. `elist` and `iord` are indexed from 1.
fn dqpsrt(limit: i32, last: i32, maxerr: &mut usize, ermax: &mut f64, elist: &[f64], iord: &mut [usize], nrmax: &mut usize) {
    'sort: {
        if last <= 2 {
            iord[1] = 1;
            iord[2] = 2;
            break 'sort;
        }
        let errmax = elist[*maxerr];
        if *nrmax > 1 {
            let ido = *nrmax - 1;
            for _ in 1..=ido {
                let isucc = iord[*nrmax - 1];
                if errmax <= elist[isucc] { break; }
                iord[*nrmax] = isucc;
                *nrmax -= 1;
            }
        }
        let jupbn = if last > limit / 2 + 2 { limit + 3 - last } else { last } as usize;
        let errmin = elist[last as usize];
        let jbnd = jupbn - 1;
        let mut i = *nrmax + 1;
        while i <= jbnd {
            let isucc = iord[i];
            if errmax >= elist[isucc] {
                iord[i - 1] = *maxerr;
                let (mut j, mut k) = (i, jbnd);
                while j <= jbnd {
                    let isucc = iord[k];
                    if errmin < elist[isucc] {
                        iord[k + 1] = last as usize;
                        break 'sort;
                    }
                    iord[k + 1] = isucc;
                    j += 1;
                    k -= 1;
                }
                iord[i] = last as usize;
                break 'sort;
            }
            iord[i - 1] = isucc;
            i += 1;
        }
        iord[jbnd] = *maxerr;
        iord[jupbn] = last as usize;
    }
    *maxerr = iord[*nrmax];
    *ermax = elist[*maxerr];
}

/// `rdqagse` (finite range, `infinite == None`) and `rdqagie` (`Some((bound, inf))`): the two
/// differ in the rule, in the first interval and in a few lines, marked below.
fn dqag<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, a: f64, b: f64, infinite: Option<(f64, i32)>, epsabs: f64, epsrel: f64, limit: i32) -> Result<Integral, Stop> {
    let lim = limit as usize;
    let (mut alist, mut blist, mut rlist, mut elist, mut iord) = (vec![0.0f64; lim + 2], vec![0.0f64; lim + 2], vec![0.0f64; lim + 2], vec![0.0f64; lim + 2], vec![0usize; lim + 4]);
    let rule = |f: &mut F, a: f64, b: f64| -> Result<Rule, Stop> {
        match infinite { None => dqk21(f, a, b), Some((boun, inf)) => dqk15i(f, boun, inf, a, b) }
    };
    let done = |result: f64, abserr: f64, last: i32, mut ier: i32| -> Integral {
        if infinite.is_some() && ier > 2 { ier -= 1; }
        Integral { value: result, abs_error: abserr, subdivisions: last, ierr: ier }
    };
    let mut ier = 0;
    alist[1] = a;
    blist[1] = b;
    if epsabs <= 0. && epsrel < fmax2(EPMACH * 50., 5e-29) {
        return Ok(Integral { value: 0., abs_error: 0., subdivisions: 0, ierr: 6 });
    }
    let mut ierro = 0;
    let first = rule(f, a, b)?;
    let (mut result, mut abserr, defabs, resabs) = (first.result, first.abserr, first.resabs, first.resasc);
    // the rules return (resabs, resasc); the callers name them (defabs, resabs)
    let dres = result.abs();
    let mut errbnd = fmax2(epsabs, epsrel * dres);
    let mut last = 1i32;
    rlist[1] = result;
    elist[1] = abserr;
    iord[1] = 1;
    if abserr <= EPMACH * 100. * defabs && abserr > errbnd { ier = 2; }
    if limit == 1 { ier = 1; }
    if ier != 0 || (abserr <= errbnd && abserr != resabs) || abserr == 0. {
        return Ok(done(result, abserr, last, ier));
    }
    let mut rlist2 = [0.0f64; 53];
    let mut res3la = [0.0f64; 4];
    rlist2[1] = result;
    let mut errmax = abserr;
    let mut maxerr = 1usize;
    let mut area = result;
    let mut errsum = abserr;
    abserr = OFLOW;
    let mut nrmax = 1usize;
    let mut nres = 0i32;
    let mut numrl2 = 2i32;
    let mut ktmin = 0;
    let mut extrap = false;
    let mut noext = false;
    let (mut iroff1, mut iroff2, mut iroff3) = (0, 0, 0);
    let ksgn = if dres >= (1. - EPMACH * 50.) * defabs { 1 } else { -1 };
    let (mut small, mut erlarg, mut ertest, mut correc) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut sum_all = false; // goto L115
    last = 2;
    while last <= limit {
        let l = last as usize;
        let a1 = alist[maxerr];
        let b1 = (alist[maxerr] + blist[maxerr]) * 0.5;
        let a2 = b1;
        let b2 = blist[maxerr];
        let erlast = errmax;
        let r1 = rule(f, a1, b1)?;
        let r2 = rule(f, a2, b2)?;
        let (area1, error1, defab1) = (r1.result, r1.abserr, r1.resasc);
        let (area2, error2, defab2) = (r2.result, r2.abserr, r2.resasc);
        let area12 = area1 + area2;
        let erro12 = error1 + error2;
        errsum = errsum + erro12 - errmax;
        area = area + area12 - rlist[maxerr];
        if !(defab1 == error1 || defab2 == error2) {
            if (rlist[maxerr] - area12).abs() <= area12.abs() * 1e-5 && erro12 >= errmax * 0.99 {
                if extrap { iroff2 += 1 } else { iroff1 += 1 }
            }
            if last > 10 && erro12 > errmax { iroff3 += 1; }
        }
        rlist[maxerr] = area1;
        rlist[l] = area2;
        errbnd = fmax2(epsabs, epsrel * area.abs());
        if iroff1 + iroff2 >= 10 || iroff3 >= 20 { ier = 2; }
        if iroff2 >= 5 { ierro = 3; }
        if last == limit { ier = 1; }
        if fmax2(a1.abs(), b2.abs()) <= (EPMACH * 100. + 1.) * (a2.abs() + UFLOW * 1e3) { ier = 4; }
        if error2 > error1 {
            alist[maxerr] = a2;
            alist[l] = a1;
            blist[l] = b1;
            rlist[maxerr] = area2;
            rlist[l] = area1;
            elist[maxerr] = error2;
            elist[l] = error1;
        } else {
            alist[l] = a2;
            blist[maxerr] = b1;
            blist[l] = b2;
            elist[maxerr] = error1;
            elist[l] = error2;
        }
        dqpsrt(limit, last, &mut maxerr, &mut errmax, &elist, &mut iord, &mut nrmax);
        if errsum <= errbnd { sum_all = true; break; }
        if ier != 0 { break; }
        if last == 2 {
            small = if infinite.is_some() { 0.375 } else { (b - a).abs() * 0.375 };
            erlarg = errsum;
            ertest = errbnd;
            rlist2[2] = area;
            last += 1;
            continue;
        }
        if noext { last += 1; continue; }
        erlarg -= erlast;
        if (b1 - a1).abs() > small { erlarg += erro12; }
        if !extrap {
            if (blist[maxerr] - alist[maxerr]).abs() > small { last += 1; continue; }
            extrap = true;
            nrmax = 2;
        }
        let mut skip = false; // goto L90
        if ierro != 3 && erlarg > ertest {
            let id = nrmax as i32;
            let mut jupbnd = last;
            if last > limit / 2 + 2 { jupbnd = limit + 3 - last; }
            let mut k = id;
            while k <= jupbnd {
                maxerr = iord[nrmax];
                errmax = elist[maxerr];
                if (blist[maxerr] - alist[maxerr]).abs() > small { skip = true; break; }
                nrmax += 1;
                k += 1;
            }
        }
        if skip { last += 1; continue; }
        numrl2 += 1;
        rlist2[numrl2 as usize] = area;
        let (mut reseps, mut abseps) = (0., 0.);
        dqelg(&mut numrl2, &mut rlist2, &mut reseps, &mut abseps, &mut res3la, &mut nres);
        ktmin += 1;
        if ktmin > 5 && abserr < errsum * 0.001 { ier = 5; }
        // rdqagse: `if (abseps < *abserr)`; rdqagie: `if (abseps >= *abserr) goto L70;`
        if if infinite.is_some() { !(abseps >= abserr) } else { abseps < abserr } {
            ktmin = 0;
            abserr = abseps;
            result = reseps;
            correc = erlarg;
            ertest = fmax2(epsabs, epsrel * reseps.abs());
            if abserr <= ertest { break; }
        }
        if numrl2 == 1 { noext = true; }
        if ier == 5 { break; }
        maxerr = iord[1];
        errmax = elist[maxerr];
        nrmax = 1;
        extrap = false;
        small *= 0.5;
        erlarg = errsum;
        last += 1;
    }
    // a loop that ran to its end leaves last == limit + 1, as the C loop does
    'end: {
        if !sum_all {
            if abserr == OFLOW { sum_all = true; break 'end; }
            if ier + ierro != 0 {
                if ierro == 3 { abserr += correc; }
                if ier == 0 { ier = 3; }
                if result == 0. || area == 0. {
                    if abserr > errsum { sum_all = true; break 'end; }
                    if area == 0. { break 'end; }
                } else if abserr / result.abs() > errsum / area.abs() {
                    sum_all = true;
                    break 'end;
                }
            }
            if !(ksgn == -1 && fmax2(result.abs(), area.abs()) <= defabs * 0.01) && (0.01 > result / area || result / area > 100. || errsum > area.abs()) {
                // rdqagse sets 5 here and rdqagie 6, which its last lines lower to 5
                ier = if infinite.is_some() { 6 } else { 5 };
            }
        }
    }
    if sum_all {
        result = 0.;
        for k in 1..=(last as usize).min(lim + 1) { result += rlist[k]; }
        abserr = errsum;
    }
    Ok(done(result, abserr, last, ier))
}

fn dqagse<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, a: f64, b: f64, epsabs: f64, epsrel: f64, limit: i32) -> Result<Integral, Stop> {
    dqag(f, a, b, None, epsabs, epsrel, limit)
}

fn dqagie<F: FnMut(&[f64], &mut [f64]) -> Result<(), String>>(f: &mut F, bound: f64, inf: i32, epsabs: f64, epsrel: f64, limit: i32) -> Result<Integral, Stop> {
    let boun = if inf == 2 { 0. } else { bound };
    dqag(f, 0., 1., Some((boun, inf)), epsabs, epsrel, limit)
}
