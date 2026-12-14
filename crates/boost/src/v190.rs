// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Boost 1.90 (boost/math/distributions/beta.hpp and cauchy.hpp, special_functions/beta.hpp)
//! as BH 1.90.0-1 holds it, compiled by R on x86-64 against glibc 2.31.
//!
//! * [`beta_pdf`] and [`BetaDistribution`]: `pdf(beta_distribution<>(a, b), x)`. Boost evaluates a `double` density in
//!   `long double` (`ibeta_derivative` with the Lanczos approximation `lanczos17m64`, through
//!   glibc's `expl`, `expm1l`, `logl`, `log1pl` and `powl`) and rounds the result to double.
//!   Those functions rest on x87 instructions whose last bit depends on the processor
//!   ([`fast_libm::v231::x87`]): this port gives the result of correctly rounded instructions,
//!   and the key holds what processors gave; the densities where the two differ are listed
//!   with both values in `validation/boost/beta_pdf_<processor>_known_differences.tsv`.
//!   [`native`] (since 0.20.0) gives the density of the processor the program runs on.
//! * [`cauchy_cdf`]: `cdf(cauchy_distribution<>(location, scale), x)` and its complement:
//!   `atan2(1, ∓(x - location)/scale) / π` in double with glibc 2.31's `atan2`; every bit.
//!
//! An error is Boost's exception (default policy: domain errors and overflow throw), returned
//! as `Err` with the text of its `what()`: `"Error in function <function>: <message>"`, the
//! value in the message as `%.17g` for a double and `%.21Lg` for a `long double`.
use fast_base::f80::F80;
use fast_libm::v231::x87;

/// glibc's `long double` functions the density calls: on correctly rounded x87 instructions
/// ([`Released`], `fast_libm::v231::x87`) or on the processor's ([`native`]).
trait LongDouble {
    fn expl(x: F80) -> F80;
    fn expm1l(x: F80) -> F80;
    fn logl(x: F80) -> F80;
    fn log1pl(x: F80) -> F80;
    fn powl(x: F80, y: F80) -> F80;
}
/// The functions of `fast_libm::v231::x87`.
struct Released;
impl LongDouble for Released {
    fn expl(x: F80) -> F80 { x87::expl(x) }
    fn expm1l(x: F80) -> F80 { x87::expm1l(x) }
    fn logl(x: F80) -> F80 { x87::logl(x) }
    fn log1pl(x: F80) -> F80 { x87::log1pl(x) }
    fn powl(x: F80, y: F80) -> F80 { x87::powl(x, y) }
}

fn ld(x: f64) -> F80 { F80::from_f64(x) }
fn one() -> F80 { ld(1.0) }
fn abs(v: F80) -> F80 { if v.to_x87().1 >> 15 == 1 { v.neg() } else { v } }
fn min(p: F80, q: F80) -> F80 { if q.lt(p) { q } else { p } }
fn max(p: F80, q: F80) -> F80 { if p.lt(q) { q } else { p } }
fn is_inf80(v: F80) -> bool { let (m, se) = v.to_x87(); se & 0x7fff == 0x7fff && m << 1 == 0 }

// ---------------------------------------------------------------------------------------------
// the text of an error

/// `%.{prec}g` of `man * 2^e2` (`man` > 0) as glibc's printf writes it: from the exact decimal
/// expansion, rounded to nearest with ties to even.
fn g_format(neg: bool, man: u64, e2: i32, prec: usize) -> String {
    const BASE: u64 = 1_000_000_000;
    let mut limbs: Vec<u64> = Vec::new(); // base 10^9, least significant first
    let mut m = man;
    while m > 0 { limbs.push(m % BASE); m /= BASE; }
    let mul = |limbs: &mut Vec<u64>, f: u64| {
        let mut carry = 0u64;
        for l in limbs.iter_mut() { let t = *l * f + carry; *l = t % BASE; carry = t / BASE; }
        while carry > 0 { limbs.push(carry % BASE); carry /= BASE; }
    };
    let p10: i64 = if e2 >= 0 {
        for _ in 0..e2 / 29 { mul(&mut limbs, 1 << 29); }
        mul(&mut limbs, 1 << (e2 % 29));
        0
    } else {
        let k = -e2;
        for _ in 0..k / 13 { mul(&mut limbs, 1_220_703_125); } // 5^13
        mul(&mut limbs, 5u64.pow((k % 13) as u32));
        e2 as i64
    };
    let mut digits = limbs.last().expect("a non-zero value").to_string();
    for l in limbs.iter().rev().skip(1) { digits.push_str(&format!("{l:09}")); }
    let mut d: Vec<u8> = digits.into_bytes();
    let mut x10 = d.len() as i64 - 1 + p10; // the decimal exponent of the first digit
    if d.len() > prec {
        let rest = d.split_off(prec);
        let more = rest[1..].iter().any(|&c| c != b'0');
        let up = rest[0] > b'5' || (rest[0] == b'5' && (more || (d[prec - 1] - b'0') % 2 == 1));
        if up {
            let mut i = prec;
            loop {
                if i == 0 { d.insert(0, b'1'); d.pop(); x10 += 1; break; }
                i -= 1;
                if d[i] == b'9' { d[i] = b'0'; } else { d[i] += 1; break; }
            }
        }
    }
    while d.len() < prec { d.push(b'0'); }
    let strip = |s: String| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    };
    let ds = String::from_utf8(d).expect("digits");
    let body = if x10 < -4 || x10 >= prec as i64 {
        let mant = strip(format!("{}.{}", &ds[..1], &ds[1..]));
        format!("{mant}e{}{:02}", if x10 < 0 { '-' } else { '+' }, x10.abs())
    } else if x10 >= 0 {
        let k = x10 as usize + 1;
        strip(format!("{}.{}", &ds[..k], &ds[k..]))
    } else {
        strip(format!("0.{}{}", "0".repeat((-x10 - 1) as usize), ds))
    };
    if neg { format!("-{body}") } else { body }
}

/// A double as Boost writes it into a message (`%.17g`).
fn show(x: f64) -> String {
    if x.is_nan() { return if x.is_sign_negative() { "-nan".into() } else { "nan".into() }; }
    if x.is_infinite() { return if x < 0.0 { "-inf".into() } else { "inf".into() }; }
    if x == 0.0 { return if x.is_sign_negative() { "-0".into() } else { "0".into() }; }
    let b = x.to_bits();
    let (e, m) = (((b >> 52) & 0x7ff) as i32, b & 0x000f_ffff_ffff_ffff);
    if e == 0 { g_format(x < 0.0, m, -1074, 17) } else { g_format(x < 0.0, m | 1 << 52, e - 1075, 17) }
}

/// A `long double` as Boost writes it into a message (`%.21Lg`).
fn show80(x: F80) -> String {
    let (m, se) = x.to_x87();
    let neg = se >> 15 == 1;
    let s = |t: &str| if neg { format!("-{t}") } else { t.to_string() };
    if x.is_nan() { return s("nan"); }
    if is_inf80(x) { return s("inf"); }
    if x.is_zero() { return s("0"); }
    let e = (se & 0x7fff) as i32;
    g_format(neg, m, if e == 0 { 1 - 16383 - 63 } else { e - 16383 - 63 }, 21)
}

fn error(function: &str, message: &str) -> String { format!("Error in function {function}: {message}") }

// ---------------------------------------------------------------------------------------------
// boost::math functions on long double with the default policy

/// `tools::log_max_value<long double>()` and `log_min_value`.
fn log_max() -> F80 { ld(11356.0) }
fn log_min() -> F80 { ld(-11355.0) }
/// `tools::max_value<long double>()`, LDBL_MAX.
fn max_value() -> F80 { F80::from_x87(0xffff_ffff_ffff_ffff, 0x7ffe) }

/// `boost::math::log1p(long double, pol)`: glibc's `log1pl` after Boost's checks.
fn log1p<L: LongDouble>(x: F80) -> Result<F80, String> {
    let f = "log1p<long double>(long double)";
    if x.lt(ld(-1.0)) { return Err(error(f, &format!("log1p(x) requires x > -1, but got x = {}.", show80(x)))); }
    if x.partial_cmp(ld(-1.0)) == Some(std::cmp::Ordering::Equal) { return Err(error(f, "Overflow Error")); }
    Ok(L::log1pl(x))
}

/// `boost::math::expm1(long double, pol)`: glibc's `expm1l` after Boost's checks.
fn expm1<L: LongDouble>(x: F80) -> Result<F80, String> {
    let f = "boost::math::expm1<long double>(long double)";
    if x.is_nan() { return Err(error(f, &format!("expm1 requires a finite argument, but got {}", show80(x)))); }
    if x.ge(log_max()) { return Err(error(f, "Overflow Error")); }
    Ok(L::expm1l(x))
}

/// `lanczos17m64::lanczos_sum_expG_scaled(z)` in `long double`, with Boost's evaluation of a
/// rational function of 17 terms (tools/detail/rational_horner3_17.hpp).
fn lanczos_sum_expg_scaled(z: F80) -> F80 {
    const NUM: [(u64, u16); 17] = [
        (0x9e15fbed45ede984, 0x4028), (0xd0f9d805747a5fee, 0x4028), (0x8173af4e8e742875, 0x4028), (0xc785a76ed6f4ccae, 0x4026),
        (0xd6191018d2ff0cfa, 0x4024), (0xa999240278bcdbe8, 0x4022), (0xcd2f865095249413, 0x401f), (0xc15e7a5090219a73, 0x401c),
        (0x8f758b7ee49fc936, 0x4019), (0xa820fad59e6b3bd9, 0x4015), (0x9b1d312dd281f2ae, 0x4011), (0xdef11e9db309e81c, 0x400c),
        (0xf4ae51d2b144eedd, 0x4007), (0xc63b0970dc76f59b, 0x4002), (0xdf9a7b59d430d26e, 0x3ffc), (0x9ce073e97c8bc123, 0x3ff6),
        (0xce4866c2602e2a3d, 0x3fee),
    ];
    const DENOM: [u64; 17] = [0, 1307674368000, 4339163001600, 6165817614720, 5056995703824, 2706813345600, 1009672107080, 272803210680,
        54631129553, 8207628000, 928095740, 78558480, 4899622, 218400, 6580, 120, 1];
    let a: Vec<F80> = NUM.iter().map(|&(m, e)| F80::from_x87(m, e)).collect();
    let b: Vec<F80> = DENOM.iter().map(|&d| F80::from_u64(d)).collect();
    let one = one();
    if z.le(one) {
        let x2 = z.mul(z);
        let mut t = [a[16].mul(x2).add(a[14]), a[15].mul(x2).add(a[13]), b[16].mul(x2).add(b[14]), b[15].mul(x2).add(b[13])];
        for (ka, kb) in [(12usize, 11usize), (10, 9), (8, 7), (6, 5), (4, 3), (2, 1)] {
            for v in t.iter_mut() { *v = v.mul(x2); }
            t[0] = t[0].add(a[ka]); t[1] = t[1].add(a[kb]); t[2] = t[2].add(b[ka]); t[3] = t[3].add(b[kb]);
        }
        t[0] = t[0].mul(x2).add(a[0]);
        t[2] = t[2].mul(x2).add(b[0]);
        t[1] = t[1].mul(z);
        t[3] = t[3].mul(z);
        t[0].add(t[1]).div(t[2].add(t[3]))
    } else {
        let zi = one.div(z);
        let z2 = one.div(z.mul(z));
        let mut t = [a[0].mul(z2).add(a[2]), a[1].mul(z2).add(a[3]), b[0].mul(z2).add(b[2]), b[1].mul(z2).add(b[3])];
        for (ka, kb) in [(4usize, 5usize), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15)] {
            for v in t.iter_mut() { *v = v.mul(z2); }
            t[0] = t[0].add(a[ka]); t[1] = t[1].add(a[kb]); t[2] = t[2].add(b[ka]); t[3] = t[3].add(b[kb]);
        }
        t[0] = t[0].mul(z2).add(a[16]);
        t[2] = t[2].mul(z2).add(b[16]);
        t[1] = t[1].mul(zi);
        t[3] = t[3].mul(zi);
        t[0].add(t[1]).div(t[2].add(t[3]))
    }
}

/// `ibeta_power_terms(a, b, x, y, lanczos17m64(), normalised = true, pol, prefix, function)`
/// of special_functions/beta.hpp, in `long double`.
fn ibeta_power_terms<L: LongDouble>(a: F80, b: F80, x: F80, y: F80, prefix: F80, function: &str) -> Result<F80, String> {
    let overflow = || Err(error(function, "Overflow Error"));
    let c = a.add(b);
    // Lanczos::g() - 0.5f
    let gh = ld(12.2252227365970611572265625).sub(ld(0.5));
    let agh = a.add(gh);
    let bgh = b.add(gh);
    let cgh = c.add(gh);
    // tools::min_value<long double>(), LDBL_MIN
    let min_value = F80::from_x87(0x8000_0000_0000_0000, 0x0001);
    let mut result = if a.lt(min_value) || b.lt(min_value) {
        F80::ZERO
    } else {
        lanczos_sum_expg_scaled(c).div(lanczos_sum_expg_scaled(a).mul(lanczos_sum_expg_scaled(b)))
    };
    result = result.mul(prefix);
    // constants::e<long double>()
    let e = F80::from_x87(0xadf8_5458_a2bb_4a9b, 0x4000);
    result = result.mul(bgh.div(e).sqrt());
    result = result.mul(agh.div(cgh).sqrt());
    let mut l1 = x.mul(b).sub(y.mul(a)).sub(y.mul(gh)).div(agh);
    let mut l2 = y.mul(a).sub(x.mul(b)).sub(x.mul(gh)).div(bgh);
    if min(abs(l1), abs(l2)).lt(ld(0.2)) {
        if l1.mul(l2).gt(F80::ZERO) || min(a, b).lt(one()) {
            if abs(l1).lt(ld(0.1)) { result = result.mul(L::expl(a.mul(log1p::<L>(l1)?))); }
            else { result = result.mul(L::powl(x.mul(cgh).div(agh), a)); }
            if abs(l2).lt(ld(0.1)) { result = result.mul(L::expl(b.mul(log1p::<L>(l2)?))); }
            else { result = result.mul(L::powl(y.mul(cgh).div(bgh), b)); }
        } else if max(abs(l1), abs(l2)).lt(ld(0.5)) {
            let small_a = a.lt(b);
            let ratio = b.div(a);
            if (small_a && ratio.mul(l2).lt(ld(0.1))) || (!small_a && l1.div(ratio).gt(ld(0.1))) {
                let mut l3 = expm1::<L>(ratio.mul(log1p::<L>(l2)?))?;
                l3 = l1.add(l3).add(l3.mul(l1));
                l3 = a.mul(log1p::<L>(l3)?);
                result = result.mul(L::expl(l3));
            } else {
                let mut l3 = expm1::<L>(log1p::<L>(l1)?.div(ratio))?;
                l3 = l2.add(l3).add(l3.mul(l2));
                l3 = b.mul(log1p::<L>(l3)?);
                result = result.mul(L::expl(l3));
            }
        } else {
            let mut l = if abs(l1).lt(abs(l2)) {
                a.mul(log1p::<L>(l1)?).add(b.mul(L::logl(y.mul(cgh).div(bgh))))
            } else {
                b.mul(log1p::<L>(l2)?).add(a.mul(L::logl(x.mul(cgh).div(agh))))
            };
            if l.le(log_min()) || l.ge(log_max()) {
                l = l.add(L::logl(result));
                if l.ge(log_max()) { return overflow(); }
                result = L::expl(l);
            } else {
                result = result.mul(L::expl(l));
            }
        }
    } else {
        let b1 = x.mul(cgh).div(agh);
        let b2 = y.mul(cgh).div(bgh);
        l1 = a.mul(L::logl(b1));
        l2 = b.mul(L::logl(b2));
        if l1.ge(log_max()) || l1.le(log_min()) || l2.ge(log_max()) || l2.le(log_min()) {
            if a.lt(b) {
                let p1 = L::powl(b2, b.div(a));
                let l3 = if !b1.is_zero() && !p1.is_zero() { a.mul(L::logl(b1).add(L::logl(p1))) } else { max_value() };
                if l3.lt(log_max()) && l3.gt(log_min()) {
                    result = result.mul(L::powl(p1.mul(b1), a));
                } else {
                    // l2 += l1 + log(result)
                    l2 = l2.add(l1.add(L::logl(result)));
                    if l2.ge(log_max()) { return overflow(); }
                    result = L::expl(l2);
                }
            } else {
                let p1 = if b1.lt(one()) && b.lt(one()) && max_value().mul(b).lt(a) { F80::ZERO } else { L::powl(b1, a.div(b)) };
                let l3 = if !p1.is_zero() && !b2.is_zero() { L::logl(p1).add(L::logl(b2)).mul(b) } else { max_value() };
                if l3.lt(log_max()) && l3.gt(log_min()) {
                    result = result.mul(L::powl(p1.mul(b2), b));
                } else if !result.is_zero() {
                    l2 = l2.add(l1.add(L::logl(result)));
                    if l2.ge(log_max()) { return overflow(); }
                    result = L::expl(l2);
                }
            }
        } else {
            result = result.mul(L::powl(b1, a).mul(L::powl(b2, b)));
        }
    }
    Ok(result)
}

/// `checked_narrowing_cast<double>` of a `long double` with the default policy: an error above
/// DBL_MAX, otherwise the value rounded to double (underflow and denormals are not errors).
fn narrow(v: F80, function: &str) -> Result<f64, String> {
    if abs(v).gt(ld(f64::MAX)) { return Err(error(function, "numeric overflow")); }
    Ok(v.to_f64())
}

fn check_shapes(function: &str, a: f64, b: f64) -> Result<(), String> {
    if !a.is_finite() || a <= 0.0 { return Err(error(function, &format!("Alpha argument is {}, but must be > 0 !", show(a)))); }
    if !b.is_finite() || b <= 0.0 { return Err(error(function, &format!("Beta argument is {}, but must be > 0 !", show(b)))); }
    Ok(())
}

/// `1 / boost::math::beta(a, b)` where one shape is 1 (`other` is the other one): Boost's beta
/// returns `1 / other` there, in `long double`, rounded to double.
fn inv_beta_one(other: f64) -> Result<f64, String> {
    let beta = narrow(one().div(ld(other)), "boost::math::beta<double>(double,double)")?;
    Ok(1.0 / beta)
}

/// `boost::math::beta_distribution<>(a, b)`, for a program that makes the distribution once
/// and asks for many densities: [`BetaDistribution::new`] throws where Boost's constructor
/// throws (shapes that are not finite and positive), and [`BetaDistribution::pdf`] gives what
/// [`beta_pdf`] gives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BetaDistribution { a: f64, b: f64 }

impl BetaDistribution {
    /// The distribution, or the message of the exception of Boost's constructor.
    pub fn new(a: f64, b: f64) -> Result<BetaDistribution, String> {
        check_shapes("boost::math::beta_distribution<double>::beta_distribution", a, b)?;
        Ok(BetaDistribution { a, b })
    }

    /// `pdf(distribution, x)`.
    pub fn pdf(&self, x: f64) -> Result<f64, String> { density::<Released>(self.a, self.b, x) }
}

/// `boost::math::pdf(boost::math::beta_distribution<>(a, b), x)`: the density of the beta
/// distribution, or the message of the exception Boost throws (shapes that are not finite and
/// positive, x outside [0, 1], an infinite density at an end of the range).
pub fn beta_pdf(a: f64, b: f64, x: f64) -> Result<f64, String> {
    BetaDistribution::new(a, b)?.pdf(x)
}

/// The density for shapes the constructor accepted.
fn density<L: LongDouble>(a: f64, b: f64, x: f64) -> Result<f64, String> {
    let function = "boost::math::pdf(beta_distribution<double> const&, double)";
    if !x.is_finite() || x < 0.0 || x > 1.0 {
        return Err(error(function, &format!("x argument is {}, but must be >= 0 and <= 1 !", show(x))));
    }
    if x == 0.0 {
        return if a == 1.0 { inv_beta_one(b) } else if a < 1.0 { Err(error(function, "Overflow Error")) } else { Ok(0.0) };
    }
    if x == 1.0 {
        return if b == 1.0 { inv_beta_one(a) } else if b < 1.0 { Err(error(function, "Overflow Error")) } else { Ok(0.0) };
    }
    // ibeta_derivative(a, b, x) in long double
    let (al, bl, xl) = (ld(a), ld(b), ld(x));
    let y = one().sub(xl).mul(xl);
    let inv_y = one().div(y);
    let f1 = if !is_inf80(inv_y) && !y.is_zero() {
        ibeta_power_terms::<L>(al, bl, xl, one().sub(xl), inv_y, "ibeta_derivative<long double>(long double,long double,long double)")?
    } else if a > 1.0 {
        // not reached: (1 - x) x of a double x in (0, 1) is not zero
        F80::ZERO
    } else if a == 1.0 {
        return inv_beta_one(b);
    } else {
        return Err(error("ibeta_derivative<long double>(long double,long double,long double)", "Overflow Error"));
    };
    narrow(f1, "boost::math::ibeta_derivative<double>(double,double,double)")
}

/// `boost::math::cdf(boost::math::cauchy_distribution<>(location, scale), x)`, or with
/// `complement` `cdf(complement(..., x))`; or the message of the exception Boost throws (a
/// location that is not finite, a scale that is not finite and positive, a NaN x).
pub fn cauchy_cdf(x: f64, location: f64, scale: f64, complement: bool) -> Result<f64, String> {
    let ctor = "boost::math::cauchy_distribution<double>::cauchy_distribution";
    if !location.is_finite() { return Err(error(ctor, &format!("Location parameter is {}, but must be finite!", show(location)))); }
    if scale <= 0.0 || !scale.is_finite() { return Err(error(ctor, &format!("Scale parameter is {}, but must be > 0 !", show(scale)))); }
    if x == f64::INFINITY { return Ok(if complement { 0.0 } else { 1.0 }); }
    if x == f64::NEG_INFINITY { return Ok(if complement { 1.0 } else { 0.0 }); }
    if !x.is_finite() {
        return Err(error("boost::math::cdf(cauchy<double>&, double)", &format!("Random variate x is {}, but must be finite!", show(x))));
    }
    let s = if complement { 1.0 } else { -1.0 };
    let x_std = s * (x - location) / scale;
    Ok(fast_libm::v231::atan2(1.0, x_std) / std::f64::consts::PI)
}

/// The beta density on the processor's own x87 instructions (`fast_libm::v231::x87::native`):
/// on x86-64 each density is the one Boost gives on the processor the program runs on; on other
/// targets it is the density of the module above. [`cauchy_cdf`] uses no `long double`
/// function and is the module's own.
pub mod native {
    pub use super::cauchy_cdf;
    use super::{check_shapes, density, LongDouble, F80};
    use fast_libm::v231::x87::native as n;

    struct Native;
    impl LongDouble for Native {
        fn expl(x: F80) -> F80 { n::expl(x) }
        fn expm1l(x: F80) -> F80 { n::expm1l(x) }
        fn logl(x: F80) -> F80 { n::logl(x) }
        fn log1pl(x: F80) -> F80 { n::log1pl(x) }
        fn powl(x: F80, y: F80) -> F80 { n::powl(x, y) }
    }

    /// `boost::math::beta_distribution<>(a, b)`, as [`super::BetaDistribution`], with the
    /// densities of this processor.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct BetaDistribution { a: f64, b: f64 }

    impl BetaDistribution {
        /// The distribution, or the message of the exception of Boost's constructor.
        pub fn new(a: f64, b: f64) -> Result<BetaDistribution, String> {
            check_shapes("boost::math::beta_distribution<double>::beta_distribution", a, b)?;
            Ok(BetaDistribution { a, b })
        }

        /// `pdf(distribution, x)`.
        pub fn pdf(&self, x: f64) -> Result<f64, String> { density::<Native>(self.a, self.b, x) }
    }

    /// `boost::math::pdf(boost::math::beta_distribution<>(a, b), x)` on this processor.
    pub fn beta_pdf(a: f64, b: f64, x: f64) -> Result<f64, String> {
        BetaDistribution::new(a, b)?.pdf(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn printf_g() {
        for (x, s) in [(1.0, "1"), (-1.0, "-1"), (0.1, "0.10000000000000001"), (1e300, "1.0000000000000001e+300"), (2.5e-5, "2.5000000000000001e-05"),
                       (1.0000000000000002, "1.0000000000000002"), (123456.0, "123456"), (1e17, "1e+17"), (1e16, "10000000000000000"),
                       (5e-324, "4.9406564584124654e-324"), (0.0001, "0.0001"), (f64::MAX, "1.7976931348623157e+308")] {
            assert_eq!(show(x), s, "{x:e}");
        }
        assert_eq!(show80(F80::from_x87(0x8000_0000_0000_0000, 0xbfff)), "-1");
        assert_eq!(show80(ld(0.1)), "0.100000000000000005551");
        assert_eq!(show80(F80::from_x87(0xffff_ffff_ffff_ffff, 0x7ffe)), "1.18973149535723176502e+4932");
    }
}
