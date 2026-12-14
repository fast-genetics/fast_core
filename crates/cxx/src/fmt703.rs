// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Numbers as fmt 7.0.3 writes them (the fmt that spdlog 1.8.1 bundles, as PWCoCo's log
//! messages use it): `{}` of a double, of an integer, `{:.Nf}` and `{:.Ne}`.
//!
//! * `{}` of a double ([`shortest`]): fmt's Grisu for the shortest digits that read back as
//!   the same double, with its fallback (Steele and White's (FPP)^2 on fmt's own big integers)
//!   where Grisu cannot decide, ported operation by operation. These are not always the digits of
//!   other shortest algorithms: where two are equally near, Grisu's `round_weed` may keep the
//!   lower (`0.0006227493286132812`, not `...813`), and the fallback scales a power of two of 2^52
//!   or more by one bit too few, so that 2^81 is written `4.835703278458517e+24`, the digits of 2^82 (a bug of fmt 7.0.3, in the
//!   key). Written in fixed notation when the decimal exponent of the first digit is
//!   in [-4, 16), with ".0" after a whole number (`1.0`, `100.0`), else as `1.5e+16`, `1e-05`
//!   (at least two digits of exponent). `-0.0`, `nan`, `-nan` (a NaN with the sign bit), `inf`,
//!   `-inf`.
//! * `{:.Nf}` ([`fixed`]) and `{:.Ne}` ([`exp`]) follow fmt's own code (Grisu with a precision,
//!   `snprintf` where it cannot settle the last digit): C's `%.Nf` and `%.Ne`, rounded to nearest
//!   with ties to even, except that `{:.Nf}` of a number with 18 or more digits before the point
//!   has digits after about the 17th that fmt 7.0.3 makes up (its error bound wraps around).
//! * `{}` of an integer ([`int`]) is its decimal digits with a minus sign.
use std::fmt::Write;

fn special(x: f64) -> Option<String> {
    if x.is_nan() {
        return Some(if x.is_sign_negative() { "-nan" } else { "nan" }.to_string());
    }
    if x.is_infinite() {
        return Some(if x < 0.0 { "-inf" } else { "inf" }.to_string());
    }
    None
}

/// `fmt::format("{}", x)` for a double.
pub fn shortest(x: f64) -> String {
    if let Some(s) = special(x) {
        return s;
    }
    let mut out = String::new();
    if x.is_sign_negative() {
        out.push('-');
    }
    let a = x.abs();
    if a == 0.0 {
        out.push_str("0.0");
        return out;
    }
    // fmt's digits and the exponent of the first
    let (digits, exp) = format_float_shortest(a);
    let nd = digits.len() as i32;
    let e10 = exp + nd - 1;
    if !(-4..16).contains(&e10) {
        out.push(digits[0] as char);
        if nd > 1 {
            out.push('.');
            out.push_str(std::str::from_utf8(&digits[1..]).unwrap());
        }
        out.push('e');
        out.push(if e10 < 0 { '-' } else { '+' });
        let _ = write!(out, "{:02}", e10.unsigned_abs());
        return out;
    }
    let full = e10 + 1; // digits before the point
    if nd <= full {
        out.push_str(std::str::from_utf8(&digits).unwrap());
        for _ in 0..(full - nd) {
            out.push('0');
        }
        out.push_str(".0");
    } else if full > 0 {
        out.push_str(std::str::from_utf8(&digits[..full as usize]).unwrap());
        out.push('.');
        out.push_str(std::str::from_utf8(&digits[full as usize..]).unwrap());
    } else {
        out.push_str("0.");
        for _ in 0..(-full) {
            out.push('0');
        }
        out.push_str(std::str::from_utf8(&digits).unwrap());
    }
    out
}

/// `fmt::format("{:.<prec>f}", x)` (`prec` from 1 to 17): C's `%.<prec>f` up to about 17
/// significant digits; beyond, fmt's digits (see below).
pub fn fixed(x: f64, prec: usize) -> String {
    assert!((1..=17).contains(&prec));
    with_precision(x, prec, true)
}

/// `fmt::format("{:.<prec>e}", x)` (`prec` from 1 to 16): C's `%.<prec>e` (`1.23e+04`,
/// `1.23e-310`).
pub fn exp(x: f64, prec: usize) -> String {
    assert!((1..=16).contains(&prec));
    with_precision(x, prec, false)
}

/// `fmt::format("{}", v)` for an integer of any width.
pub fn int(v: i128) -> String { v.to_string() }

// ---- fmt 7.0.3's Grisu with a precision (format-inl.h: fp, normalize, multiply,
// get_cached_power, grisu_gen_digits, fixed_handler, get_round_direction, format_float), for
// `{:.Nf}` and `{:.Ne}`. Its error bound is a 64-bit integer multiplied by 10 for every digit
// after the point; it wraps around after 19 or 20 digits, and the test of the bound made at the
// last digit can then pass on a wrapped value. So `{:.2f}` of a number of 18 or more digits
// before the point gives digits after the 17th or so that are not those of the number (the key
// has them: 1e100 is written 1000000000000000015861587598919868469238281250000...00.00). Every
// operation below is the original's, the wrapping included.

/// Significands of the cached powers of ten 10^-348, 10^-340, ..., 10^340.
const POW10_SIGNIFICANDS: [u64; 87] = [
    0xfa8fd5a0081c0288, 0xbaaee17fa23ebf76, 0x8b16fb203055ac76,
    0xcf42894a5dce35ea, 0x9a6bb0aa55653b2d, 0xe61acf033d1a45df,
    0xab70fe17c79ac6ca, 0xff77b1fcbebcdc4f, 0xbe5691ef416bd60c,
    0x8dd01fad907ffc3c, 0xd3515c2831559a83, 0x9d71ac8fada6c9b5,
    0xea9c227723ee8bcb, 0xaecc49914078536d, 0x823c12795db6ce57,
    0xc21094364dfb5637, 0x9096ea6f3848984f, 0xd77485cb25823ac7,
    0xa086cfcd97bf97f4, 0xef340a98172aace5, 0xb23867fb2a35b28e,
    0x84c8d4dfd2c63f3b, 0xc5dd44271ad3cdba, 0x936b9fcebb25c996,
    0xdbac6c247d62a584, 0xa3ab66580d5fdaf6, 0xf3e2f893dec3f126,
    0xb5b5ada8aaff80b8, 0x87625f056c7c4a8b, 0xc9bcff6034c13053,
    0x964e858c91ba2655, 0xdff9772470297ebd, 0xa6dfbd9fb8e5b88f,
    0xf8a95fcf88747d94, 0xb94470938fa89bcf, 0x8a08f0f8bf0f156b,
    0xcdb02555653131b6, 0x993fe2c6d07b7fac, 0xe45c10c42a2b3b06,
    0xaa242499697392d3, 0xfd87b5f28300ca0e, 0xbce5086492111aeb,
    0x8cbccc096f5088cc, 0xd1b71758e219652c, 0x9c40000000000000,
    0xe8d4a51000000000, 0xad78ebc5ac620000, 0x813f3978f8940984,
    0xc097ce7bc90715b3, 0x8f7e32ce7bea5c70, 0xd5d238a4abe98068,
    0x9f4f2726179a2245, 0xed63a231d4c4fb27, 0xb0de65388cc8ada8,
    0x83c7088e1aab65db, 0xc45d1df942711d9a, 0x924d692ca61be758,
    0xda01ee641a708dea, 0xa26da3999aef774a, 0xf209787bb47d6b85,
    0xb454e4a179dd1877, 0x865b86925b9bc5c2, 0xc83553c5c8965d3d,
    0x952ab45cfa97a0b3, 0xde469fbd99a05fe3, 0xa59bc234db398c25,
    0xf6c69a72a3989f5c, 0xb7dcbf5354e9bece, 0x88fcf317f22241e2,
    0xcc20ce9bd35c78a5, 0x98165af37b2153df, 0xe2a0b5dc971f303a,
    0xa8d9d1535ce3b396, 0xfb9b7cd9a4a7443c, 0xbb764c4ca7a44410,
    0x8bab8eefb6409c1a, 0xd01fef10a657842c, 0x9b10a4e5e9913129,
    0xe7109bfba19c0c9d, 0xac2820d9623bf429, 0x80444b5e7aa7cf85,
    0xbf21e44003acdd2d, 0x8e679c2f5e44ff8f, 0xd433179d9c8cb841,
    0x9e19db92b4e31ba9, 0xeb96bf6ebadf77d9, 0xaf87023b9bf0ee6b,
];
/// Their binary exponents.
const POW10_EXPONENTS: [i16; 87] = [
    -1220, -1193, -1166, -1140, -1113, -1087, -1060, -1034, -1007, -980, -954,
    -927, -901, -874, -847, -821, -794, -768, -741, -715, -688, -661,
    -635, -608, -582, -555, -529, -502, -475, -449, -422, -396, -369,
    -343, -316, -289, -263, -236, -210, -183, -157, -130, -103, -77,
    -50, -24, 3, 30, 56, 83, 109, 136, 162, 189, 216,
    242, 269, 295, 322, 348, 375, 402, 428, 455, 481, 508,
    534, 561, 588, 614, 641, 667, 694, 720, 747, 774, 800,
    827, 853, 880, 907, 933, 960, 986, 1013, 1039, 1066,
];

#[derive(Clone, Copy)]
struct Fp {
    f: u64,
    e: i32,
}

fn fp_of(d: f64) -> Fp {
    let u = d.to_bits();
    let mut f = u & ((1u64 << 52) - 1);
    let mut be = ((u >> 52) & 0x7ff) as i32;
    if be != 0 {
        f += 1u64 << 52;
    } else {
        be = 1;
    }
    Fp { f, e: be - 1023 - 52 }
}

fn normalize(mut v: Fp) -> Fp {
    while v.f & (1u64 << 52) == 0 {
        v.f <<= 1;
        v.e -= 1;
    }
    v.f <<= 11;
    v.e -= 11;
    v
}

/// lhs * rhs / 2^64, rounded to nearest, ties up.
fn multiply(lhs: u64, rhs: u64) -> u64 {
    let p = lhs as u128 * rhs as u128;
    let f = (p >> 64) as u64;
    if (p as u64) & (1u64 << 63) != 0 { f.wrapping_add(1) } else { f }
}

fn fp_mul(x: Fp, y: Fp) -> Fp {
    Fp { f: multiply(x.f, y.f), e: x.e + y.e + 64 }
}

fn cached_power(min_exponent: i32) -> (Fp, i32) {
    let one_over_log2_10: i64 = 0x4d104d42;
    let mut index = (((min_exponent + 64 - 1) as i64 * one_over_log2_10 + ((1i64 << 32) - 1)) >> 32) as i32;
    let first_dec_exp = -348;
    index = (index - first_dec_exp - 1) / 8 + 1;
    let pow10_exponent = first_dec_exp + index * 8;
    (Fp { f: POW10_SIGNIFICANDS[index as usize], e: POW10_EXPONENTS[index as usize] as i32 }, pow10_exponent)
}

#[derive(PartialEq)]
enum Dir {
    Unknown,
    Up,
    Down,
}

fn round_direction(divisor: u64, remainder: u64, error: u64) -> Dir {
    if remainder <= divisor - remainder && error.wrapping_mul(2) <= divisor - remainder.wrapping_mul(2) {
        return Dir::Down;
    }
    if remainder >= error && remainder - error >= divisor - (remainder - error) {
        return Dir::Up;
    }
    Dir::Unknown
}

#[derive(PartialEq)]
enum Gen {
    More,
    Done,
    Error,
}

struct FixedHandler {
    buf: Vec<u8>,
    precision: i32,
    exp10: i32,
    fixed: bool,
}

trait Handler {
    fn on_start(&mut self, divisor: u64, remainder: u64, error: u64, exp: i32) -> Gen;
    fn on_digit(&mut self, digit: u8, divisor: u64, remainder: u64, error: u64, exp: i32, integral: bool) -> Gen;
}

impl Handler for FixedHandler {
    fn on_start(&mut self, divisor: u64, remainder: u64, error: u64, exp: i32) -> Gen {
        if !self.fixed {
            return Gen::More;
        }
        self.precision += exp + self.exp10;
        if self.precision > 0 {
            return Gen::More;
        }
        if self.precision < 0 {
            return Gen::Done;
        }
        match round_direction(divisor, remainder, error) {
            Dir::Unknown => Gen::Error,
            d => {
                self.buf.push(if d == Dir::Up { b'1' } else { b'0' });
                Gen::Done
            }
        }
    }
    fn on_digit(&mut self, digit: u8, divisor: u64, remainder: u64, error: u64, _exp: i32, integral: bool) -> Gen {
        self.buf.push(digit);
        if (self.buf.len() as i32) < self.precision {
            return Gen::More;
        }
        if !integral && (error >= divisor || error >= divisor - error) {
            return Gen::Error;
        }
        match round_direction(divisor, remainder, error) {
            Dir::Down => Gen::Done,
            Dir::Unknown => Gen::Error,
            Dir::Up => {
                let n = self.buf.len();
                self.buf[n - 1] += 1;
                let mut i = n - 1;
                while i > 0 && self.buf[i] > b'9' {
                    self.buf[i] = b'0';
                    self.buf[i - 1] += 1;
                    i -= 1;
                }
                if self.buf[0] > b'9' {
                    self.buf[0] = b'1';
                    self.buf.push(b'0');
                }
                Gen::Done
            }
        }
    }
}

const POWERS_OF_10_64: [u64; 20] = [
    1,
    10,
    100,
    1000,
    10000,
    100000,
    1000000,
    10000000,
    100000000,
    1000000000,
    10000000000,
    100000000000,
    1000000000000,
    10000000000000,
    100000000000000,
    1000000000000000,
    10000000000000000,
    100000000000000000,
    1000000000000000000,
    10000000000000000000,
];

fn count_digits(n: u32) -> i32 {
    let mut d = 1;
    let mut p = 10u64;
    while d < 10 && n as u64 >= p {
        d += 1;
        p *= 10;
    }
    d
}

fn gen_digits(value: Fp, mut error: u64, exp: &mut i32, h: &mut impl Handler) -> Gen {
    let shift = (-value.e) as u32;
    let one_f = 1u64 << shift;
    let mut integral = (value.f >> shift) as u32;
    let mut fractional = value.f & (one_f - 1);
    *exp = count_digits(integral);
    let r = h.on_start(POWERS_OF_10_64[(*exp - 1) as usize] << shift, value.f / 10, error.wrapping_mul(10), *exp);
    if r != Gen::More {
        return r;
    }
    loop {
        let digit;
        if *exp == 1 {
            digit = integral;
            integral = 0;
        } else {
            let div = POWERS_OF_10_64[(*exp - 1) as usize] as u32;
            digit = integral / div;
            integral %= div;
        }
        *exp -= 1;
        let remainder = ((integral as u64) << shift) + fractional;
        let r = h.on_digit(b'0' + digit as u8, POWERS_OF_10_64[*exp as usize] << shift, remainder, error, *exp, true);
        if r != Gen::More {
            return r;
        }
        if *exp <= 0 {
            break;
        }
    }
    loop {
        fractional = fractional.wrapping_mul(10);
        error = error.wrapping_mul(10);
        let digit = b'0'.wrapping_add((fractional >> shift) as u8);
        fractional &= one_f - 1;
        *exp -= 1;
        let r = h.on_digit(digit, one_f, fractional, error, *exp, false);
        if r != Gen::More {
            return r;
        }
    }
}

/// `format_float(value, precision, specs, buf)` for value > 0 with a precision: the digits and
/// the decimal exponent of the last one; snprintf (here the exact conversion) where Grisu gives up.
fn format_float_prec(value: f64, precision: i32, fixed: bool) -> (Vec<u8>, i32) {
    if precision > 17 {
        return snprintf_float(value, precision, fixed);
    }
    let normalized = normalize(fp_of(value));
    let (cached, cached_exp10) = cached_power(-60 - (normalized.e + 64));
    let normalized = fp_mul(normalized, cached);
    let mut h = FixedHandler { buf: Vec::new(), precision, exp10: -cached_exp10, fixed };
    let mut exp = 0;
    if gen_digits(normalized, 1, &mut exp, &mut h) == Gen::Error {
        return snprintf_float(value, precision, fixed);
    }
    let mut buf = h.buf;
    if !fixed {
        while buf.last() == Some(&b'0') {
            buf.pop();
            exp += 1;
        }
    }
    (buf, exp - cached_exp10)
}

/// fmt's snprintf_float with C's `%.*f` or `%.*e` (precision - 1 digits after the point): the
/// digits without the point (for `e`, without trailing zeros) and the exponent of the last one.
fn snprintf_float(value: f64, precision: i32, fixed: bool) -> (Vec<u8>, i32) {
    if fixed {
        let s = format!("{:.*}", precision as usize, value);
        let frac = s.find('.').map(|p| s.len() - p - 1).unwrap_or(0);
        (s.bytes().filter(|&c| c != b'.').collect(), -(frac as i32))
    } else {
        let s = format!("{:.*e}", (precision - 1).max(0) as usize, value);
        let (m, e) = s.split_once('e').unwrap();
        let e10: i32 = e.parse().unwrap();
        let mut d: Vec<u8> = m.bytes().filter(|&c| c != b'.').collect();
        while d.len() > 1 && d.last() == Some(&b'0') {
            d.pop();
        }
        let n = d.len() as i32;
        (d, e10 - (n - 1))
    }
}

/// float_writer::prettify with showpoint, for the fixed and the exponent format.
fn prettify(digits: &[u8], exp: i32, precision: i32, fixed: bool) -> String {
    let nd = digits.len() as i32;
    let full_exp = nd + exp;
    let mut out = String::new();
    let ds = |a: i32, b: i32| String::from_utf8(digits[a as usize..b as usize].to_vec()).unwrap();
    if !fixed {
        out.push(digits[0] as char);
        out.push('.');
        out.push_str(&ds(1, nd));
        for _ in 0..(precision - nd).max(0) {
            out.push('0');
        }
        out.push('e');
        let e = full_exp - 1;
        out.push(if e < 0 { '-' } else { '+' });
        let _ = write!(out, "{:02}", e.unsigned_abs());
        return out;
    }
    if nd <= full_exp {
        out.push_str(&ds(0, nd));
        for _ in 0..(full_exp - nd) {
            out.push('0');
        }
        out.push('.');
        for _ in 0..(precision - full_exp).max(0) {
            out.push('0');
        }
    } else if full_exp > 0 {
        out.push_str(&ds(0, full_exp));
        out.push('.');
        out.push_str(&ds(full_exp, nd));
        for _ in 0..(precision - nd).max(0) {
            out.push('0');
        }
    } else {
        out.push('0');
        let mut nz = -full_exp;
        if nd == 0 && precision >= 0 && precision < nz {
            nz = precision;
        }
        out.push('.');
        for _ in 0..nz {
            out.push('0');
        }
        out.push_str(&ds(0, nd));
    }
    out
}

/// `{:.<prec>f}` and `{:.<prec>e}` through fmt's own path.
fn with_precision(x: f64, prec: usize, fixed: bool) -> String {
    if let Some(s) = special(x) {
        return s;
    }
    let a = x.abs();
    let precision = if fixed { prec as i32 } else { prec as i32 + 1 };
    let (digits, exp) = if a == 0.0 {
        if precision <= 0 || !fixed {
            (vec![b'0'], 0)
        } else {
            (vec![b'0'; precision as usize], -precision)
        }
    } else {
        format_float_prec(a, precision, fixed)
    };
    let s = prettify(&digits, exp, precision, fixed);
    if x.is_sign_negative() { format!("-{s}") } else { s }
}

// ---- `{}`: Grisu's shortest digits (grisu_shortest_handler, format_float with precision -1)
// and fallback_format over fmt's bigint, every operation as in the original.

struct ShortestHandler {
    buf: Vec<u8>,
    diff: u64,
}

impl ShortestHandler {
    fn round(&mut self, d: u64, divisor: u64, remainder: &mut u64, error: u64) {
        while *remainder < d
            && error.wrapping_sub(*remainder) >= divisor
            && (remainder.wrapping_add(divisor) < d || d - *remainder >= remainder.wrapping_add(divisor).wrapping_sub(d))
        {
            let n = self.buf.len();
            self.buf[n - 1] = self.buf[n - 1].wrapping_sub(1);
            *remainder = remainder.wrapping_add(divisor);
        }
    }
}

impl Handler for ShortestHandler {
    fn on_start(&mut self, _: u64, _: u64, _: u64, _: i32) -> Gen { Gen::More }
    fn on_digit(&mut self, digit: u8, divisor: u64, mut remainder: u64, error: u64, exp: i32, integral: bool) -> Gen {
        self.buf.push(digit);
        if remainder >= error {
            return Gen::More;
        }
        let unit = if integral { 1 } else { POWERS_OF_10_64[(-exp) as usize] };
        let up = self.diff.wrapping_sub(1).wrapping_mul(unit);
        self.round(up, divisor, &mut remainder, error);
        let down = self.diff.wrapping_add(1).wrapping_mul(unit);
        if remainder < down
            && error.wrapping_sub(remainder) >= divisor
            && (remainder.wrapping_add(divisor) < down || down - remainder > remainder.wrapping_add(divisor).wrapping_sub(down))
        {
            return Gen::Error;
        }
        if unit.wrapping_mul(2) <= remainder && remainder <= error.wrapping_sub(unit.wrapping_mul(4)) {
            Gen::Done
        } else {
            Gen::Error
        }
    }
}

/// fp::assign: the significand and exponent, and whether the lower neighbour is the nearer.
fn fp_assign(d: f64) -> (Fp, bool) {
    let u = d.to_bits();
    let f = u & ((1u64 << 52) - 1);
    let be = ((u >> 52) & 0x7ff) as i32;
    (fp_of(d), f == 0 && be > 1)
}

/// The digits of `{}` of value > 0 and the decimal exponent of the last one.
fn format_float_shortest(value: f64) -> (Vec<u8>, i32) {
    // assign_with_boundaries
    let (fv, lower_closer) = fp_assign(value);
    let (lower_f, lower_e) = if lower_closer { ((fv.f << 2) - 1, fv.e - 2) } else { ((fv.f << 1) - 1, fv.e - 1) };
    let mut up = Fp { f: (fv.f << 1) + 1, e: fv.e - 1 };
    while up.f & (1u64 << 53) == 0 {
        up.f <<= 1;
        up.e -= 1;
    }
    up.f <<= 10;
    up.e -= 10;
    let mut b_lower = lower_f << (lower_e - up.e) as u32;
    let mut b_upper = up.f;
    let fp_value = normalize(fv);
    let (cached, cached_exp10) = cached_power(-60 - (fp_value.e + 64));
    let fp_value = fp_mul(fp_value, cached);
    b_lower = multiply(b_lower, cached.f);
    b_upper = multiply(b_upper, cached.f);
    b_lower = b_lower.wrapping_sub(1);
    b_upper = b_upper.wrapping_add(1);
    let mut h = ShortestHandler { buf: Vec::new(), diff: b_upper.wrapping_sub(fp_value.f) };
    let mut exp = 0;
    let r = gen_digits(Fp { f: b_upper, e: fp_value.e }, b_upper.wrapping_sub(b_lower), &mut exp, &mut h);
    if r == Gen::Error {
        let mut exp10 = exp + h.buf.len() as i32 - cached_exp10 - 1;
        let digits = fallback_format(value, &mut exp10);
        return (digits, exp10);
    }
    (h.buf, exp - cached_exp10)
}

/// fmt's bigint: 32-bit bigits, least significant first, and `exp` bigits of zeros below them.
#[derive(Clone)]
struct Bigint {
    b: Vec<u32>,
    exp: i32,
}

impl Bigint {
    fn from_u64(mut n: u64) -> Bigint {
        let mut b = Vec::new();
        loop {
            b.push(n as u32);
            n >>= 32;
            if n == 0 {
                break;
            }
        }
        Bigint { b, exp: 0 }
    }
    fn num_bigits(&self) -> i32 { self.b.len() as i32 + self.exp }
    fn shl(&mut self, shift: i32) {
        self.exp += shift / 32;
        let shift = shift % 32;
        if shift == 0 {
            return;
        }
        let mut carry = 0u32;
        for x in self.b.iter_mut() {
            let c = *x >> (32 - shift);
            *x = (*x << shift).wrapping_add(carry);
            carry = c;
        }
        if carry != 0 {
            self.b.push(carry);
        }
    }
    fn mul32(&mut self, v: u32) {
        let w = v as u64;
        let mut carry = 0u32;
        for x in self.b.iter_mut() {
            let r = *x as u64 * w + carry as u64;
            *x = r as u32;
            carry = (r >> 32) as u32;
        }
        if carry != 0 {
            self.b.push(carry);
        }
    }
    fn mul64(&mut self, v: u64) {
        let mask = 0xffff_ffffu64;
        let (lower, upper) = (v & mask, v >> 32);
        let mut carry = 0u64;
        for x in self.b.iter_mut() {
            let r = (*x as u64).wrapping_mul(lower).wrapping_add(carry & mask);
            carry = (*x as u64).wrapping_mul(upper).wrapping_add(r >> 32).wrapping_add(carry >> 32);
            *x = r as u32;
        }
        while carry != 0 {
            self.b.push((carry & mask) as u32);
            carry >>= 32;
        }
    }
    fn remove_leading_zeros(&mut self) {
        let mut n = self.b.len() as i32 - 1;
        while n > 0 && self.b[n as usize] == 0 {
            n -= 1;
        }
        self.b.truncate((n + 1) as usize);
    }
    fn square(&mut self) {
        let n = self.b.clone();
        let nb = n.len();
        self.b = vec![0; 2 * nb];
        let mut sum: u128 = 0;
        for k in 0..nb {
            let (mut i, mut j) = (0usize, k as isize);
            while j >= 0 {
                sum += n[i] as u128 * n[j as usize] as u128;
                i += 1;
                j -= 1;
            }
            self.b[k] = sum as u32;
            sum >>= 32;
        }
        for k in nb..2 * nb {
            let mut j = nb as isize - 1;
            let mut i = k - j as usize;
            while i < nb {
                sum += n[i] as u128 * n[j as usize] as u128;
                i += 1;
                j -= 1;
            }
            self.b[k] = sum as u32;
            sum >>= 32;
        }
        self.remove_leading_zeros();
        self.exp *= 2;
    }
    fn pow10(e: i32) -> Bigint {
        if e == 0 {
            return Bigint::from_u64(1);
        }
        let mut bitmask = 1;
        while e >= bitmask {
            bitmask <<= 1;
        }
        bitmask >>= 1;
        let mut r = Bigint::from_u64(5);
        bitmask >>= 1;
        while bitmask != 0 {
            r.square();
            if e & bitmask != 0 {
                r.mul32(5);
            }
            bitmask >>= 1;
        }
        r.shl(e);
        r
    }
    fn at(&self, i: i32) -> u32 { self.b[i as usize] }
    fn subtract_aligned(&mut self, other: &Bigint) {
        let mut borrow = 0u32;
        let mut i = (other.exp - self.exp) as usize;
        let sub = |s: &mut Vec<u32>, i: usize, o: u32, borrow: &mut u32| {
            let r = (s[i] as u64).wrapping_sub(o as u64).wrapping_sub(*borrow as u64);
            s[i] = r as u32;
            *borrow = (r >> 63) as u32;
        };
        for &o in other.b.iter() {
            sub(&mut self.b, i, o, &mut borrow);
            i += 1;
        }
        while borrow > 0 {
            sub(&mut self.b, i, 0, &mut borrow);
            i += 1;
        }
        self.remove_leading_zeros();
    }
    fn divmod_assign(&mut self, divisor: &Bigint) -> i32 {
        if compare(self, divisor) < 0 {
            return 0;
        }
        let nb = self.b.len();
        let d = self.exp - divisor.exp;
        if d > 0 {
            let mut v = vec![0u32; d as usize];
            v.extend_from_slice(&self.b[..nb]);
            self.b = v;
            self.exp -= d;
        }
        let mut q = 0;
        loop {
            self.subtract_aligned(divisor);
            q += 1;
            if compare(self, divisor) < 0 {
                break;
            }
        }
        q
    }
}

fn compare(l: &Bigint, r: &Bigint) -> i32 {
    let (nl, nr) = (l.num_bigits(), r.num_bigits());
    if nl != nr {
        return if nl > nr { 1 } else { -1 };
    }
    let mut i = l.b.len() as i32 - 1;
    let mut j = r.b.len() as i32 - 1;
    let end = (i - j).max(0);
    while i >= end {
        let (a, b) = (l.at(i), r.at(j));
        if a != b {
            return if a > b { 1 } else { -1 };
        }
        i -= 1;
        j -= 1;
    }
    if i != j {
        return if i > j { 1 } else { -1 };
    }
    0
}

/// compare(l1 + l2, r)
fn add_compare(l1: &Bigint, l2: &Bigint, r: &Bigint) -> i32 {
    let maxl = l1.num_bigits().max(l2.num_bigits());
    let nr = r.num_bigits();
    if maxl + 1 < nr {
        return -1;
    }
    if maxl > nr {
        return 1;
    }
    let get = |n: &Bigint, i: i32| -> u64 { if i >= n.exp && i < n.num_bigits() { n.at(i - n.exp) as u64 } else { 0 } };
    let mut borrow: u64 = 0;
    let min_exp = l1.exp.min(l2.exp).min(r.exp);
    let mut i = nr - 1;
    while i >= min_exp {
        let sum = get(l1, i) + get(l2, i);
        let rb = get(r, i);
        if sum > rb.wrapping_add(borrow) {
            return 1;
        }
        borrow = rb.wrapping_add(borrow).wrapping_sub(sum);
        if borrow > 1 {
            return -1;
        }
        borrow <<= 32;
        i -= 1;
    }
    if borrow != 0 { -1 } else { 0 }
}

/// fallback_format: (FPP)^2 from the estimate `exp10` of the decimal exponent of the first digit;
/// the digits, and `exp10` set to the exponent of the last.
fn fallback_format(d: f64, exp10: &mut i32) -> Vec<u8> {
    let (value, closer) = fp_assign(d);
    let shift = if closer { 2 } else { 1 };
    let significand = value.f << shift;
    let mut numerator;
    let mut denominator;
    let mut lower;
    let mut upper: Option<Bigint> = None;
    if value.e >= 0 {
        numerator = Bigint::from_u64(significand);
        numerator.shl(value.e);
        lower = Bigint::from_u64(1);
        lower.shl(value.e);
        if shift != 1 {
            let mut u = Bigint::from_u64(1);
            u.shl(value.e + 1);
            upper = Some(u);
        }
        denominator = Bigint::pow10(*exp10);
        denominator.shl(1);
    } else if *exp10 < 0 {
        numerator = Bigint::pow10(-*exp10);
        lower = numerator.clone();
        if shift != 1 {
            let mut u = numerator.clone();
            u.shl(1);
            upper = Some(u);
        }
        numerator.mul64(significand);
        denominator = Bigint::from_u64(1);
        denominator.shl(shift - value.e);
    } else {
        numerator = Bigint::from_u64(significand);
        denominator = Bigint::pow10(*exp10);
        denominator.shl(shift - value.e);
        lower = Bigint::from_u64(1);
        if shift != 1 {
            upper = Some(Bigint::from_u64(2));
        }
    }
    let even = (value.f & 1) == 0;
    let mut data: Vec<u8> = Vec::new();
    loop {
        let digit = numerator.divmod_assign(&denominator);
        let low = compare(&numerator, &lower) - (even as i32) < 0;
        let high = add_compare(&numerator, upper.as_ref().unwrap_or(&lower), &denominator) + (even as i32) > 0;
        data.push(b'0'.wrapping_add(digit as u8));
        if low || high {
            let n = data.len();
            if !low {
                data[n - 1] = data[n - 1].wrapping_add(1);
            } else if high {
                let result = add_compare(&numerator, &numerator, &denominator);
                if result > 0 || (result == 0 && digit % 2 != 0) {
                    data[n - 1] = data[n - 1].wrapping_add(1);
                }
            }
            *exp10 -= n as i32 - 1;
            return data;
        }
        numerator.mul32(10);
        lower.mul32(10);
        if let Some(u) = upper.as_mut() {
            u.mul32(10);
        }
    }
}
