// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! glibc 2.39's `strtod` and `strtol` (base 10) in the C locale, with what they leave in `errno`,
//! and `atof` and `atoi` over them. Not a port of glibc's code: the value of a decimal number is
//! Rust's correctly rounded conversion (glibc's is correctly rounded too, to nearest with ties to
//! even), and where glibc sets `ERANGE` is decided here from the exact value of the text.
//!
//! What `strtod` accepts, after white space (`' '`, `\t`, `\n`, `\v`, `\f`, `\r`) and a sign:
//! `inf` or `infinity`; `nan`, optionally followed by `(` letters, digits and `_` `)`, whose
//! text, read as `strtoull(.., 0)` reads it, becomes the payload of the NaN; `0x` and hexadecimal
//! digits with an optional point and an optional binary exponent `p`; decimal digits with an
//! optional point (at least one digit) and an optional exponent `e` (taken only if a digit
//! follows it). Letters in any case. It stops at the first character that does not fit.
//! `ERANGE`: the result overflowed (an infinity from finite text), or it is tiny and inexact:
//! tiny means below 2^-1022 after rounding to 53 bits with an unbounded exponent (x86-64 detects
//! tininess after rounding), so a result that rounds to zero, a subnormal one that is not exact,
//! and a number just below 2^-1022 that rounds up to it from below 2^-1022 - 2^-1076.

/// The result of [`strtod`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strtod {
    pub value: f64,
    /// characters taken (`endptr - nptr`); 0 if there is no number
    pub consumed: usize,
    /// `errno == ERANGE`
    pub erange: bool,
}

fn is_space(c: u8) -> bool { matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') }

fn starts_ci(s: &[u8], w: &[u8]) -> bool { s.len() >= w.len() && s.iter().zip(w).all(|(a, b)| a.to_ascii_lowercase() == *b) }

/// glibc's `strtod(s, &end)`.
pub fn strtod(s: impl AsRef<[u8]>) -> Strtod {
    let s = s.as_ref();
    let mut i = 0;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let sign = |x: f64| if neg { -x } else { x };
    let none = Strtod { value: 0.0, consumed: 0, erange: false };
    let r = &s[i..];
    if starts_ci(r, b"inf") {
        let n = if starts_ci(r, b"infinity") { 8 } else { 3 };
        return Strtod { value: sign(f64::INFINITY), consumed: i + n, erange: false };
    }
    if starts_ci(r, b"nan") {
        let mut end = i + 3;
        let mut bits = 0x7ff8_0000_0000_0000u64;
        let mut erange = false;
        if end < s.len() && s[end] == b'(' {
            let mut k = end + 1;
            while k < s.len() && (s[k].is_ascii_alphanumeric() || s[k] == b'_') {
                k += 1;
            }
            if k < s.len() && s[k] == b')' {
                let inner = &s[end + 1..k];
                if let Some((m, over)) = strtoull0_whole(inner) {
                    bits |= m & 0x0007_ffff_ffff_ffff;
                    erange = over;
                }
                end = k + 1;
            }
        }
        return Strtod { value: sign(f64::from_bits(bits)), consumed: end, erange };
    }
    if r.len() >= 2 && r[0] == b'0' && (r[1] == b'x' || r[1] == b'X') {
        let h = &r[2..];
        let digit_first = !h.is_empty() && h[0].is_ascii_hexdigit();
        let point_first = h.len() >= 2 && h[0] == b'.' && h[1].is_ascii_hexdigit();
        if !(digit_first || point_first) {
            // "0x" with no hexadecimal digit: the number is the "0"
            return Strtod { value: sign(0.0), consumed: i + 1, erange: false };
        }
        let (v, n, e) = hex(h);
        return Strtod { value: sign(v), consumed: i + 2 + n, erange: e };
    }
    // decimal
    let mut j = i;
    let mut digits: Vec<u8> = Vec::new();
    let mut frac = 0i64;
    while j < s.len() && s[j].is_ascii_digit() {
        digits.push(s[j] - b'0');
        j += 1;
    }
    if j < s.len() && s[j] == b'.' {
        let mut k = j + 1;
        let mut nf = 0;
        while k < s.len() && s[k].is_ascii_digit() {
            digits.push(s[k] - b'0');
            k += 1;
            nf += 1;
        }
        if !digits.is_empty() {
            j = k;
            frac = nf;
        }
    }
    if digits.is_empty() {
        return none;
    }
    let mut exp10: i64 = 0;
    if j < s.len() && (s[j] == b'e' || s[j] == b'E') {
        let mut k = j + 1;
        let mut eneg = false;
        if k < s.len() && (s[k] == b'+' || s[k] == b'-') {
            eneg = s[k] == b'-';
            k += 1;
        }
        let d0 = k;
        let mut e: i64 = 0;
        while k < s.len() && s[k].is_ascii_digit() {
            e = (e * 10 + (s[k] - b'0') as i64).min(1_000_000_000);
            k += 1;
        }
        if k > d0 {
            j = k;
            exp10 = if eneg { -e } else { e };
        }
    }
    // the value from the digits alone, correctly rounded
    let first = digits.iter().position(|&d| d != 0);
    let Some(first) = first else {
        return Strtod { value: sign(0.0), consumed: j, erange: false };
    };
    let last = digits.iter().rposition(|&d| d != 0).unwrap();
    let sig: Vec<u8> = digits[first..=last].to_vec();
    // value = sig (as an integer) * 10^k
    let k = exp10 - frac + (digits.len() - 1 - last) as i64;
    let mut text = String::with_capacity(sig.len() + 24);
    for &d in &sig {
        text.push((b'0' + d) as char);
    }
    text.push('e');
    text.push_str(&k.clamp(-2_000_000_000, 2_000_000_000).to_string());
    let mag: f64 = text.parse().unwrap();
    let erange = decimal_erange(&sig, k, mag);
    Strtod { value: sign(mag), consumed: j, erange }
}

/// `strtoull(text, &end, 0)` when it takes the whole text: (value, overflowed).
fn strtoull0_whole(t: &[u8]) -> Option<(u64, bool)> {
    if t.is_empty() {
        return None;
    }
    let (base, body) = if t.len() >= 2 && t[0] == b'0' && (t[1] == b'x' || t[1] == b'X') {
        if t.len() == 2 { return None; }   // "0x" alone: strtoull takes the "0" only
        (16u32, &t[2..])
    } else if t[0] == b'0' {
        (8, t)
    } else {
        (10, t)
    };
    let mut v: u64 = 0;
    let mut over = false;
    for &c in body {
        let d = (c as char).to_digit(base)?;
        match v.checked_mul(base as u64).and_then(|x| x.checked_add(d as u64)) {
            Some(x) => v = x,
            None => over = true,
        }
    }
    Some(if over { (u64::MAX, true) } else { (v, false) })
}

/// A hexadecimal number after "0x": (magnitude, characters taken, ERANGE).
fn hex(h: &[u8]) -> (f64, usize, bool) {
    let mut i = 0;
    // up to 64 significant bits in m, the rest in "sticky"; value = m * 2^e2
    let mut m: u64 = 0;
    let mut sticky = false;
    let mut e2: i64 = 0;
    let add = |d: u64, after_point: bool, m: &mut u64, e2: &mut i64, sticky: &mut bool| {
        if *m >> 60 == 0 {
            *m = (*m << 4) | d;
            if after_point { *e2 -= 4; }
        } else {
            if d != 0 { *sticky = true; }
            if !after_point { *e2 += 4; }
        }
    };
    while i < h.len() && h[i].is_ascii_hexdigit() {
        add((h[i] as char).to_digit(16).unwrap() as u64, false, &mut m, &mut e2, &mut sticky);
        i += 1;
    }
    if i < h.len() && h[i] == b'.' {
        i += 1;
        while i < h.len() && h[i].is_ascii_hexdigit() {
            add((h[i] as char).to_digit(16).unwrap() as u64, true, &mut m, &mut e2, &mut sticky);
            i += 1;
        }
    }
    if i < h.len() && (h[i] == b'p' || h[i] == b'P') {
        let mut k = i + 1;
        let mut eneg = false;
        if k < h.len() && (h[k] == b'+' || h[k] == b'-') {
            eneg = h[k] == b'-';
            k += 1;
        }
        let d0 = k;
        let mut e: i64 = 0;
        while k < h.len() && h[k].is_ascii_digit() {
            e = (e * 10 + (h[k] - b'0') as i64).min(1_000_000_000);
            k += 1;
        }
        if k > d0 {
            i = k;
            e2 += if eneg { -e } else { e };
        }
    }
    if m == 0 {
        return (0.0, i, false);
    }
    let (v, erange) = round_binary(m, sticky, e2);
    (v, i, erange)
}

/// The double nearest to (m + sticky) * 2^e2 (m != 0; `sticky` stands for nonzero bits below m),
/// ties to even, with glibc's ERANGE.
fn round_binary(m: u64, sticky: bool, e2: i64) -> (f64, bool) {
    let lz = m.leading_zeros() as i64;
    let m = m << lz; // top bit at 63
    let e2 = e2 - lz;
    // value = m * 2^e2, in [2^(e2+63), 2^(e2+64))
    let top = e2 + 63; // exponent of the leading bit
    if top > 1023 {
        return (f64::INFINITY, true);
    }
    // round to `keep` bits at precision 53 with an unbounded exponent, and at the precision the
    // format has at this exponent
    let round_to = |keep: i64| -> (u128, bool, bool) {
        // returns (rounded mantissa as integer of `keep` bits, possibly 2^keep), inexact, _
        if keep <= 0 {
            // everything below the last subnormal place: rounds to 0 or to one unit
            let half_or_more = keep == 0 && (m >> 63) == 1;
            let above_half = half_or_more && ((m << 1) != 0 || sticky);
            return (if above_half { 1 } else { 0 }, true, false);
        }
        let drop = 64 - keep;
        let q = (m >> drop) as u128;
        let rem = if drop == 0 { 0 } else { m << (64 - drop) };
        let inexact = rem != 0 || sticky;
        let half = 1u64 << 63;
        let up = rem > half || (rem == half && (sticky || q & 1 == 1));
        (q + up as u128, inexact, false)
    };
    // tininess after rounding: round to 53 bits with an unbounded exponent
    let (q53, _, _) = round_to(53);
    let top_after = if q53 >> 53 == 1 { top + 1 } else { top };
    let tiny = top_after < -1022;
    let keep = if top >= -1022 { 53 } else { 53 - (-1022 - top) };
    let (q, inexact, _) = round_to(keep);
    let erange = tiny && inexact;
    // value = q * 2^(top - keep + 1)
    let scale = top - keep + 1;
    let v = if keep <= 0 {
        if q == 0 { 0.0 } else { f64::from_bits(1) }
    } else {
        // q < 2^54: exact as f64; the scaling by a power of two is exact when the result is
        // representable, which it is by construction (or it overflows)
        ldexp(q as f64, scale)
    };
    if v.is_infinite() {
        return (v, true);
    }
    (v, erange)
}

/// x * 2^e, exact where the result is representable (in steps, without the platform's ldexp).
fn ldexp(mut x: f64, mut e: i64) -> f64 {
    while e > 1000 {
        x *= f64::from_bits(((1023 + 1000) as u64) << 52);
        e -= 1000;
    }
    while e < -1000 {
        // step so that no intermediate is subnormal before the last
        x *= f64::from_bits(((1023 - 1000) as u64) << 52);
        e += 1000;
    }
    if e >= -1022 {
        x * f64::from_bits(((1023 + e) as u64) << 52)
    } else {
        // two steps; x has at most 54 significant bits and the final result is a double, so the
        // first step is exact and only the last can round, and it does not (by construction)
        x * f64::from_bits(((1023 - 1022) as u64) << 52) * f64::from_bits(((1023 + (e + 1022)) as u64) << 52)
    }
}

// ---- exact comparisons of sig * 10^k with m * 2^q, for ERANGE
#[derive(Clone)]
struct Big(Vec<u32>); // little endian

impl Big {
    fn from_digits(d: &[u8]) -> Big {
        let mut b = Big(vec![0]);
        for &x in d {
            b.mul_add(10, x as u32);
        }
        b
    }
    fn from_u64(v: u64) -> Big { Big(vec![v as u32, (v >> 32) as u32]) }
    fn mul_add(&mut self, m: u32, a: u32) {
        let mut carry = a as u64;
        for w in self.0.iter_mut() {
            let t = *w as u64 * m as u64 + carry;
            *w = t as u32;
            carry = t >> 32;
        }
        if carry != 0 {
            self.0.push(carry as u32);
        }
    }
    fn mul_pow5(&mut self, mut e: i64) {
        while e >= 13 {
            self.mul_add(1220703125, 0);
            e -= 13;
        }
        if e > 0 {
            self.mul_add(5u32.pow(e as u32), 0);
        }
    }
    fn shl(&mut self, e: i64) {
        let words = (e / 32) as usize;
        let bits = (e % 32) as u32;
        if bits > 0 {
            self.mul_add(1 << bits, 0);
        }
        if words > 0 {
            let mut v = vec![0u32; words];
            v.extend_from_slice(&self.0);
            self.0 = v;
        }
    }
    fn trim(&mut self) {
        while self.0.len() > 1 && *self.0.last().unwrap() == 0 {
            self.0.pop();
        }
    }
    fn cmp(mut self, mut o: Big) -> std::cmp::Ordering {
        self.trim();
        o.trim();
        self.0.len().cmp(&o.0.len()).then_with(|| self.0.iter().rev().cmp(o.0.iter().rev()))
    }
}

/// sig * 10^k compared with m * 2^q.
fn compare(sig: &[u8], k: i64, m: u64, q: i64) -> std::cmp::Ordering {
    let mut a = Big::from_digits(sig);
    let mut b = Big::from_u64(m);
    if k >= 0 { a.mul_pow5(k) } else { b.mul_pow5(-k) }
    let p2 = k - q;
    if p2 >= 0 { a.shl(p2) } else { b.shl(-p2) }
    a.cmp(b)
}

/// Does glibc set ERANGE for the decimal number sig * 10^k whose rounded magnitude is `mag`?
fn decimal_erange(sig: &[u8], k: i64, mag: f64) -> bool {
    if mag.is_infinite() {
        return true;
    }
    if mag == 0.0 {
        return true; // the digits are not all zero
    }
    let min_normal = f64::MIN_POSITIVE;
    if mag > min_normal {
        return false;
    }
    if mag == min_normal {
        // from below 2^-1022 - 2^-1076, the number is tiny after rounding; at or above it, not
        // ((2^54 - 1) * 2^-1076)
        return compare(sig, k, (1u64 << 54) - 1, -1076) == std::cmp::Ordering::Less;
    }
    // subnormal: tiny; ERANGE when inexact
    let bits = mag.to_bits();
    compare(sig, k, bits, -1074) != std::cmp::Ordering::Equal
}

/// glibc's `atof(s)`: `strtod(s, NULL)`.
pub fn atof(s: impl AsRef<[u8]>) -> f64 { strtod(s).value }

/// The result of [`strtol`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strtol {
    pub value: i64,
    pub consumed: usize,
    pub erange: bool,
}

/// glibc's `strtol(s, &end, 10)`: white space, a sign, decimal digits; on overflow `LONG_MAX` or
/// `LONG_MIN` and `ERANGE`; no digits: 0 and nothing taken.
pub fn strtol(s: impl AsRef<[u8]>) -> Strtol {
    let s = s.as_ref();
    let mut i = 0;
    while i < s.len() && is_space(s[i]) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let d0 = i;
    let mut mag: u64 = 0;
    let mut over = false;
    while i < s.len() && s[i].is_ascii_digit() {
        match mag.checked_mul(10).and_then(|x| x.checked_add((s[i] - b'0') as u64)) {
            Some(x) => mag = x,
            None => over = true,
        }
        i += 1;
    }
    if i == d0 {
        return Strtol { value: 0, consumed: 0, erange: false };
    }
    let limit = if neg { 1u64 << 63 } else { i64::MAX as u64 };
    if over || mag > limit {
        return Strtol { value: if neg { i64::MIN } else { i64::MAX }, consumed: i, erange: true };
    }
    let value = if neg { (mag as i64).wrapping_neg() } else { mag as i64 };
    Strtol { value, consumed: i, erange: false }
}

/// glibc's `atoi(s)`: `(int) strtol(s, NULL, 10)`, the conversion to `int` keeping the low 32 bits.
pub fn atoi(s: impl AsRef<[u8]>) -> i32 { strtol(s).value as i32 }
