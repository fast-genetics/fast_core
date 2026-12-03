// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The numbers of pandas' C parser (`pandas/_libs/src/parser/tokenizer.c`): `precise_xstrtod`,
//! `str_to_int64`, `str_to_uint64` and `to_boolean`, operation for operation, and the parts
//! of Python's `float()` and `int()` that `read_csv` uses on `na_values` and in the
//! `astype(float)` of a column given `dtype=float`.
//!
//! A token is a C string: the bytes up to the first NUL. Reading past the end of the slice
//! reads NUL, as reading past the end of the token does in C.

use std::sync::OnceLock;

#[inline]
fn at(s: &[u8], i: usize) -> u8 { if i < s.len() { s[i] } else { 0 } }
#[inline]
fn isspace_ascii(c: u8) -> bool { c == b' ' || (c.wrapping_sub(b'\t') < 5) }
#[inline]
fn isdigit_ascii(c: u8) -> bool { c.wrapping_sub(b'0') < 10 }
#[inline]
fn toupper_ascii(c: u8) -> u8 { if c.wrapping_sub(b'a') < 26 { c & 0x5f } else { c } }

/// The table `e[]` of `precise_xstrtod`: the C literals `1.`, `1e1`, ..., `1e308`, each the
/// double nearest to the power of ten (the compiler rounds a literal correctly, and so does
/// Rust's parser).
fn powers() -> &'static [f64; 309] {
    static P: OnceLock<[f64; 309]> = OnceLock::new();
    P.get_or_init(|| {
        let mut e = [0f64; 309];
        for (k, x) in e.iter_mut().enumerate() { *x = format!("1e{k}").parse().unwrap(); }
        e
    })
}

/// `precise_xstrtod(str, &endptr, '.', 'E', '\0', skip_trailing=1, &error, NULL)`: the value,
/// the position where parsing stopped (`None` where C leaves `endptr` unset), and whether
/// `error` was set (`ERANGE`).
pub fn precise_xstrtod(s: &[u8]) -> (f64, Option<usize>, bool) {
    let e = powers();
    const MAX_DIGITS: i32 = 17;
    let mut p = 0usize;
    let mut error = false;
    while isspace_ascii(at(s, p)) { p += 1; }
    let mut negative = false;
    match at(s, p) {
        b'-' => { negative = true; p += 1; }
        b'+' => { p += 1; }
        _ => {}
    }
    let mut number: f64 = 0.0;
    let mut exponent: i32 = 0;
    let mut num_digits: i32 = 0;
    let mut num_decimals: i32 = 0;
    while isdigit_ascii(at(s, p)) {
        if num_digits < MAX_DIGITS {
            number = number * 10. + (at(s, p) - b'0') as f64;
            num_digits += 1;
        } else {
            exponent += 1;
        }
        p += 1;
    }
    if at(s, p) == b'.' {
        p += 1;
        while num_digits < MAX_DIGITS && isdigit_ascii(at(s, p)) {
            number = number * 10. + (at(s, p) - b'0') as f64;
            p += 1;
            num_digits += 1;
            num_decimals += 1;
        }
        if num_digits >= MAX_DIGITS {
            while isdigit_ascii(at(s, p)) { p += 1; }
        }
        exponent -= num_decimals;
    }
    if num_digits == 0 {
        return (0.0, None, true);
    }
    if negative { number = -number; }
    if toupper_ascii(at(s, p)) == b'E' {
        let mut neg = false;
        p += 1;
        match at(s, p) {
            b'-' => { neg = true; p += 1; }
            b'+' => { p += 1; }
            _ => {}
        }
        let mut nd = 0;
        let mut n: i32 = 0;
        while nd < MAX_DIGITS && isdigit_ascii(at(s, p)) {
            // int arithmetic in C; it wraps as the compiled code does past 2^31
            n = n.wrapping_mul(10).wrapping_add((at(s, p) - b'0') as i32);
            nd += 1;
            p += 1;
        }
        if neg { exponent = exponent.wrapping_sub(n); } else { exponent = exponent.wrapping_add(n); }
        if nd == 0 { p -= 1; }
    }
    if exponent > 308 {
        return (f64::INFINITY, Some(p), true);
    } else if exponent > 0 {
        number *= e[exponent as usize];
    } else if exponent < -308 {
        if exponent < -616 {
            number = 0.;
        } else {
            number /= e[(-308 - exponent) as usize];
            number /= e[308];
        }
    } else {
        number /= e[(-exponent) as usize];
    }
    if number == f64::INFINITY || number == f64::NEG_INFINITY { error = true; }
    while isspace_ascii(at(s, p)) { p += 1; }
    (number, Some(p), error)
}

fn strcasecmp_eq(a: &[u8], b: &[u8]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_ascii_lowercase() == y.to_ascii_lowercase()) }

/// One token as `_try_double_nogil` converts it (after the NA check): `None` where the
/// column cannot be float64.
pub fn parse_double(tok: &[u8]) -> Option<f64> {
    let tok = cstr(tok);
    let (x, end, err) = precise_xstrtod(tok);
    let bad = err || match end { None => true, Some(e) => e == 0 || at(tok, e) != 0 };
    if !bad { return Some(x); }
    if [&b"inf"[..], b"+inf", b"Infinity", b"+Infinity"].iter().any(|w| strcasecmp_eq(tok, w)) { return Some(f64::INFINITY); }
    if [&b"-inf"[..], b"-Infinity"].iter().any(|w| strcasecmp_eq(tok, w)) { return Some(f64::NEG_INFINITY); }
    None
}

/// The bytes of a C string: up to the first NUL.
pub(crate) fn cstr(s: &[u8]) -> &[u8] { match s.iter().position(|&c| c == 0) { Some(k) => &s[..k], None => s } }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntErr { NoDigits, Overflow, InvalidChars }

/// `str_to_int64(p, INT64_MIN, INT64_MAX, &error, '\0')`.
pub(crate) fn str_to_int64(s: &[u8]) -> Result<i64, IntErr> {
    let mut p = 0;
    while isspace_ascii(at(s, p)) { p += 1; }
    let isneg = at(s, p) == b'-';
    if isneg || at(s, p) == b'+' { p += 1; }
    if !isdigit_ascii(at(s, p)) { return Err(IntErr::NoDigits); }
    let mut number: i64 = 0;
    if isneg {
        let dig_pre_min = -(i64::MIN % 10);
        let pre_min = i64::MIN / 10;
        let mut d = at(s, p);
        while isdigit_ascii(d) {
            let v = (d - b'0') as i64;
            if number > pre_min || (number == pre_min && v <= dig_pre_min) {
                number = number * 10 - v;
                p += 1;
                d = at(s, p);
            } else {
                return Err(IntErr::Overflow);
            }
        }
    } else {
        let pre_max = i64::MAX / 10;
        let dig_pre_max = i64::MAX % 10;
        let mut d = at(s, p);
        while isdigit_ascii(d) {
            let v = (d - b'0') as i64;
            if number < pre_max || (number == pre_max && v <= dig_pre_max) {
                number = number * 10 + v;
                p += 1;
                d = at(s, p);
            } else {
                return Err(IntErr::Overflow);
            }
        }
    }
    while isspace_ascii(at(s, p)) { p += 1; }
    if at(s, p) != 0 { return Err(IntErr::InvalidChars); }
    Ok(number)
}

#[derive(Default)]
pub(crate) struct UintState { pub seen_sint: bool, pub seen_uint: bool, pub seen_null: bool }

/// `str_to_uint64(state, p, INT64_MAX, UINT64_MAX, &error, '\0')`.
pub(crate) fn str_to_uint64(state: &mut UintState, s: &[u8]) -> Result<u64, IntErr> {
    let mut p = 0;
    while isspace_ascii(at(s, p)) { p += 1; }
    if at(s, p) == b'-' {
        state.seen_sint = true;
        return Ok(0);
    } else if at(s, p) == b'+' {
        p += 1;
    }
    if !isdigit_ascii(at(s, p)) { return Err(IntErr::NoDigits); }
    let pre_max = u64::MAX / 10;
    let dig_pre_max = u64::MAX % 10;
    let mut number: u64 = 0;
    let mut d = at(s, p);
    while isdigit_ascii(d) {
        let v = (d - b'0') as u64;
        if number < pre_max || (number == pre_max && v <= dig_pre_max) {
            number = number * 10 + v;
            p += 1;
            d = at(s, p);
        } else {
            return Err(IntErr::Overflow);
        }
    }
    while isspace_ascii(at(s, p)) { p += 1; }
    if at(s, p) != 0 { return Err(IntErr::InvalidChars); }
    if number > i64::MAX as u64 { state.seen_uint = true; }
    Ok(number)
}

/// `to_boolean`: TRUE or FALSE in any case.
pub(crate) fn to_boolean(s: &[u8]) -> Option<bool> {
    if strcasecmp_eq(s, b"TRUE") { Some(true) } else if strcasecmp_eq(s, b"FALSE") { Some(false) } else { None }
}

// ---------------------------------------------------------------------------------------
// Python's float() and int() of a str (ASCII whitespace; Unicode digits are not handled).

fn py_strip(s: &str) -> &str { s.trim_matches(|c: char| c.is_ascii_whitespace() || c == '\x0b' || c == '\x0c') }

/// Digits with single underscores between digits, as Python's literals allow.
fn remove_underscores(s: &str) -> Option<String> {
    let b = s.as_bytes();
    for (k, &c) in b.iter().enumerate() {
        if c == b'_' && !(k > 0 && b[k - 1].is_ascii_digit() && k + 1 < b.len() && b[k + 1].is_ascii_digit()) { return None; }
    }
    Some(s.replace('_', ""))
}

/// `float(s)` for a str: `None` where Python raises ValueError.
pub fn py_float(s: &str) -> Option<f64> {
    let t = py_strip(s);
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let low = body.to_ascii_lowercase();
    if low == "inf" || low == "infinity" || low == "nan" {
        let v = if low == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if t.starts_with('-') { -v } else { v });
    }
    // a decimal literal: digits, optional point, optional exponent
    let clean = remove_underscores(t)?;
    let c = clean.strip_prefix(['+', '-']).unwrap_or(&clean);
    let cb = c.as_bytes();
    let mut i = 0;
    let mut nd = 0;
    while i < cb.len() && cb[i].is_ascii_digit() { i += 1; nd += 1; }
    if i < cb.len() && cb[i] == b'.' {
        i += 1;
        while i < cb.len() && cb[i].is_ascii_digit() { i += 1; nd += 1; }
    }
    if nd == 0 { return None; }
    if i < cb.len() && (cb[i] == b'e' || cb[i] == b'E') {
        i += 1;
        if i < cb.len() && (cb[i] == b'+' || cb[i] == b'-') { i += 1; }
        let s0 = i;
        while i < cb.len() && cb[i].is_ascii_digit() { i += 1; }
        if i == s0 { return None; }
    }
    if i != cb.len() { return None; }
    clean.parse::<f64>().ok()
}

/// `str(int(s))` for a str: `None` where Python raises ValueError.
pub(crate) fn py_int_str(s: &str) -> Option<String> {
    let t = py_strip(s);
    let neg = t.starts_with('-');
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if body.is_empty() || !body.bytes().all(|c| c.is_ascii_digit() || c == b'_') { return None; }
    let d = remove_underscores(body)?;
    let d = d.trim_start_matches('0');
    if d.is_empty() { return Some("0".into()); }
    Some(if neg { format!("-{d}") } else { d.to_string() })
}

/// `repr()` of a Python str (the quote chosen as Python does; control characters and
/// U+0080..U+00A0 escaped; other characters, as most are printable, kept).
pub fn py_repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::new();
    o.push(q);
    for ch in s.chars() {
        match ch {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => { o.push('\\'); o.push(c); }
            c if (c as u32) < 0x20 || (0x7f..=0xa0).contains(&(c as u32)) || c == '\u{ad}' => o.push_str(&format!("\\x{:02x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}
