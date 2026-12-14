// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! libstdc++'s conversions of text to numbers in the C locale, as a program compiled with g++ 13
//! and run with the libstdc++ of GCC 14.2 on glibc 2.39 has them (Ubuntu 24.04):
//!
//! * [`stod`], [`stoi`]: `std::stod(s)` and `std::stoi(s)` (`__stoa` over `strtod` and
//!   `strtol`): `invalid_argument` when nothing is converted, `out_of_range` when `errno` is
//!   `ERANGE` (an overflow, and also a result that is tiny and inexact: see
//!   [`crate::glibc::strtod`]) or, for `stoi`, the value is outside `int`.
//! * [`Istream`]: `std::istringstream` with `>>` into `double`, `int`, `unsigned short` and
//!   `std::string`: the sentry (white space skipped; at the end, `eofbit | failbit` and the variable
//!   untouched), `num_get`'s collection of the characters of a number (`_M_extract_float`,
//!   `_M_extract_int`), and what it stores on a failure (0, or the largest or smallest value on an
//!   overflow, with `failbit`). Once the stream has failed, an extraction changes nothing.
use crate::glibc;

/// The exceptions of `std::stod` and `std::stoi`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoError {
    /// `std::invalid_argument`
    InvalidArgument,
    /// `std::out_of_range`
    OutOfRange,
}

/// `std::stod(s)`.
pub fn stod(s: impl AsRef<[u8]>) -> Result<f64, StoError> {
    let r = glibc::strtod(s);
    if r.consumed == 0 {
        Err(StoError::InvalidArgument)
    } else if r.erange {
        Err(StoError::OutOfRange)
    } else {
        Ok(r.value)
    }
}

/// `std::stoi(s)` (base 10).
pub fn stoi(s: impl AsRef<[u8]>) -> Result<i32, StoError> {
    let r = glibc::strtol(s);
    if r.consumed == 0 {
        Err(StoError::InvalidArgument)
    } else if r.erange || r.value < i32::MIN as i64 || r.value > i32::MAX as i64 {
        Err(StoError::OutOfRange)
    } else {
        Ok(r.value as i32)
    }
}

fn is_space(c: u8) -> bool { matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') }

/// `std::istringstream` over bytes, for `>>`.
#[derive(Clone, Debug)]
pub struct Istream<'a> {
    buf: &'a [u8],
    pos: usize,
    eof: bool,
    fail: bool,
}

impl<'a> Istream<'a> {
    pub fn new(buf: &'a [u8]) -> Self { Istream { buf, pos: 0, eof: false, fail: false } }
    /// `good()`
    pub fn good(&self) -> bool { !self.eof && !self.fail }
    /// `eof()`
    pub fn eof(&self) -> bool { self.eof }
    /// `fail()` (`badbit` is never set here)
    pub fn fail(&self) -> bool { self.fail }
    /// characters taken so far
    pub fn consumed(&self) -> usize { self.pos }

    /// The sentry: false (and `failbit`) if the stream is not good or nothing but white space
    /// is left (then `eofbit` too).
    fn sentry(&mut self) -> bool {
        if !self.good() {
            self.fail = true;
            return false;
        }
        while self.pos < self.buf.len() && is_space(self.buf[self.pos]) {
            self.pos += 1;
        }
        if self.pos == self.buf.len() {
            self.eof = true;
            self.fail = true;
            return false;
        }
        true
    }

    fn peek(&self) -> Option<u8> { self.buf.get(self.pos).copied() }

    /// `>> double`.
    pub fn read_f64(&mut self, v: &mut f64) {
        if !self.sentry() {
            return;
        }
        // _M_extract_float, "C" locale
        let mut x = String::new();
        if let Some(c) = self.peek() {
            if c == b'+' || c == b'-' {
                x.push(c as char);
                self.pos += 1;
            }
        }
        let mut found_mantissa = false;
        while let Some(c) = self.peek() {
            if c == b'0' {
                if !found_mantissa {
                    x.push('0');
                    found_mantissa = true;
                }
                self.pos += 1;
            } else {
                break;
            }
        }
        let (mut found_dec, mut found_sci) = (false, false);
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                x.push(c as char);
                found_mantissa = true;
            } else if c == b'.' && !found_dec && !found_sci {
                x.push('.');
                found_dec = true;
            } else if (c == b'e' || c == b'E') && !found_sci && found_mantissa {
                x.push('e');
                found_sci = true;
                self.pos += 1;
                match self.peek() {
                    Some(s) if s == b'+' || s == b'-' => x.push(s as char),
                    Some(_) => continue,
                    None => break,
                }
            } else {
                break;
            }
            self.pos += 1;
        }
        if self.pos == self.buf.len() {
            self.eof = true;
        }
        // __convert_to_v: strtod must take the whole text
        let r = glibc::strtod(x.as_bytes());
        if r.consumed == 0 || r.consumed != x.len() {
            *v = 0.0;
            self.fail = true;
        } else if r.value == f64::INFINITY {
            *v = f64::MAX;
            self.fail = true;
        } else if r.value == f64::NEG_INFINITY {
            *v = f64::MIN;
            self.fail = true;
        } else {
            *v = r.value;
        }
    }

    /// `_M_extract_int` in base 10 for a type whose largest value is `max` (and, if signed,
    /// whose smallest is `-max - 1`): the value as i128, or the failure.
    fn extract_int(&mut self, signed: bool, max: u128) -> (i128, bool) {
        let mut neg = false;
        if let Some(c) = self.peek() {
            if c == b'+' || c == b'-' {
                neg = c == b'-';
                self.pos += 1;
            }
        }
        let mut found_zero = false;
        let mut sep_pos = 0usize;
        while let Some(c) = self.peek() {
            if c == b'0' {
                found_zero = true;
                sep_pos += 1;
                self.pos += 1;
            } else {
                break;
            }
        }
        let lim: u128 = if neg && signed { max + 1 } else { max };
        let smax = lim / 10;
        let mut result: u128 = 0;
        let mut overflow = false;
        while let Some(c) = self.peek() {
            if !c.is_ascii_digit() {
                break;
            }
            let d = (c - b'0') as u128;
            if result > smax {
                overflow = true;
            } else {
                result *= 10;
                overflow |= result > lim - d;
                result += d;
                sep_pos += 1;
            }
            self.pos += 1;
        }
        if self.pos == self.buf.len() {
            self.eof = true;
        }
        if sep_pos == 0 && !found_zero {
            return (0, true);
        }
        if overflow {
            return (if neg && signed { -(max as i128) - 1 } else { max as i128 }, true);
        }
        (if neg { -(result as i128) } else { result as i128 }, false)
    }

    /// `>> int` (read as a `long`, then checked against the range of `int`).
    pub fn read_i32(&mut self, v: &mut i32) {
        if !self.sentry() {
            return;
        }
        let (l, f) = self.extract_int(true, i64::MAX as u128);
        let mut fail = f;
        *v = if l < i32::MIN as i128 {
            fail = true;
            i32::MIN
        } else if l > i32::MAX as i128 {
            fail = true;
            i32::MAX
        } else {
            l as i32
        };
        self.fail |= fail;
    }

    /// `>> unsigned short`: a minus sign is accepted and the value taken modulo 2^16.
    pub fn read_u16(&mut self, v: &mut u16) {
        if !self.sentry() {
            return;
        }
        let (l, f) = self.extract_int(false, u16::MAX as u128);
        *v = (l as i64) as u16;
        self.fail |= f;
    }

    /// `>> std::string`: the characters up to the next white space or the end.
    pub fn read_string(&mut self, v: &mut Vec<u8>) {
        if !self.sentry() {
            return;
        }
        v.clear();
        while let Some(c) = self.peek() {
            if is_space(c) {
                break;
            }
            v.push(c);
            self.pos += 1;
        }
        if self.pos == self.buf.len() {
            self.eof = true;
        }
    }
}
