// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! How data.table's `fread` turns decimal text into a double (`parse_double_regular_core` of
//! src/fread.c), for the two versions the tools reproduce. Both read up to 18 significant
//! digits into a 64-bit integer and scale it by a power of ten in `long double` (80 bits on
//! x86-64, `F80` here); they differ in the scaling, which data.table changed (its issue #4461):
//!
//! * 1.14.10 multiplies by a table of `1.0E-300L` to `1.0E300L`;
//! * 1.18.6.1 divides by 10^k for a negative exponent, from a table of `1.0E0L` to `1.0E300L`.
//!
//! The tables are the constants as GCC stores them (`fread_tables.rs`). Only the "regular"
//! form `[+|-] (NNN|NNN.|.MMM|NNN.MMM) [(E|e) [+|-] EEE]` is read; `fread` reads other text
//! (NA, Inf, hexadecimal) with other parsers, which are not here. `keepLeadingZeros` is false.
use crate::f80::F80;

include!("fread_tables.rs");

/// The data.table version whose scaling is reproduced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Version { V1_14_10, V1_18_6_1 }

fn pow10(v: Version, i: usize) -> F80 {
    let (m, se) = match v { Version::V1_14_10 => POW10_1_14_10[i], Version::V1_18_6_1 => POW10_1_18_6_1[i] };
    F80::from_x87(m, se)
}

/// `parse_double_regular_core` on the bytes of a field, with `dec` the decimal separator: the
/// double and the number of bytes read, or None where `fread` gives NA_FLOAT64 (and moves on
/// to its other parsers). The caller checks that the whole field was read, as `fread` does.
pub fn parse_double_regular(text: &[u8], dec: u8, version: Version) -> Option<(f64, usize)> {
    const FLOAT_MAX_DIGITS: i32 = 18;
    let at = |i: usize| -> u8 { text.get(i).copied().unwrap_or(0) };
    let digit = |c: u8| -> Option<u64> { if c.is_ascii_digit() { Some((c - b'0') as u64) } else { None } };
    let mut ch = 0usize;
    let neg = at(ch) == b'-';
    if neg || at(ch) == b'+' { ch += 1; }
    let start = ch;
    let mut acc: u64 = 0;
    let mut e: i32 = 0;
    while at(ch) == b'0' { ch += 1; }
    let mut sflimit = FLOAT_MAX_DIGITS;
    while let Some(d) = digit(at(ch)) {
        if sflimit == 0 { break; }
        acc = 10 * acc + d;
        sflimit -= 1;
        ch += 1;
    }
    if sflimit == 0 && digit(at(ch)).is_some() {
        while digit(at(ch)).is_some() { ch += 1; e += 1; }
        if at(ch) != dec && at(ch) != b'e' && at(ch) != b'E' { return None; }
    }
    if at(ch) == dec {
        ch += 1;
        if at(ch) == b'0' && acc == 0 {
            let mut k = 0;
            while at(ch + k) == b'0' { k += 1; }
            ch += k;
            e = -(k as i32);
        }
        let mut k = 0;
        while let Some(d) = digit(at(ch + k)) {
            if sflimit == 0 { break; }
            acc = 10 * acc + d;
            k += 1;
            sflimit -= 1;
        }
        ch += k;
        e -= k as i32;
        if sflimit == 0 { while digit(at(ch)).is_some() { ch += 1; } }
        if ch == start + 1 { return None; }
    } else if ch == start {
        return None;
    }
    if at(ch) == b'E' || at(ch) == b'e' {
        if ch == start { return None; }
        let eneg = at(ch + 1) == b'-';
        ch += 1 + eneg as usize + (at(ch + 1) == b'+') as usize;
        let mut big_e: i32;
        if let Some(d) = digit(at(ch)) {
            big_e = d as i32;
            ch += 1;
            if let Some(d) = digit(at(ch)) {
                big_e = big_e * 10 + d as i32;
                ch += 1;
                if let Some(d) = digit(at(ch)) { big_e = big_e * 10 + d as i32; ch += 1; }
            }
        } else {
            return None;
        }
        e += if eneg { -big_e } else { big_e };
    }
    if !(-350..=350).contains(&e) { return None; }
    let mut r = F80::from_u64(acc);
    if !(-300..=300).contains(&e) {
        let extra = if e < 0 { e + 300 } else { e - 300 };
        r = match version {
            Version::V1_14_10 => r.mul(pow10(version, (extra + 300) as usize)),
            Version::V1_18_6_1 => if extra < 0 { r.div(pow10(version, (-extra) as usize)) } else { r.mul(pow10(version, extra as usize)) },
        };
        e -= extra;
    }
    r = match version {
        Version::V1_14_10 => r.mul(pow10(version, (e + 300) as usize)),
        Version::V1_18_6_1 => if e < 0 { r.div(pow10(version, (-e) as usize)) } else { r.mul(pow10(version, e as usize)) },
    };
    Some(((if neg { r.neg() } else { r }).to_f64(), ch))
}
