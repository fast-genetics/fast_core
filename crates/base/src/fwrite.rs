// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! How data.table 1.18.6.1's `fwrite` writes a double (`writeFloat64` of src/fwrite.c): 15
//! significant digits from its tables of powers of two (`fwriteLookups.h`, in
//! `fwrite_tables.rs`), in decimal or scientific notation by the width each would take, with
//! the options `na`, `dec`, `scipen` and `forceDecimal`.
//!
//! What `fwrite` writes is not always R's text of the number: the digits come from
//! `(1 + fraction) * expsig[exponent]` in double, which is not always the correctly rounded
//! value, and a subnormal number is written as if its exponent were that of 2^-1023 (data.table
//! takes the implicit leading 1 of a normal number for it too).

include!("fwrite_tables.rs");

/// The options of `fwrite` that change how a double is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteOptions {
    /// The text of NA and NaN (`na`, "" by default).
    pub na: String,
    /// The decimal separator (`dec`, '.' by default).
    pub dec: u8,
    /// `scipen` (`getOption("scipen", 0L)` by default, as an integer).
    pub scipen: i32,
    /// `forceDecimal` (FALSE by default): a whole number gets the separator.
    pub force_decimal: bool,
}

impl Default for WriteOptions {
    fn default() -> Self { WriteOptions { na: String::new(), dec: b'.', scipen: 0, force_decimal: false } }
}

const NUM_SF: i32 = 15;
const SIZE_SF: f64 = 1e15;

/// The text `fwrite` writes for the double `x`. `dec` must be an ASCII character.
pub fn write_double(x: f64, o: &WriteOptions) -> String {
    assert!(o.dec.is_ascii(), "fwrite: dec must be an ASCII character");
    let mut out: Vec<u8> = Vec::with_capacity(24);
    if !x.is_finite() {
        if x.is_nan() { return o.na.clone(); }
        if x < 0.0 { out.push(b'-'); }
        out.extend_from_slice(b"Inf");
    } else if x == 0.0 {
        out.push(b'0');
        if o.force_decimal { out.push(o.dec); }
    } else {
        let mut x = x;
        if x < 0.0 { out.push(b'-'); x = -x; }
        let u = x.to_bits();
        let fraction = u & 0xF_FFFF_FFFF_FFFF;
        let exponent = ((u >> 52) & 0x7FF) as usize;
        // the sum of 2^-(1..52) over the bits of the fraction, from the smallest: exact
        let acc = fraction as f64 / (1u64 << 52) as f64;
        let mut y = (1.0 + acc) * f64::from_bits(EXPSIG[exponent]);
        let mut exp = EXPPOW[exponent] as i32;
        if y >= 9.99999999999999 { y /= 10.0; exp += 1; }
        let mut l = (y * SIZE_SF) as u64;
        if l % 10 >= 5 { l += 10; }
        l /= 10;
        if l == 0 {
            // not reached: y is at least 1
            if out.last() == Some(&b'-') { out.pop(); }
            out.push(b'0');
            if o.force_decimal { out.push(o.dec); }
        } else {
            let mut trail_zero = 0;
            while l % 10 == 0 { l /= 10; trail_zero += 1; }
            let mut sf = NUM_SF - trail_zero;
            if sf == 0 { sf = 1; exp += 1; }
            let mut dr = sf - exp - 1;
            let mut width;
            let mut dl0 = 0;
            if dr <= 0 { dl0 = -dr; dr = 0; width = sf + dl0; }
            else if sf > dr { width = sf + 1; }
            else { dl0 = 1; width = dr + 1 + dl0; }
            let is_whole = dr == 0 && dl0 >= 0;
            if o.force_decimal && is_whole { width += 1; }
            let limit = sf as i64 + (sf > 1) as i64 + 2 + if exp.abs() > 99 { 3 } else { 2 } + o.scipen as i64;
            if width as i64 <= limit {
                // decimal: filled from the right, as the original fills its buffer
                let mut f = vec![0u8; width as usize];
                let mut k = width as usize;
                let mut put = |c: u8| { k -= 1; f[k] = c; };
                if dr > 0 {
                    while dr > 0 && sf > 0 { put(b'0' + (l % 10) as u8); l /= 10; dr -= 1; sf -= 1; }
                    while dr > 0 { put(b'0'); dr -= 1; }
                    put(o.dec);
                } else if o.force_decimal && is_whole {
                    put(o.dec);
                }
                while dl0 > 0 { put(b'0'); dl0 -= 1; }
                while sf > 0 { put(b'0' + (l % 10) as u8); l /= 10; sf -= 1; }
                out.extend_from_slice(&f);
            } else {
                // scientific
                let mut digits = vec![0u8; sf as usize];
                for d in digits.iter_mut().rev() { *d = b'0' + (l % 10) as u8; l /= 10; }
                out.push(digits[0]);
                if sf > 1 { out.push(o.dec); out.extend_from_slice(&digits[1..]); }
                out.push(b'e');
                if exp < 0 { out.push(b'-'); exp = -exp; } else { out.push(b'+'); }
                if exp < 100 {
                    out.push(b'0' + (exp / 10) as u8);
                    out.push(b'0' + (exp % 10) as u8);
                } else {
                    out.push(b'0' + (exp / 100) as u8);
                    out.push(b'0' + ((exp / 10) % 10) as u8);
                    out.push(b'0' + (exp % 10) as u8);
                }
            }
        }
    }
    String::from_utf8(out).expect("ASCII, or the bytes of `na` and `dec`")
}
