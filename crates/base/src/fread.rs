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

// ---------------------------------------------------------------------------------------------
// a file of one name per line

/// Why [`one_character_column`] returns no names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ColumnError {
    /// `fread` stops with this message.
    Stop(String),
    /// The file holds what `fread` reads by rules that are not ported here: a character it
    /// may take as a separator (`,`, `|`, `;`, a tab, a space within a name), a quote, a
    /// control character, a carriage return within a line, an encoding other than UTF-8.
    NotPorted(String),
}

impl std::fmt::Display for ColumnError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self { ColumnError::Stop(m) => write!(f, "{m}"), ColumnError::NotPorted(m) => write!(f, "{m}: not ported") }
    }
}

/// `fread(file, header = FALSE, colClasses = "character")[[1]]` of the bytes of a file that
/// holds one name per line, as data.table reads it (only `V1_18_6_1` is held against its
/// original; `V1_14_10` is `NotPorted`). `None` is NA. What fread does, and is done here:
///
/// * a UTF-8 byte order mark at the start is skipped, and NUL or Ctrl-Z bytes at the end;
/// * a line ends with a line feed, with any carriage returns before and after it; a carriage
///   return alone ends a line only in a file that has more of those than line feeds;
/// * blank lines before the first name are skipped; whitespace after the last line end is
///   dropped; every other line is a name, a blank one or one of spaces the empty name "";
/// * spaces around a name are dropped; `NA` is NA;
/// * an empty file gives no names (R warns and returns a table without columns); a file of
///   whitespace stops.
///
/// In a file whose lines end in carriage returns alone, a blank line before the first name is
/// not skipped, and fread stops with its internal error "first non-empty row should always be
/// at least one field"; so does this.
///
/// `NotPorted`: a character fread may take as a separator (`,` `|` `;`, a tab, a space within
/// a name), a quote, a control character, a carriage return within a line, names that are not
/// UTF-8, files in GB-18030.
pub fn one_character_column(text: &[u8], version: Version) -> Result<Vec<Option<String>>, ColumnError> {
    let not = |m: &str| Err(ColumnError::NotPorted(m.to_string()));
    if version != Version::V1_18_6_1 { return not("fread of version 1.14.10 of a file of names"); }
    if text.is_empty() { return Ok(Vec::new()); }
    // [3] the byte order mark, and the last bytes
    let mut s = text;
    if s.starts_with(b"\xEF\xBB\xBF") { s = &s[3..]; }
    else if s.starts_with(b"\x84\x31\x95\x33") { return not("a file in GB-18030"); }
    else if s.len() >= 2 && (s[0] as i8 as i32) + (s[1] as i8 as i32) == -3 {
        return Err(ColumnError::Stop("File is encoded in UTF-16, this encoding is not supported by fread(). Please recode the file to UTF-8.".into()));
    }
    if let Some(&c) = s.last() { if c == 0x1A || c == 0 { while s.last() == Some(&c) { s = &s[..s.len() - 1]; } } }
    if s.is_empty() { return Err(ColumnError::Stop("Input is empty or only contains BOM or terminal control characters".into())); }
    if s.iter().any(|&c| c < 0x20 && c != b'\n' && c != b'\r') { return not("a control character in a file of names"); }
    // [4] which line ends: carriage returns alone, or line feeds (in the first 100,000 bytes)
    let (mut r_only, mut with_n) = (0usize, 0usize);
    let sample = &s[..s.len().min(100_000)];
    let mut p = 0;
    while p < sample.len() {
        if sample[p] == b'\r' {
            while p < sample.len() && sample[p] == b'\r' { p += 1; }
            if p < sample.len() && sample[p] == b'\n' { with_n += 1; p += 1; } else { r_only += 1; }
        } else if sample[p] == b'\n' { with_n += 1; p += 1; } else { p += 1; }
    }
    let one_r = r_only > with_n;
    // the end of the data: the last line end, where only whitespace follows it
    let mut data = s.to_vec();
    let mut end = data.len();
    let last = if one_r { data.iter().rposition(|&c| c == b'\r') } else {
        data.iter().rposition(|&c| c == b'\n').map(|mut k| { while k > 0 && data[k - 1] == b'\r' { k -= 1; } k })
    };
    let mut replaced = false;
    if let Some(k) = last { if data[k + 1..].iter().all(|c| c.is_ascii_whitespace()) { end = k; replaced = true; } }
    // [5] blank input at the start: to the start of the line of the first other character
    let (mut p, mut start) = (0usize, 0usize);
    while p < end && data[p].is_ascii_whitespace() { if data[p] == b'\n' { start = p + 1; } p += 1; }
    if p >= end { return Err(ColumnError::Stop("Input is either empty, fully whitespace, or skip has been set after the last non-whitespace.".into())); }
    // with carriage returns alone, a blank line at the start is not skipped (only a line feed
    // moves the start), and the first separator tried finds no field in it
    if one_r && data[start..p].contains(&b'\r') {
        return Err(ColumnError::Stop("Internal error in freadMain: first non-empty row should always be at least one field; , 0. Please report to the data.table issues tracker".into()));
    }
    // [6] in a file of one column a blank line before the last line end is a name: that line
    // end comes back
    if replaced && (data[end - 1] == b'\n' || data[end - 1] == b'\r') {
        data[end] = if one_r { b'\r' } else { b'\n' };
        end += 1;
    }
    let at = |q: usize| if q < end { data[q] } else { 0 };
    // eol(): the length of the line end at q, if one starts there
    let eol = |q: usize| -> Option<usize> {
        let mut r = q;
        while at(r) == b'\r' { r += 1; }
        if at(r) == b'\n' {
            while at(r + 1) == b'\r' { r += 1; }
            return Some(r + 1 - q);
        }
        if one_r && at(q) == b'\r' { Some(1) } else { None }
    };
    // the lines: one name each, up to the end of the data
    let mut names = Vec::new();
    let mut p = start;
    while p < end {
        let from = p;
        let mut l = None;
        while p < end {
            if data[p] == b'\n' || data[p] == b'\r' {
                match eol(p) { Some(k) => { l = Some(k); break; } None => return not("a carriage return within a line") }
            }
            p += 1;
        }
        let mut line = &data[from..p];
        if line.contains(&b'\t') { return not("a tab in a file of names"); }
        while line.first() == Some(&b' ') { line = &line[1..]; }
        while line.last() == Some(&b' ') { line = &line[..line.len() - 1]; }
        if line.iter().any(|c| matches!(c, b',' | b'|' | b';' | b' ' | b'"')) { return not("a separator or a quote in a name"); }
        names.push(if line == b"NA" { None } else {
            match std::str::from_utf8(line) { Ok(t) => Some(t.to_string()), Err(_) => return not("a name that is not UTF-8") }
        });
        if let Some(k) = l { p += k; }
    }
    Ok(names)
}
