// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What the R package Matrix 1.7-6 (Douglas Bates, Martin Maechler, Mikael Jagan;
//! GPL-2.0-or-later) does around CHOLMOD under R 4.5.2, for a sparse symmetric matrix of
//! doubles, in the steps a program takes from a file to a solution:
//!
//! * [`read_mm`]: `readMM` of a MatrixMarket file in coordinate form. The numbers are read by
//!   R's `scan`, which is not correctly rounded: it accumulates the digits in a `long double`
//!   and scales by a power of ten ([`parse_real`], `R_strtod` of R's `arithmetic.c`).
//! * [`read_mm_scan`]: the same for any file, also one that is cut short, longer than its
//!   header says, or holds NA, `NaN` or `Inf`: R's matrix or its stop, with R's warnings.
//! * [`SymCsc::from_triplets`]: a `dsTMatrix` to a `dsCMatrix` (`tsort` of Matrix's
//!   `coerce.c`): entries of the same place are added in the order of the triplets, zeros stay.
//! * [`SymCsc::subset`]: `x[i, i]` (`CsparseMatrix_subscript_2ary`), [`SymCsc::t`]: `t(x)`,
//!   [`SymCsc::diag`] and [`SymCsc::with_diag`]: `diag(x)` and `diag(x) <- value`. A product
//!   with a number keeps the entries and their order (the caller multiplies `x`).
//! * [`Solver`]: `solve(a, b, sparse = TRUE)` of a `dsCMatrix` `a` and a dense `b`:
//!   `Cholesky(a, perm = TRUE, LDL = TRUE, super = FALSE)` and `cholmod_spsolve`
//!   ([`crate::v520`]). The factor is kept: one analysis and factorisation, then any number
//!   of solves without allocation. Where the factorisation meets a pivot of exactly zero, R
//!   goes on to a sparse LU factorisation; that one is not here, and the error is returned.
//! * [`dot_sparse`]: `t(g) %*% x` of a dense `g` and the sparse solution `x`
//!   (`cholmod_sdmult`).
//!
//! The answer key is `tests/fixtures/{solve,pipe,tsort,readmm,readmm_bad}.txt`, made by
//! `validation/cholmod/make_key.R`, and `tests/fixtures/readmm_scan.txt`, made by
//! `validation/cholmod/make_key_scan.R`.
use crate::v520::{analyze, Error, Factor, Sym};
use fast_base::f80::F80;

fn invalid<T>(m: impl Into<String>) -> Result<T, Error> { Err(Error::Invalid(m.into())) }

// ---------------------------------------------------------------------------------------------
// numbers as scan() reads them

/// A decimal number as R 4.5.2's `scan()` reads it into a double (`R_strtod5` with the
/// decimal point `.`): an optional sign, digits with an optional point, an optional
/// exponent. `None` for anything else, also for the words R accepts beside these (`NA`,
/// `Inf`, `NaN`, hexadecimal numbers), which are not held against R here.
pub fn parse_real(tok: &[u8]) -> Option<f64> {
    let mut p = 0usize;
    let at = |p: usize| tok.get(p).copied().unwrap_or(0);
    let mut neg = false;
    match at(p) { b'-' => { neg = true; p += 1; } b'+' => p += 1, _ => {} }
    if tok.len() > p + 2 && at(p) == b'0' && (at(p + 1) == b'x' || at(p + 1) == b'X') { return None; }
    let ten = F80::from_u64(10);
    let mut ans = F80::ZERO;
    let mut ndigits = 0i64;
    let mut expn = 0i64;
    while at(p).is_ascii_digit() {
        ans = ten.mul(ans).add(F80::from_u64((at(p) - b'0') as u64));
        p += 1;
        ndigits += 1;
    }
    if at(p) == b'.' {
        p += 1;
        while at(p).is_ascii_digit() {
            ans = ten.mul(ans).add(F80::from_u64((at(p) - b'0') as u64));
            p += 1;
            ndigits += 1;
            expn -= 1;
        }
    }
    if ndigits == 0 { return None; }
    if at(p) == b'e' || at(p) == b'E' {
        p += 1;
        let mut expsign = 1i64;
        match at(p) { b'-' => { expsign = -1; p += 1; } b'+' => p += 1, _ => {} }
        let mut n = 0i64;
        let mut nd = 0;
        while at(p).is_ascii_digit() {
            n = if n < 9999 { n * 10 + (at(p) - b'0') as i64 } else { n };
            p += 1;
            nd += 1;
        }
        if nd == 0 { return None; }
        expn += expsign * n;
    }
    if p != tok.len() { return None; }
    if expn + ndigits < -300 {
        for _ in 0..ndigits { ans = ans.div(ten); }
        expn += ndigits;
    }
    // fac: a power of ten by squaring, in long double
    let power = |mut n: i64, divide: bool| -> F80 {
        let mut p10 = ten;
        let mut fac = F80::from_u64(1);
        while n != 0 {
            if n & 1 == 1 { fac = if divide { fac.div(p10) } else { fac.mul(p10) }; }
            n >>= 1;
            if n != 0 { p10 = p10.mul(p10); }
        }
        fac
    };
    if expn < -307 {
        ans = ans.mul(power(-expn, true));
    } else if expn < 0 {
        ans = ans.div(power(-expn, false));
    } else if !ans.is_zero() {
        ans = ans.mul(power(expn, false));
    }
    if ans.gt(F80::from_f64(f64::MAX)) { return Some(if neg { f64::NEG_INFINITY } else { f64::INFINITY }); }
    let v = ans.to_f64();
    Some(if neg { -v } else { v })
}

/// An integer as `scan()` reads it (`strtol` in base 10 of the whole field).
fn parse_int(tok: &[u8]) -> Option<i64> {
    let s = std::str::from_utf8(tok).ok()?;
    let d = s.strip_prefix(['+', '-']).unwrap_or(s);
    if d.is_empty() || !d.bytes().all(|c| c.is_ascii_digit()) { return None; }
    let v: i64 = s.strip_prefix('+').unwrap_or(s).parse().ok()?;
    if v.abs() > i32::MAX as i64 { return None; }
    Some(v)
}

// ---------------------------------------------------------------------------------------------
// readMM

/// What `readMM` returns for a file in coordinate form with real or integer elements: a
/// `dsTMatrix` with `uplo = "L"` when the file says `symmetric`, a `dgTMatrix` when it says
/// `general`. The indices are counted from 0, the entries in the order of the file.
#[derive(Debug, Clone, PartialEq)]
pub struct Triplets {
    pub nrow: usize,
    pub ncol: usize,
    pub symmetric: bool,
    pub i: Vec<usize>,
    pub j: Vec<usize>,
    pub x: Vec<f64>,
}

/// The fields of a file as `scan()` takes them, one at a time.
struct Fields<'a> { s: &'a [u8], at: usize }
impl<'a> Fields<'a> {
    /// The next field; with `comments`, a `%` ends the line (`comment.char = "%"`).
    fn next(&mut self, comments: bool) -> Option<&'a [u8]> {
        loop {
            while self.at < self.s.len() && self.s[self.at].is_ascii_whitespace() { self.at += 1; }
            if self.at >= self.s.len() { return None; }
            if comments && self.s[self.at] == b'%' {
                while self.at < self.s.len() && self.s[self.at] != b'\n' { self.at += 1; }
                continue;
            }
            let from = self.at;
            while self.at < self.s.len() && !self.s[self.at].is_ascii_whitespace() && !(comments && self.s[self.at] == b'%') { self.at += 1; }
            return Some(&self.s[from..self.at]);
        }
    }
}

/// `Matrix::readMM(file)` of the text of a file. An `Err` holds R's message where R stops
/// with one. Not read here, though R reads them: the `array` representation and `pattern`
/// and `complex` elements.
pub fn read_mm(text: &[u8]) -> Result<Triplets, Error> {
    let mut f = Fields { s: text, at: 0 };
    let word = |f: &mut Fields| -> String { String::from_utf8_lossy(f.next(false).unwrap_or(b"")).into_owned() };
    if word(&mut f) != "%%MatrixMarket" { return invalid("file is not a MatrixMarket file"); }
    let typ = word(&mut f).to_lowercase();
    if typ != "matrix" { return invalid(format!("type '{typ}' not recognized")); }
    let repr = word(&mut f).to_lowercase();
    if repr != "coordinate" && repr != "array" { return invalid(format!("representation '{repr}' not recognized")); }
    let elt = word(&mut f).to_lowercase();
    if !["real", "complex", "integer", "pattern"].contains(&elt.as_str()) { return invalid(format!("element type '{elt}' not recognized")); }
    let sym = word(&mut f).to_lowercase();
    if !["general", "symmetric", "skew-symmetric", "hermitian"].contains(&sym.as_str()) { return invalid(format!("symmetry form '{sym}' not recognized")); }
    let int = |t: Option<&[u8]>| -> Result<i64, Error> {
        let t = t.ok_or_else(|| Error::Invalid("the file ends before the size of the matrix".into()))?;
        parse_int(t).ok_or_else(|| Error::Invalid(format!("scan() expected 'an integer', got '{}'", String::from_utf8_lossy(t))))
    };
    let nr = int(f.next(true))?;
    let nc = int(f.next(false))?;
    let nz = int(f.next(false))?;
    if repr != "coordinate" || (elt != "real" && elt != "integer") { return invalid(format!("readMM of the representation '{repr}' with elements '{elt}' is not ported")); }
    if nr < 0 || nc < 0 || nz < 0 { return invalid("a negative size"); }
    let (mut i, mut j, mut x) = (Vec::with_capacity(nz as usize), Vec::with_capacity(nz as usize), Vec::with_capacity(nz as usize));
    let mut raw: Vec<(i64, i64)> = Vec::with_capacity(nz as usize);
    for _ in 0..nz {
        let Some(ti) = f.next(false) else { break };
        let a = int(Some(ti))?;
        let (Some(tj), Some(tx)) = (f.next(false), f.next(false)) else { return invalid("the file ends within an entry"); };
        let b = int(Some(tj))?;
        let v = parse_real(tx).ok_or_else(|| Error::Invalid(format!("scan() expected 'a real', got '{}'", String::from_utf8_lossy(tx))))?;
        raw.push((a, b));
        x.push(v);
    }
    if raw.iter().any(|&(a, _)| a < 1 || a > nr) { return invalid(format!("readMM(): row indices 'i' are not in 1:nrow[={nr}]")); }
    if raw.iter().any(|&(_, b)| b < 1 || b > nc) { return invalid(format!("readMM(): column indices 'j' are not in 1:ncol[={nc}]")); }
    for &(a, b) in &raw { i.push(a as usize - 1); j.push(b as usize - 1); }
    match sym.as_str() {
        "general" => Ok(Triplets { nrow: nr as usize, ncol: nc as usize, symmetric: false, i, j, x }),
        "symmetric" => {
            // new("dsTMatrix", uplo = "L", ...) and its validity
            if nr != nc { return invalid("invalid class \u{201c}dsTMatrix\u{201d} object: Dim[1] != Dim[2] (matrix is not square)"); }
            if i.iter().zip(&j).any(|(a, b)| a < b) { return invalid("invalid class \u{201c}dsTMatrix\u{201d} object: uplo=\"L\" but there are entries above the diagonal"); }
            Ok(Triplets { nrow: nr as usize, ncol: nc as usize, symmetric: true, i, j, x })
        }
        "skew-symmetric" => invalid("symmetry form 'skew-symmetric' not yet implemented for reading"),
        _ => invalid("symmetry form 'hermitian' not yet implemented for reading"),
    }
}

// ---------------------------------------------------------------------------------------------
// readMM of any file, damaged ones too

/// What [`read_mm_scan`] returns: the matrix, or R's message where `readMM` stops, and the
/// warnings R gives on the way, in its order (also before a stop).
#[derive(Debug, Clone, PartialEq)]
pub struct MmScan {
    pub result: Result<Triplets, Error>,
    pub warnings: Vec<String>,
    /// A file of `pattern` elements: R returns an `ngTMatrix` or `nsTMatrix`, which holds no
    /// values; here every entry has the value 1 (what `as(<n..Matrix>, "dMatrix")` gives).
    pub pattern: bool,
}

/// A size of the file: `scan()` returns nothing at the end of the file, NA for `NA`.
#[derive(Clone, Copy, PartialEq)]
enum Size { Missing, Na, Val(i64) }

/// The words of a file as `scan()` with its default separator takes them: spaces, tabs, line
/// feeds and carriage returns separate them.
struct Words<'a> { s: &'a [u8], at: usize }
impl<'a> Words<'a> {
    fn space(c: u8) -> bool { matches!(c, b' ' | b'\t' | b'\n' | b'\r') }
    fn next(&mut self) -> Option<&'a [u8]> {
        while self.at < self.s.len() && Self::space(self.s[self.at]) { self.at += 1; }
        if self.at >= self.s.len() { return None; }
        let from = self.at;
        while self.at < self.s.len() && !Self::space(self.s[self.at]) { self.at += 1; }
        Some(&self.s[from..self.at])
    }
    /// Whether a line ends before the next word.
    fn line_ends_before_next(&self) -> bool {
        let mut k = self.at;
        while k < self.s.len() && Self::space(self.s[k]) {
            if self.s[k] == b'\n' || self.s[k] == b'\r' { return true; }
            k += 1;
        }
        false
    }
    /// One word with `comment.char = "%"`: a `%` ends the word and the rest of its line is a
    /// comment, which `scan()` takes with the word (it reads the separator after a word, and a
    /// comment reads as the end of its line).
    fn next_after_comments(&mut self) -> Option<&'a [u8]> {
        let skip_line = |w: &mut Self| { while w.at < w.s.len() && w.s[w.at] != b'\n' && w.s[w.at] != b'\r' { w.at += 1; } };
        loop {
            while self.at < self.s.len() && Self::space(self.s[self.at]) { self.at += 1; }
            if self.at >= self.s.len() { return None; }
            if self.s[self.at] == b'%' { skip_line(self); continue; }
            break;
        }
        let from = self.at;
        while self.at < self.s.len() && !Self::space(self.s[self.at]) && self.s[self.at] != b'%' { self.at += 1; }
        let word = &self.s[from..self.at];
        let mut k = self.at;
        while k < self.s.len() && (self.s[k] == b' ' || self.s[k] == b'\t') { k += 1; }
        if k < self.s.len() && self.s[k] == b'%' { self.at = k; skip_line(self); }
        Some(word)
    }
}

fn lossy(t: &[u8]) -> String { String::from_utf8_lossy(t).into_owned() }

/// `scan(what = integer())` of one word: `None` for NA.
fn scan_int(t: &[u8]) -> Result<Option<i64>, Error> {
    if t == b"NA" { return Ok(None); }
    parse_int(t).map(Some).ok_or_else(|| Error::Invalid(format!("scan() expected 'an integer', got '{}'", lossy(t))))
}

/// `scan(what = numeric())` of one word (`R_strtod5` without its NA): `NA` is R's NA; `NaN`,
/// `Inf` and `infinity` in any case and with a sign; decimal numbers by [`parse_real`].
fn scan_real(t: &[u8]) -> Result<f64, Error> {
    if t == b"NA" { return Ok(fast_base::NA_REAL); }
    let (neg, rest) = match t.first() { Some(b'-') => (true, &t[1..]), Some(b'+') => (false, &t[1..]), _ => (false, t) };
    // R's NaN times the sign: x86-64 keeps the NaN as it is
    if rest.eq_ignore_ascii_case(b"nan") { return Ok(f64::from_bits(0x7FF8_0000_0000_0000)); }
    if rest.eq_ignore_ascii_case(b"infinity") || rest.eq_ignore_ascii_case(b"inf") { return Ok(if neg { f64::NEG_INFINITY } else { f64::INFINITY }); }
    if rest.len() > 2 && rest[0] == b'0' && (rest[1] == b'x' || rest[1] == b'X') {
        return Err(Error::Invalid(format!("the hexadecimal number '{}': not ported", lossy(t))));
    }
    // R takes white space of Unicode after a number as blank: not ported
    if !t.is_ascii() { return Err(Error::Invalid(format!("the number '{}' with other than ASCII: not ported", lossy(t)))); }
    parse_real(t).ok_or_else(|| Error::Invalid(format!("scan() expected 'a real', got '{}'", lossy(t))))
}

/// `Matrix::readMM(file)` of the text of a file, also of one that is damaged, with the warnings
/// R gives. Unlike [`read_mm`], which stops where R does not, this follows `readMM` and the
/// `scan()` under it word by word:
///
/// * the entries are read as words across lines, as many as the header counts and the rest of
///   the line of the last of them (all of them where the count is 0, negative or NA); entries
///   on later lines are ignored;
/// * a file that ends within an entry gives that entry NA where its words are missing, with
///   `scan()`'s warning "number of items read is not a multiple of the number of columns"; a
///   file with fewer entries than counted gives the warning "readMM(): expected n entries but
///   found only k";
/// * a row or column that is NA or outside the matrix stops (`readMM(): row indices 'i' are
///   not in 1:nrow[=n]`), and where R's test of that is NA (a size that is NA) it stops with
///   "missing value where TRUE/FALSE needed"; a size missing at the end of the file stops
///   with "argument is of length zero";
/// * values are read as `scan()` reads them: [`parse_real`], `NA` as R's NA
///   ([`fast_base::NA_REAL`]), `NaN`, `Inf`, `infinity` in any case;
/// * a `%` starts a comment only before the first size, as `readMM` asks `scan()` for it there.
///
/// A file of `pattern` elements is read as R reads it, with the value 1 for every entry
/// ([`MmScan::pattern`]).
///
/// Not ported, as an `Err` whose message ends in "not ported": hexadecimal numbers, numbers
/// with bytes other than ASCII, quotes in the words of the header, control characters other
/// than tabs and line ends, a file without entries whose dimensions are NA and negative.
pub fn read_mm_scan(text: &[u8]) -> MmScan {
    let (mut warnings, mut pattern) = (Vec::new(), false);
    let result = read_mm_scan_in(text, &mut warnings, &mut pattern);
    MmScan { result, warnings, pattern }
}

fn read_mm_scan_in(text: &[u8], warnings: &mut Vec<String>, pattern: &mut bool) -> Result<Triplets, Error> {
    const ZERO: &str = "argument is of length zero";
    const NA_TEST: &str = "missing value where TRUE/FALSE needed";
    if text.iter().any(|&c| c < 0x20 && !matches!(c, b'\t' | b'\n' | b'\r')) { return invalid("a control character in the file: not ported"); }
    let mut w = Words { s: text, at: 0 };
    // scan1(character()): the words of the header; at the end of the file R compares nothing
    let header = |w: &mut Words, lower: bool| -> Result<String, Error> {
        let t = w.next().ok_or_else(|| Error::Invalid(ZERO.into()))?;
        if t.contains(&b'"') || t.contains(&b'\'') { return invalid(format!("quotes in the header ('{}'): not ported", lossy(t))); }
        let s = lossy(t);
        Ok(if lower { s.to_lowercase() } else { s })
    };
    if header(&mut w, false)? != "%%MatrixMarket" { return invalid("file is not a MatrixMarket file"); }
    let typ = header(&mut w, true)?;
    if typ != "matrix" { return invalid(format!("type '{typ}' not recognized")); }
    let repr = header(&mut w, true)?;
    if repr != "coordinate" && repr != "array" { return invalid(format!("representation '{repr}' not recognized")); }
    let elt = header(&mut w, true)?;
    if !["real", "complex", "integer", "pattern"].contains(&elt.as_str()) { return invalid(format!("element type '{elt}' not recognized")); }
    let sym = header(&mut w, true)?;
    if !["general", "symmetric", "skew-symmetric", "hermitian"].contains(&sym.as_str()) { return invalid(format!("symmetry form '{sym}' not recognized")); }
    let size = |t: Option<&[u8]>| -> Result<Size, Error> {
        match t { None => Ok(Size::Missing), Some(t) => Ok(match scan_int(t)? { None => Size::Na, Some(v) => Size::Val(v) }) }
    };
    let nr = size(w.next_after_comments())?;
    let nc = size(w.next())?;
    let nz = size(w.next())?;
    if repr != "coordinate" { return invalid(format!("'readMM()' is not yet implemented for  representation '{repr}'")); }
    if elt == "complex" { return invalid("element type 'complex' not yet implemented"); }
    *pattern = elt == "pattern";
    // scan(file, nmax = nz, what = list(i = integer(), j = integer(), x = numeric())), without x
    // for a pattern
    let per = if *pattern { 2 } else { 3 };
    // scan() looks at `nmax` where a line ends: it reads on to the end of the line of the last
    // entry counted, and an entry begun there is completed with NA
    let nmax = match nz { Size::Val(k) if k > 0 => Some(k as usize), _ => None };
    let (mut ri, mut rj, mut x): (Vec<Option<i64>>, Vec<Option<i64>>, Vec<f64>) = (Vec::new(), Vec::new(), Vec::new());
    let mut words = 0usize;
    loop {
        if nmax.is_some_and(|k| words / per >= k) && w.line_ends_before_next() { break; }
        let Some(t) = w.next() else { break };
        match words % per {
            0 => ri.push(scan_int(t)?),
            1 => rj.push(scan_int(t)?),
            _ => x.push(scan_real(t)?),
        }
        words += 1;
    }
    let k = ri.len();
    if words % per != 0 {
        warnings.push("number of items read is not a multiple of the number of columns".into());
        rj.resize(k, None);
        x.resize(k, fast_base::NA_REAL);
    }
    if *pattern { x = vec![1.0; k]; }
    // checkIJ()
    match nz {
        Size::Missing => return invalid(ZERO),
        Size::Na => return invalid(NA_TEST),
        Size::Val(n) => if (k as i64) < n { warnings.push(format!("readMM(): expected {n} entries but found only {k}")); },
    }
    let (Size::Val(_) | Size::Na, Size::Val(_) | Size::Na) = (nr, nc) else { return invalid(ZERO) };
    let shown = |s: Size| match s { Size::Val(v) => v.to_string(), _ => "NA".to_string() };
    // any(is.na(v) | v < 1L | v > n), in R's logic of three values
    let outside = |v: &[Option<i64>], n: Size| -> Option<bool> {
        let mut na = false;
        for e in v {
            match (e, n) {
                (None, _) => return Some(true),
                (Some(a), _) if *a < 1 => return Some(true),
                (Some(a), Size::Val(m)) => if *a > m { return Some(true) },
                _ => na = true,
            }
        }
        if na { None } else { Some(false) }
    };
    match outside(&ri, nr) {
        Some(true) => return invalid(format!("readMM(): row indices 'i' are not in 1:nrow[={}]", shown(nr))),
        None => return invalid(NA_TEST),
        Some(false) => {}
    }
    match outside(&rj, nc) {
        Some(true) => return invalid(format!("readMM(): column indices 'j' are not in 1:ncol[={}]", shown(nc))),
        None => return invalid(NA_TEST),
        Some(false) => {}
    }
    let class = match (sym.as_str(), *pattern) {
        ("general", false) => "dgTMatrix",
        ("symmetric", false) => "dsTMatrix",
        ("general", true) => "ngTMatrix",
        ("symmetric", true) => "nsTMatrix",
        _ => return invalid(format!("symmetry form '{sym}' not yet implemented for reading")),
    };
    // new(): the validity of the class
    let (Size::Val(nr), Size::Val(nc)) = (nr, nc) else {
        if matches!((nr, nc), (Size::Val(v), _) | (_, Size::Val(v)) if v < 0) { return invalid("a dimension that is NA beside a negative one: not ported"); }
        return invalid(format!("invalid class \u{201c}{class}\u{201d} object: 'Dim' slot contains NA"));
    };
    if nr < 0 || nc < 0 { return invalid(format!("invalid class \u{201c}{class}\u{201d} object: 'Dim' slot has negative elements")); }
    let i: Vec<usize> = ri.iter().map(|v| v.unwrap() as usize - 1).collect();
    let j: Vec<usize> = rj.iter().map(|v| v.unwrap() as usize - 1).collect();
    let symmetric = sym == "symmetric";
    if symmetric {
        if nr != nc { return invalid(format!("invalid class \u{201c}{class}\u{201d} object: Dim[1] != Dim[2] (matrix is not square)")); }
        if i.iter().zip(&j).any(|(a, b)| a < b) { return invalid(format!("invalid class \u{201c}{class}\u{201d} object: uplo=\"L\" but there are entries above the diagonal")); }
    }
    Ok(Triplets { nrow: nr as usize, ncol: nc as usize, symmetric, i, j, x })
}

// ---------------------------------------------------------------------------------------------
// a dsCMatrix

/// A `dsCMatrix`: one triangle of a symmetric matrix by columns, the rows of every column
/// ascending and without repeats.
#[derive(Debug, Clone, PartialEq)]
pub struct SymCsc {
    pub n: usize,
    /// `uplo == "U"`.
    pub upper: bool,
    pub p: Vec<usize>,
    pub i: Vec<usize>,
    pub x: Vec<f64>,
}

/// Entries `(column, row, value)` without repeats to sorted columns, by two stable bucket
/// passes.
fn sorted_columns(n: usize, cols: &[usize], rows: &[usize], x: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nz = cols.len();
    // by row
    let mut rs = vec![0usize; n + 1];
    for &r in rows { rs[r + 1] += 1; }
    for r in 0..n { rs[r + 1] += rs[r]; }
    let mut byrow = vec![0usize; nz];
    let mut w = rs[..n].to_vec();
    for k in 0..nz { byrow[w[rows[k]]] = k; w[rows[k]] += 1; }
    // then by column
    let mut p = vec![0usize; n + 1];
    for &c in cols { p[c + 1] += 1; }
    for c in 0..n { p[c + 1] += p[c]; }
    let mut w = p[..n].to_vec();
    let (mut oi, mut ox) = (vec![0usize; nz], vec![0.0f64; nz]);
    for &k in &byrow {
        let q = w[cols[k]];
        w[cols[k]] += 1;
        oi[q] = rows[k];
        ox[q] = x[k];
    }
    (p, oi, ox)
}

impl SymCsc {
    /// A `dsTMatrix` (`uplo` as given) to a `dsCMatrix`, as `as(., "CsparseMatrix")` and
    /// every operation that begins with it do: entries of the same place are added in the
    /// order of the triplets; a sum or an entry of zero stays an entry.
    pub fn from_triplets(n: usize, upper: bool, i: &[usize], j: &[usize], x: &[f64]) -> Result<SymCsc, Error> {
        if i.len() != j.len() || i.len() != x.len() { return invalid("'i', 'j' and 'x' do not have equal length"); }
        if i.iter().any(|&a| a >= n) { return invalid("'i' slot has elements not in {0,...,Dim[1]-1}"); }
        if j.iter().any(|&a| a >= n) { return invalid("'j' slot has elements not in {0,...,Dim[2]-1}"); }
        if upper {
            if i.iter().zip(j).any(|(a, b)| a > b) { return invalid("uplo=\"U\" but there are entries below the diagonal"); }
        } else if i.iter().zip(j).any(|(a, b)| a < b) { return invalid("uplo=\"L\" but there are entries above the diagonal"); }
        let (p, oi, ox) = tsort(n, n, i, j, x);
        Ok(SymCsc { n, upper, p, i: oi, x: ox })
    }

    /// The matrix of [`read_mm`] of a `symmetric` file as a `dsCMatrix` (`uplo = "L"`).
    pub fn from_mm(t: &Triplets) -> Result<SymCsc, Error> {
        if !t.symmetric { return invalid("the file holds a general matrix: R solves it by a sparse LU factorisation, which is not ported"); }
        SymCsc::from_triplets(t.nrow, false, &t.i, &t.j, &t.x)
    }

    /// Whether the object is a valid `dsCMatrix` (R's validity, with its messages).
    pub fn validate(&self) -> Result<(), Error> {
        let n = self.n;
        if self.p.len() != n + 1 || self.p[0] != 0 { return invalid("'p' slot does not have length Dim[2]+1 or does not begin with 0"); }
        if self.p.windows(2).any(|w| w[0] > w[1]) { return invalid("'p' slot is not nondecreasing"); }
        if self.i.len() < self.p[n] || self.x.len() != self.i.len() { return invalid("'i' slot has length less than p[length(p)]"); }
        for j in 0..n {
            let col = &self.i[self.p[j]..self.p[j + 1]];
            if col.iter().any(|&i| i >= n) { return invalid("'i' slot has elements not in {0,...,Dim[1]-1}"); }
            if col.windows(2).any(|w| w[0] >= w[1]) { return invalid("'i' slot is not increasing within columns"); }
            if self.upper {
                if col.last().is_some_and(|&i| i > j) { return invalid("uplo=\"U\" but there are entries below the diagonal"); }
            } else if col.first().is_some_and(|&i| i < j) { return invalid("uplo=\"L\" but there are entries above the diagonal"); }
        }
        Ok(())
    }

    /// `x[index, index]` for an index without repeats, counted from 0. The result holds the
    /// same triangle, except for a descending index, which turns the matrix over: then it
    /// holds the other one (`keep_sy` of Matrix's `subscript.c`).
    pub fn subset(&self, index: &[usize]) -> Result<SymCsc, Error> {
        let m = index.len();
        const NONE: usize = usize::MAX;
        let mut pos = vec![NONE; self.n];
        for (k, &o) in index.iter().enumerate() {
            if o >= self.n { return invalid("subscript out of bounds"); }
            if pos[o] != NONE { return invalid("an index with repeats is not ported"); }
            pos[o] = k;
        }
        let descending = m >= 2 && index.windows(2).all(|w| w[0] > w[1]);
        let upper = self.upper != descending;
        let (mut cols, mut rows, mut xs) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..self.n {
            let nj = pos[j];
            if nj == NONE { continue; }
            for q in self.p[j]..self.p[j + 1] {
                let ni = pos[self.i[q]];
                if ni == NONE { continue; }
                let (r, c) = if (ni <= nj) == upper { (ni, nj) } else { (nj, ni) };
                cols.push(c);
                rows.push(r);
                xs.push(self.x[q]);
            }
        }
        let (p, i, x) = sorted_columns(m, &cols, &rows, &xs);
        Ok(SymCsc { n: m, upper, p, i, x })
    }

    /// `diag(x)`: zero where the diagonal has no entry.
    pub fn diag(&self) -> Vec<f64> {
        let mut d = vec![0.0f64; self.n];
        for j in 0..self.n {
            let (a, b) = (self.p[j], self.p[j + 1]);
            if a < b {
                let q = if self.upper { b - 1 } else { a };
                if self.i[q] == j { d[j] = self.x[q]; }
            }
        }
        d
    }

    /// `diag(x) <- value` (`sparse_diag_set` of Matrix's `sparse.c`): the diagonal gets an
    /// entry where `value` is not zero and none where it is zero.
    pub fn with_diag(&self, value: &[f64]) -> SymCsc {
        assert!(value.len() == self.n, "with_diag: one value for every column");
        let mut p = Vec::with_capacity(self.n + 1);
        let (mut i, mut x) = (Vec::with_capacity(self.i.len() + self.n), Vec::with_capacity(self.i.len() + self.n));
        p.push(0);
        for j in 0..self.n {
            let col = self.p[j]..self.p[j + 1];
            let v = value[j];
            if !self.upper && v != 0.0 { i.push(j); x.push(v); }
            for q in col { if self.i[q] != j { i.push(self.i[q]); x.push(self.x[q]); } }
            if self.upper && v != 0.0 { i.push(j); x.push(v); }
            p.push(i.len());
        }
        SymCsc { n: self.n, upper: self.upper, p, i, x }
    }

    /// `t(x)`: the same matrix, the other triangle stored.
    pub fn t(&self) -> SymCsc {
        let mut cols = Vec::with_capacity(self.i.len());
        for j in 0..self.n { for _ in self.p[j]..self.p[j + 1] { cols.push(j); } }
        let (p, i, x) = sorted_columns(self.n, &self.i, &cols, &self.x);
        SymCsc { n: self.n, upper: !self.upper, p, i, x }
    }

    /// The matrix as [`crate::v520`] takes it.
    pub fn as_sym(&self) -> Sym<'_> { Sym { n: self.n, upper: self.upper, p: &self.p, i: &self.i, x: &self.x } }
}

/// `tsort` of Matrix's `coerce.c`: triplets to sorted columns. Entries of the same place are
/// added in the order of the triplets.
pub fn tsort(m: usize, n: usize, i: &[usize], j: &[usize], x: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nz = i.len();
    // grouped by row, in the order given
    let mut end = vec![0usize; m + 1];
    for &r in i { end[r + 1] += 1; }
    for r in 0..m { end[r + 1] += end[r]; }
    let mut w = end[..m].to_vec();
    let (mut gj, mut gx) = (vec![0usize; nz], vec![0.0f64; nz]);
    for k in 0..nz {
        let q = w[i[k]];
        w[i[k]] += 1;
        gj[q] = j[k];
        gx[q] = x[k];
    }
    // the first of every column index of a row to the front of the row, the others added to it
    const NONE: usize = usize::MAX;
    let mut seen = vec![NONE; n];
    let mut stop = vec![0usize; m];
    let mut p = vec![0usize; n + 1];
    for r in 0..m {
        let kstart = end[r];
        let mut kend = kstart;
        for k in kstart..end[r + 1] {
            let c = gj[k];
            if seen[c] == NONE || seen[c] < kstart {
                seen[c] = kend;
                gj[kend] = c;
                gx[kend] = gx[k];
                kend += 1;
                p[c + 1] += 1;
            } else {
                let v = gx[k];
                gx[seen[c]] += v;
            }
        }
        stop[r] = kend;
    }
    for c in 0..n { p[c + 1] += p[c]; }
    let nz1 = p[n];
    let mut w = p[..n].to_vec();
    let (mut oi, mut ox) = (vec![0usize; nz1], vec![0.0f64; nz1]);
    for r in 0..m {
        for k in end[r]..stop[r] {
            let q = w[gj[k]];
            w[gj[k]] += 1;
            oi[q] = r;
            ox[q] = gx[k];
        }
    }
    (p, oi, ox)
}

// ---------------------------------------------------------------------------------------------
// solve(a, b, sparse = TRUE)

/// `solve(a, b, sparse = TRUE)` for one `dsCMatrix` `a` and many `b`: the factor of
/// `Cholesky(a, perm = TRUE, LDL = TRUE, super = FALSE)` and the workspace of a solve.
#[derive(Debug, Clone)]
pub struct Solver {
    pub factor: Factor,
    y: Vec<f64>,
    x: Vec<f64>,
}

impl Solver {
    /// The analysis and the factorisation. `Err(ZeroPivot)` where `Cholesky()` stops with
    /// "leading principal minor of order k is zero" (R's `solve` then takes a sparse LU
    /// factorisation instead, which is not ported).
    pub fn new(a: &SymCsc) -> Result<Solver, Error> {
        a.validate()?;
        let s = a.as_sym();
        let sym = analyze(&s)?;
        let factor = Factor::new(&sym, &s)?;
        Ok(Solver { factor, y: vec![0.0; a.n], x: vec![0.0; a.n] })
    }

    /// The factorisation for other values on the same pattern, without the analysis and
    /// without allocation; the same bits as [`Solver::new`] of the new matrix.
    pub fn refactor(&mut self, a: &SymCsc) -> Result<(), Error> { self.factor.refactor(&a.as_sym()) }

    /// The solution for a `b` of one column as a dense vector: the entries of
    /// `solve(a, b, sparse = TRUE)`, with a zero where the sparse result has no entry. No
    /// allocation.
    pub fn solve(&mut self, b: &[f64]) -> &[f64] { self.solve_column(b, false) }

    /// One column of the solution for a `b` of several columns. The library solves the
    /// columns four at a time: `four` is whether this column is in a group of four (of `nc`
    /// columns, the column `c` counted from 0 is when `c / 4 * 4 + 4 <= nc`), where the last
    /// bits are other than for a column solved alone or with one or two others.
    pub fn solve_column(&mut self, b: &[f64], four: bool) -> &[f64] {
        let n = self.factor.n;
        assert!(b.len() == n, "Solver::solve: b of the order of the matrix");
        // b as a sparse matrix has no entry for a zero of either sign
        for k in 0..n { self.y[k] = b[self.factor.perm[k]] + 0.0; }
        self.factor.solve_permuted(&mut self.y, four);
        for k in 0..n { self.x[self.factor.perm[k]] = self.y[k]; }
        &self.x
    }

    /// `(t(g) %*% solve(a, g, sparse = TRUE))[1, 1]`.
    pub fn quad(&mut self, g: &[f64]) -> f64 {
        let x = self.solve(g);
        dot_sparse(g, x)
    }
}

/// The rows and values of the entries of a sparse column that `cholmod_spsolve` keeps: all
/// that are not zero.
pub fn sparse_entries(x: &[f64]) -> (Vec<usize>, Vec<f64>) {
    let mut i = Vec::new();
    let mut v = Vec::new();
    for (k, &e) in x.iter().enumerate() { if e != 0.0 { i.push(k); v.push(e); } }
    (i, v)
}

/// `t(g) %*% x` for a dense `g` and a column `x` of a sparse matrix given densely: the sum
/// of `x[i] * g[i]` over the entries of `x` in ascending order (`cholmod_sdmult`).
pub fn dot_sparse(g: &[f64], x: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (a, b) in x.iter().zip(g) { if *a != 0.0 { s += a * b; } }
    s
}
