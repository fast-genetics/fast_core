// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What R does with text on the way to a result: the order `order()` gives to character
//! vectors, numbers written as text (`as.character()`, `format()`), and, built on both, the
//! rows that `merge()` of two data frames returns and their order (`merge_rows`; with keys that
//! repeat, `merge_rows_with_repeats`). The order of the rows decides the order of every sum
//! taken over them afterwards, so it is part of the result. And the other way, text read as a
//! number by `as.numeric()` of R 4.5.2 (`as_numeric`).
//!
//! R 4.3.3 in a UTF-8 locale orders text with the ICU library, by the Unicode collation
//! (CLDR root): first by the characters without regard to case, punctuation before digits
//! before letters, then lower case before upper case. This module has that order for names
//! of printable ASCII characters and the white space characters; `collatable` says whether a
//! name qualifies. (In the C locale R orders by byte; that is `str::cmp`.)
use fast_base::f80::F80;
use std::cmp::Ordering;
use std::collections::HashMap;

/// The 95 printable ASCII characters in the order R gives them (`sort()` of the single
/// characters, tests/fixtures/text_names.txt). A letter and its capital share a place.
const ORDER: &str = " _-,;:!?.'\"()[]{}@*/\\&#%`^+<=>|~$0123456789aAbBcCdDeEfFgGhHiIjJkKlLmMnNoOpPqQrRsStTuUvVwWxXyYzZ";

fn weights() -> &'static [(u8, u8); 128] {
    static W: std::sync::OnceLock<[(u8, u8); 128]> = std::sync::OnceLock::new();
    W.get_or_init(|| {
        let mut w = [(0u8, 0u8); 128];
        let mut rank = 10u8;
        for c in ORDER.bytes() {
            if c.is_ascii_uppercase() { w[c as usize] = (w[c.to_ascii_lowercase() as usize].0, 1); }
            else { rank += 1; w[c as usize] = (rank, 0); }
        }
        // white space other than the blank sorts before it, in the order of the code points
        for (i, c) in [9u8, 10, 11, 12, 13].iter().enumerate() { w[*c as usize] = (1 + i as u8, 0); }
        w
    })
}

/// Whether `collate` and `sort_key` know every character of the name.
pub fn collatable(s: &str) -> bool { s.bytes().all(|c| c < 128 && weights()[c as usize].0 != 0) }

/// The order of two names as R's `order()` gives it. For names of which `collatable` is true.
pub fn collate(a: &str, b: &str) -> Ordering {
    let w = weights();
    let (x, y) = (a.as_bytes(), b.as_bytes());
    for (p, q) in x.iter().zip(y) {
        let o = w[(*p & 127) as usize].0.cmp(&w[(*q & 127) as usize].0);
        if o != Ordering::Equal { return o; }
    }
    if x.len() != y.len() { return x.len().cmp(&y.len()); }
    for (p, q) in x.iter().zip(y) {
        let o = w[(*p & 127) as usize].1.cmp(&w[(*q & 127) as usize].1);
        if o != Ordering::Equal { return o; }
    }
    Ordering::Equal
}

/// A key whose order as bytes is the order `collate` gives to the names: the first-level
/// weights, a zero, then the case marks. Sorting many names by such keys is quicker than
/// comparing them pair by pair.
pub fn sort_key(s: &str) -> Vec<u8> {
    let w = weights();
    let mut k = Vec::with_capacity(2 * s.len() + 1);
    k.extend(s.bytes().map(|c| w[(c & 127) as usize].0));
    k.push(0);
    k.extend(s.bytes().map(|c| w[(c & 127) as usize].1));
    k
}

/// `order(x)` of a character vector without missing values (indices from 0). Names that are
/// equal keep their order, as in R. An error names the first name with a character that is
/// not covered.
pub fn order_chr<S: AsRef<str>>(x: &[S]) -> Result<Vec<usize>, String> {
    if let Some(bad) = x.iter().find(|s| !collatable(s.as_ref())) {
        return Err(format!("the name '{}' has a character outside printable ASCII: the order R gives to such names is not ported", bad.as_ref()));
    }
    let keys: Vec<Vec<u8>> = x.iter().map(|s| sort_key(s.as_ref())).collect();
    let mut o: Vec<usize> = (0..x.len()).collect();
    o.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    Ok(o)
}

/// R's table `tbl` of the powers of ten from 10^0 to 10^27. Its entries are written as double
/// constants in R's source, so those above 10^22 are the doubles nearest to the powers, not
/// the powers themselves, although a long double could hold them.
fn tbl(k: i32) -> F80 {
    const T: [f64; 28] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e24, 1e25, 1e26, 1e27];
    F80::from_f64(T[k as usize])
}
/// glibc's `powl(10, k)`, which R divides by when the power is beyond its table.
fn pow10l(k: i32) -> F80 {
    let (man, exp) = crate::pow10l::POW10L[(k - crate::pow10l::POW10L_FIRST) as usize];
    F80::from_parts(false, man, exp)
}
/// `nearbyintl(x)` for 0 <= x < 2^53, to nearest and to even at a half, as a double.
fn nearbyintl(x: F80) -> f64 {
    let mut fl = x.to_f64().floor();
    if F80::from_f64(fl).gt(x) { fl -= 1.0; }
    let frac = x.sub(F80::from_f64(fl));
    let half = F80::from_f64(0.5);
    if frac.gt(half) || (!frac.lt(half) && fl % 2.0 != 0.0) { fl + 1.0 } else { fl }
}
/// `scientific()` of R's src/main/format.c for a finite x other than 0 and `digits` from 1 to
/// 15: the power of ten, the number of significant digits that are needed (at most `digits`),
/// and whether rounding to them makes the number one digit wider than it is in fixed notation.
fn scientific(r: f64, digits: i32) -> (i32, i32, bool) {
    let mut kp = fast_libm::log10(r).floor() as i32 - digits + 1;
    let mut r_prec = F80::from_f64(r);
    if kp.abs() <= 27 {
        if kp > 0 { r_prec = r_prec.div(tbl(kp)); } else if kp < 0 { r_prec = r_prec.mul(tbl(-kp)); }
    } else {
        r_prec = r_prec.div(pow10l(kp));
    }
    if r_prec.lt(tbl(digits - 1)) { r_prec = r_prec.mul(F80::from_f64(10.0)); kp -= 1; }
    let mut alpha = nearbyintl(r_prec);
    let mut nsig = digits;
    for _ in 1..=digits {
        alpha /= 10.0;
        if alpha == alpha.floor() { nsig -= 1; } else { break; }
    }
    if nsig == 0 && digits > 0 { nsig = 1; kp += 1; }
    let kpower = kp + digits - 1;
    let rgt = (digits - kpower).clamp(0, 27);
    let fuzz = 0.5 / tbl(rgt).to_f64();
    let widens = kpower > 0 && kpower <= 27 && F80::from_f64(r).lt(tbl(kpower).sub(F80::from_f64(fuzz)));
    (kpower, nsig, widens)
}

/// A finite or non-finite double as R writes a single number with at most `digits`
/// significant digits (`formatReal` and `encodeReal` of src/main/format.c, operation for
/// operation): fixed notation unless the scientific one is narrower. `format(x, digits = d)`
/// of one number is `format_real(x, d)`; for `as.character(x)` see `as_character`.
/// `digits` from 1 to 15.
pub fn format_real(x: f64, digits: usize) -> String {
    if x.is_nan() { return if fast_base::is_na(x) { "NA".into() } else { "NaN".into() }; }
    if x.is_infinite() { return if x > 0.0 { "Inf".into() } else { "-Inf".into() }; }
    assert!((1..=15).contains(&digits), "format_real: digits from 1 to 15");
    let neg = (x < 0.0) as i32;
    let (kpower, nsig, widens) = if x == 0.0 { (0, 1, false) } else { scientific(x.abs(), digits as i32) };
    let mut left = kpower + 1;
    if widens { left -= 1; }
    let mut mxsl = neg + if left <= 0 { 1 } else { left };
    if left < 0 { mxsl = 1 + neg; }
    let rgt = (nsig - left).max(0);
    let w_fixed = mxsl + rgt + (rgt != 0) as i32;
    let e = if left > 100 || left <= -99 { 2 } else { 1 };
    let d = nsig - 1;
    let w_sci = neg + (d > 0) as i32 + d + 4 + e;
    if w_fixed <= w_sci {
        format!("{:.*}", rgt as usize, x)
    } else {
        // "%#.*e": the exponent with its sign and at least two digits
        let s = format!("{:.*e}", d as usize, x);
        let (m, ex) = s.split_once('e').unwrap();
        let ex: i32 = ex.parse().unwrap();
        format!("{m}e{}{:02}", if ex < 0 { "-" } else { "+" }, ex.abs())
    }
}
/// `as.character(x)` of a double: fifteen significant digits, and zeros at the end of the
/// decimals dropped (`dropTrailing0`), which matters where the last of the fifteen digits
/// is a zero that R's count of the digits needed did not see.
pub fn as_character(x: f64) -> String {
    let s = format_real(x, 15);
    let Some(dot) = s.find('.') else { return s };
    let end = s.find('e').unwrap_or(s.len());
    let mut keep = end;
    while keep > dot + 1 && s.as_bytes()[keep - 1] == b'0' { keep -= 1; }
    if keep == dot + 1 { keep = dot; }
    format!("{}{}", &s[..keep], &s[end..])
}

/// A column that two data frames are joined on.
#[derive(Clone, Copy, Debug)]
pub enum Key<'a> {
    Chr(&'a [String]),
    Int(&'a [i32]),
    Dbl(&'a [f64]),
}
impl Key<'_> {
    fn len(&self) -> usize { match self { Key::Chr(v) => v.len(), Key::Int(v) => v.len(), Key::Dbl(v) => v.len() } }
    /// The values as text. `merge()` binds the columns of the two tables before it makes its
    /// keys, so an integer column is written as doubles are when the other table's is double.
    fn text(&self, other_is_double: bool) -> Vec<String> {
        match self {
            Key::Chr(v) => v.to_vec(),
            Key::Int(v) => v.iter().map(|&i| if other_is_double { as_character(i as f64) } else { i.to_string() }).collect(),
            Key::Dbl(v) => v.iter().map(|&x| as_character(x)).collect(),
        }
    }
}

/// `merge(x, y)` by the key columns given (the first a character column, none with missing
/// values, and the combination of keys unique within each table): the rows of x and of y
/// that the result holds (from 0), in the order of the result. With one key column that is
/// the order of `order()` of the key; with several, of the keys pasted with a carriage return
/// between them, as `merge()` makes them. `sort = false` is `merge(sort = FALSE)`: the order of x.
pub fn merge_rows(x: &[Key], y: &[Key], sort: bool) -> Result<(Vec<usize>, Vec<usize>), String> {
    if x.is_empty() || x.len() != y.len() { return Err("merge_rows: the two tables need the same key columns, at least one".into()); }
    let keys = |a: &[Key], b: &[Key]| -> Vec<String> {
        let parts: Vec<Vec<String>> = a.iter().zip(b).map(|(k, o)| k.text(matches!(o, Key::Dbl(_)))).collect();
        (0..a[0].len()).map(|i| parts.iter().map(|p| p[i].as_str()).collect::<Vec<_>>().join("\r")).collect()
    };
    let (kx, ky) = (keys(x, y), keys(y, x));
    let mut at: HashMap<&str, usize> = HashMap::with_capacity(ky.len());
    for (j, k) in ky.iter().enumerate() { if at.insert(k.as_str(), j).is_some() { return Err(format!("merge_rows: the key '{}' occurs twice in the second table", k.replace('\r', " "))); } }
    let mut seen: HashMap<&str, ()> = HashMap::with_capacity(kx.len());
    let mut rows: Vec<(usize, usize)> = Vec::new();
    for (i, k) in kx.iter().enumerate() {
        if seen.insert(k.as_str(), ()).is_some() { return Err(format!("merge_rows: the key '{}' occurs twice in the first table", k.replace('\r', " "))); }
        if let Some(&j) = at.get(k.as_str()) { rows.push((i, j)); }
    }
    if sort {
        if let Some(&(i, _)) = rows.iter().find(|r| !collatable(&kx[r.0])) {
            return Err(format!("the name '{}' has a character outside printable ASCII: the order R gives to such names is not ported", kx[i].replace('\r', " ")));
        }
        let sk: Vec<Vec<u8>> = rows.iter().map(|r| sort_key(&kx[r.0])).collect();
        let mut o: Vec<usize> = (0..rows.len()).collect();
        o.sort_unstable_by(|&a, &b| sk[a].cmp(&sk[b]));
        rows = o.into_iter().map(|k| rows[k]).collect();
    }
    Ok(rows.into_iter().unzip())
}

/// R's `isort_with_index` (src/main/util.c, R 4.5.2), the sort `merge()` gives its match
/// indices: a Shell sort with the gaps 1, 4, 13, ... up to a ninth of the length, which does
/// not keep the order of equal values in a vector of 9 or more.
fn isort_with_index(x: &mut [i64], indx: &mut [usize]) {
    let n = x.len();
    let mut h = 1usize;
    while h <= n / 9 { h = 3 * h + 1; }
    while h > 0 {
        for i in h..n {
            let (v, iv) = (x[i], indx[i]);
            let mut j = i;
            while j >= h && x[j - h] > v { x[j] = x[j - h]; indx[j] = indx[j - h]; j -= h; }
            x[j] = v;
            indx[j] = iv;
        }
        h /= 3;
    }
}

/// `merge(x, y, by = <one character column>, sort = FALSE)` as R 4.5.2 does it, where a key may
/// occur more than once in either table and may be NA (`None`): the rows of x and of y that the
/// result holds (from 0), in the order of the result. NA matches NA and "" matches "", as
/// `match()` has it. Each key of x that y holds gets the place of its first occurrence among
/// them (`match(bx, bxy)`); `do_merge` sorts those places of x and of y with
/// `isort_with_index` and pairs, for each key in turn, every row of x that holds it with every
/// row of y that does, in the order that sort left them. That order is part of the result: in a
/// table of 9 or more rows the sort does not keep the order of the rows of equal keys.
///
/// Sorting these pairs stably by the row of x gives `merge(x, y, sort = TRUE)` then `order()`
/// of the row of x (as SAIGE 1.5.3 orders the samples of its sparse relationship matrix),
/// whatever R's order of the keys. [`merge_rows`] is the merge of unique keys, with
/// `sort = TRUE` in R's order of names.
pub fn merge_rows_with_repeats(x: &[Option<&str>], y: &[Option<&str>]) -> (Vec<usize>, Vec<usize>) {
    if x.is_empty() || y.is_empty() { return (Vec::new(), Vec::new()); }
    let in_y: std::collections::HashSet<Option<&str>> = y.iter().copied().collect();
    // xinds and yinds: the place in bxy (the keys of x that y holds, in the order of x)
    let mut place: HashMap<Option<&str>, i64> = HashMap::new();
    let mut k = 0i64;
    for &key in x { if in_y.contains(&key) { k += 1; place.entry(key).or_insert(k); } }
    let mut xi: Vec<i64> = x.iter().map(|key| place.get(key).copied().unwrap_or(0)).collect();
    let mut yi: Vec<i64> = y.iter().map(|key| place.get(key).copied().unwrap_or(0)).collect();
    let mut ix: Vec<usize> = (0..x.len()).collect();
    let mut iy: Vec<usize> = (0..y.len()).collect();
    isort_with_index(&mut xi, &mut ix);
    isort_with_index(&mut yi, &mut iy);
    let (nx, ny) = (xi.len(), yi.len());
    let (mut rx, mut ry) = (Vec::new(), Vec::new());
    let mut i = xi.iter().position(|&v| v > 0).unwrap_or(nx);
    let mut j = yi.iter().position(|&v| v > 0).unwrap_or(ny);
    while i < nx {
        let v = xi[i];
        let mut nnx = i;
        while nnx < nx && xi[nnx] == v { nnx += 1; }
        while j < ny && yi[j] < v { j += 1; }
        let mut nny = j;
        while nny < ny && yi[nny] == v { nny += 1; }
        for &a in &ix[i..nnx] { for &b in &iy[j..nny] { rx.push(a); ry.push(b); } }
        i = nnx;
        j = nny;
    }
    (rx, ry)
}

/// `as.numeric(x)` of a character string under R 4.5.2 on x86-64 (`RealFromString` of
/// src/main/coerce.c with `R_strtod` of src/main/util.c): the number, NaN, `Inf` or NA (as
/// R's NA_real_), and whether R warns "NAs introduced by coercion". R gathers the digits in a
/// `long double` (80 bits, `F80` here, within the range of that format) and scales them by
/// powers of ten (decimal text) or two (hexadecimal text, `0x1.8p3`), also in `long double`,
/// so a number of more than 19 digits or with a large exponent is not always the double
/// nearest to the text. White space around the number is allowed; "NaN", "Inf" and
/// "infinity" in any case, with a sign; "NA" is not a number here (R gives NA with a warning).
/// A string that is empty or white space only is NA without a warning; so is NA_character_,
/// which the caller handles.
///
/// `None` for text with a byte outside ASCII: whether it is white space then depends on the
/// locale's wide characters, which are not ported. Text ends at a NUL byte, as in C.
pub fn as_numeric(text: &[u8]) -> Option<(f64, bool)> {
    let text = match text.iter().position(|&c| c == 0) { Some(i) => &text[..i], None => text };
    if !text.is_ascii() { return None; }
    // isspace of the C library: space, \t, \n, \v, \f, \r
    let space = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let blank = |s: &[u8]| s.iter().all(|&c| space(c));
    if blank(text) { return Some((fast_base::NA_REAL, false)); }
    let (v, end) = r_strtod(text);
    if blank(&text[end..]) { Some((v, false)) } else { Some((fast_base::NA_REAL, true)) }
}

/// `R_strtod5(str, &endp, '.', NA = FALSE, exact = FALSE)`: the value and the number of bytes
/// read (0 where R backs out with NA).
fn r_strtod(s: &[u8]) -> (f64, usize) {
    let at = |i: usize| -> u8 { s.get(i).copied().unwrap_or(0) };
    let ci = |i: usize, w: &[u8]| -> bool { s.len() >= i + w.len() && s[i..i + w.len()].eq_ignore_ascii_case(w) };
    let ld = F80::from_f64;
    // a long double operation within the range of the format (overflow to infinity; below
    // 2^-16382 the denormals of the format, from the rounded quotient)
    let mul = |a: F80, b: F80| a.mul_x87(b);
    let div = |a: F80, b: F80| a.div(b).mul_x87(ld(1.0));
    // R_NaN
    let r_nan = f64::from_bits(0x7ff8_0000_0000_0000);
    let mut p = 0usize;
    while matches!(at(p), b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') { p += 1; }
    let mut sign = 1.0f64;
    match at(p) { b'-' => { sign = -1.0; p += 1; } b'+' => { p += 1; } _ => {} }
    // `sign * (double) ans`: x86-64 leaves a NaN as it is
    let done = |ans: f64, p: usize| -> (f64, usize) { (if ans.is_nan() { ans } else { sign * ans }, p) };
    if ci(p, b"nan") { return done(r_nan, p + 3); }
    if ci(p, b"infinity") { return done(f64::INFINITY, p + 8); }
    if ci(p, b"inf") { return done(f64::INFINITY, p + 3); }
    let mut ans = F80::ZERO;
    let mut expn: i64 = 0;
    const MAX_EXPONENT_PREFIX: i64 = 9999;
    // the digits of an exponent: None where there are none
    let exponent = |p: &mut usize| -> Option<i64> {
        let mut expsign = 1;
        match at(*p) { b'-' => { expsign = -1; *p += 1; } b'+' => { *p += 1; } _ => {} }
        let (mut n, mut ndig) = (0i64, 0);
        while at(*p).is_ascii_digit() {
            n = if n < MAX_EXPONENT_PREFIX { n * 10 + (at(*p) - b'0') as i64 } else { n };
            *p += 1;
            ndig += 1;
        }
        if ndig == 0 { None } else { Some(expsign * n) }
    };
    if s.len() - p > 2 && at(p) == b'0' && (at(p + 1) == b'x' || at(p + 1) == b'X') {
        let mut exph: i64 = -1;
        p += 2;
        loop {
            let c = at(p);
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                b'.' => { exph = 0; p += 1; continue; }
                _ => break,
            };
            ans = mul(ld(16.0), ans).add(ld(d as f64));
            if exph >= 0 { exph += 4; }
            p += 1;
        }
        if at(p) == b'p' || at(p) == b'P' {
            p += 1;
            match exponent(&mut p) { Some(e) => expn += e, None => return (fast_base::NA_REAL, 0) }
        }
        if !ans.is_zero() {
            // 2^n by squaring a double: 2^1024 and above is infinite
            let pow2 = |n: i64| -> F80 {
                let (mut fac, mut p2, mut n) = (ld(1.0), 2.0f64, n);
                while n != 0 {
                    if n & 1 == 1 { fac = mul(fac, ld(p2)); }
                    n >>= 1;
                    p2 *= p2;
                }
                fac
            };
            if exph > 0 {
                if expn - exph < -122 { ans = div(ans, pow2(exph)); } else { expn -= exph; }
            }
            if expn < 0 { ans = div(ans, pow2(-expn)); } else { ans = mul(ans, pow2(expn)); }
        }
        return done(ans.to_f64(), p);
    }
    let mut ndigits: i64 = 0;
    while at(p).is_ascii_digit() { ans = mul(ld(10.0), ans).add(ld((at(p) - b'0') as f64)); p += 1; ndigits += 1; }
    if at(p) == b'.' {
        p += 1;
        while at(p).is_ascii_digit() { ans = mul(ld(10.0), ans).add(ld((at(p) - b'0') as f64)); p += 1; ndigits += 1; expn -= 1; }
    }
    if ndigits == 0 { return (fast_base::NA_REAL, 0); }
    if at(p) == b'e' || at(p) == b'E' {
        p += 1;
        match exponent(&mut p) { Some(e) => expn += e, None => return (fast_base::NA_REAL, 0) }
    }
    if expn + ndigits < -300 {
        for _ in 0..ndigits { ans = div(ans, ld(10.0)); }
        expn += ndigits;
    }
    let (mut p10, mut fac) = (ld(10.0), ld(1.0));
    if expn < -307 {
        let mut n = -expn;
        while n != 0 { if n & 1 == 1 { fac = div(fac, p10); } n >>= 1; p10 = mul(p10, p10); }
        ans = mul(ans, fac);
    } else if expn < 0 {
        let mut n = -expn;
        while n != 0 { if n & 1 == 1 { fac = mul(fac, p10); } n >>= 1; p10 = mul(p10, p10); }
        ans = div(ans, fac);
    } else if !ans.is_zero() {
        let mut n = expn;
        while n != 0 { if n & 1 == 1 { fac = mul(fac, p10); } n >>= 1; p10 = mul(p10, p10); }
        ans = mul(ans, fac);
    }
    if ans.gt(ld(f64::MAX)) { return (if sign > 0.0 { f64::INFINITY } else { f64::NEG_INFINITY }, p); }
    done(ans.to_f64(), p)
}
