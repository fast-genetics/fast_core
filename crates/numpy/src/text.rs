// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Numbers as text, as Python 3.13 and NumPy 2.4.3 write them: `repr(float)`, the `%`
//! formats of C, `numpy.round`, and `str()` of a float array (`numpy/_core/arrayprint.py`:
//! the notation is chosen for the whole array, every number is written with the shortest
//! digits that identify it, cut to the precision, and padded to a common width).
//!
//! All of it rests on two exact operations that Rust's formatter provides: the shortest
//! digits that read back to the same double, and the decimal expansion correctly rounded
//! (ties to even on the exact binary value) at a given number of digits. Python's `repr`,
//! C's `printf` and NumPy's Dragon4 are defined by the same two.

/// The shortest decimal digits that identify `x` (finite, not zero), and the decimal exponent
/// of the first digit: 123.5 is ("1235", 2).
///
/// Where two strings of that length are equally close to the exact value (it ends in a 5
/// just past them), Python and NumPy take the one with the even last digit and Rust the upper
/// one; the exact expansion rounded half to even at that length is then taken if it reads
/// back to `x`.
fn shortest(x: f64) -> (String, i32) {
    let a = x.abs();
    let s = format!("{a:e}");
    let (m, e) = s.split_once('e').unwrap();
    let digits = m.replace('.', "");
    let k = digits.len() - 1;
    let t = format!("{a:.k$e}");
    if t != format!("{}e{e}", if k == 0 { digits.clone() } else { format!("{}.{}", &digits[..1], &digits[1..]) }) && t.parse::<f64>() == Ok(a) {
        let (m, e) = t.split_once('e').unwrap();
        return (m.replace('.', ""), e.parse().unwrap());
    }
    (digits, e.parse().unwrap())
}

/// `repr(x)` of a Python float, which is also `str()` of a float and of a `numpy.float64`.
pub fn repr_float(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x == 0.0 { return format!("{sign}0.0"); }
    let (d, e) = shortest(x);
    let n = d.len() as i32;
    if !(-4..16).contains(&e) {
        // scientific: d.ddde[+-]XX, the exponent with at least two digits
        let mant = if n == 1 { d.clone() } else { format!("{}.{}", &d[..1], &d[1..]) };
        return format!("{sign}{mant}e{}{:02}", if e < 0 { "-" } else { "+" }, e.abs());
    }
    if e < 0 { return format!("{sign}0.{}{}", "0".repeat((-e - 1) as usize), d); }
    if n <= e + 1 { return format!("{sign}{}{}.0", d, "0".repeat((e + 1 - n) as usize)); }
    format!("{sign}{}.{}", &d[..(e + 1) as usize], &d[(e + 1) as usize..])
}

/// C's `"%.{p}f"` (Python's `'%.3f' % x` and `'{:.4f}'.format(x)`).
pub fn fixed(x: f64, p: usize) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    format!("{x:.p$}")
}

/// C's `"%.{p}e"`: the exponent with a sign and at least two digits (`numpy.savetxt` writes
/// `"%.18e"`).
pub fn exponential(x: f64, p: usize) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    let s = format!("{x:.p$e}");
    let (m, e) = s.split_once('e').unwrap();
    let e: i32 = e.parse().unwrap();
    format!("{m}e{}{:02}", if e < 0 { "-" } else { "+" }, e.abs())
}

/// `round(x, digits)` of a `numpy.float64` (and `numpy.round`): multiply by 10^digits, round
/// to the nearest integer (ties to even), divide. Not Python's `round` of a float, which
/// rounds the exact decimal expansion.
pub fn np_round(x: f64, digits: u32) -> f64 {
    if !x.is_finite() { return x; }
    let p = 10f64.powi(digits as i32);                    // exact up to 10^22
    (x * p).round_ties_even() / p                          // an overflow of the product gives inf, as in NumPy
}

/// `round(x, digits)` of a Python float: the exact decimal expansion rounded half to even.
pub fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() { return x; }
    format!("{x:.digits$}").parse().unwrap()
}

// ---- Dragon4 as NumPy calls it (unique digits, cut at a precision)

/// Integer part and fractional digits of |x| in positional notation with the shortest
/// digits, cut to `precision` fractional digits by correct rounding when there are more.
fn positional_parts(x: f64, precision: usize) -> (String, String) {
    if x == 0.0 { return ("0".into(), String::new()); }
    let (d, e) = shortest(x);
    let n = d.len() as i32;
    let frac_len = (n - 1 - e).max(0) as usize;
    if frac_len <= precision {
        if e < 0 { return ("0".into(), format!("{}{}", "0".repeat((-e - 1) as usize), d)); }
        if n <= e + 1 { return (format!("{}{}", d, "0".repeat((e + 1 - n) as usize)), String::new()); }
        return (d[..(e + 1) as usize].to_string(), d[(e + 1) as usize..].to_string());
    }
    let s = format!("{:.precision$}", x.abs());
    match s.split_once('.') { Some((i, f)) => (i.to_string(), f.to_string()), None => (s, String::new()) }
}

/// Mantissa digits (first digit, digits after the point) and exponent of |x| in scientific
/// notation with the shortest digits, cut to `precision` digits after the point.
fn scientific_parts(x: f64, precision: usize) -> (String, String, i32) {
    if x == 0.0 { return ("0".into(), String::new(), 0); }
    let (d, e) = shortest(x);
    if d.len() - 1 <= precision { return (d[..1].to_string(), d[1..].to_string(), e); }
    let s = format!("{:.precision$e}", x.abs());
    let (m, e) = s.split_once('e').unwrap();
    let (i, f) = m.split_once('.').unwrap_or((m, ""));
    (i.to_string(), f.to_string(), e.parse().unwrap())
}

fn trim_zeros(f: &str) -> &str { f.trim_end_matches('0') }

/// How NumPy writes the floats of one array (`FloatingFormat` with the default
/// `floatmode='maxprec'`): built from all the values, then applied to each.
pub struct FloatFormat {
    precision: usize,
    exp_format: bool,
    pad_left: usize,
    pad_right: usize,
    exp_size: usize,
}

impl FloatFormat {
    /// `precision` is `numpy.set_printoptions(precision=...)`; the default is 8.
    pub fn new(data: &[f64], precision: usize) -> FloatFormat {
        let finite: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
        let nz: Vec<f64> = finite.iter().map(|v| v.abs()).filter(|v| *v != 0.0).collect();
        let mut exp_format = false;
        if !nz.is_empty() {
            let max = nz.iter().copied().fold(f64::MIN, f64::max);
            let min = nz.iter().copied().fold(f64::MAX, f64::min);
            if max >= 1e8 || min < 0.0001 || max / min > 1000.0 { exp_format = true; }
        }
        let neg = |v: f64| if v.is_sign_negative() { 1 } else { 0 };
        let (mut pad_left, mut pad_right, mut exp_size, mut prec) = (0usize, 0usize, 0usize, precision);
        if finite.is_empty() {
            // nothing finite: no padding
        } else if exp_format {
            let parts: Vec<(usize, usize, usize)> = finite.iter().map(|&v| {
                let (i, f, e) = scientific_parts(v, precision);
                (i.len() + neg(v), trim_zeros(&f).len(), format!("{:02}", e.abs()).len())
            }).collect();
            exp_size = parts.iter().map(|p| p.2).max().unwrap();
            prec = parts.iter().map(|p| p.1).max().unwrap();
            pad_left = parts.iter().map(|p| p.0).max().unwrap();
            pad_right = exp_size + 2 + prec;
        } else {
            let parts: Vec<(usize, usize)> = finite.iter().map(|&v| {
                let (i, f) = positional_parts(v, precision);
                (i.len() + neg(v), trim_zeros(&f).len())
            }).collect();
            pad_left = parts.iter().map(|p| p.0).max().unwrap();
            pad_right = parts.iter().map(|p| p.1).max().unwrap();
        }
        if data.len() != finite.len() {
            let neginf = data.iter().any(|v| v.is_infinite() && *v < 0.0) as usize;
            let offset = pad_right as isize + 1;
            pad_left = (pad_left as isize).max(3 - offset).max(3 + neginf as isize - offset).max(0) as usize;
        }
        FloatFormat { precision: prec, exp_format, pad_left, pad_right, exp_size }
    }

    pub fn format(&self, x: f64) -> String {
        if !x.is_finite() {
            let ret = if x.is_nan() { "nan" } else if x < 0.0 { "-inf" } else { "inf" };
            let width = self.pad_left + self.pad_right + 1;
            return format!("{}{}", " ".repeat(width.saturating_sub(ret.len())), ret);
        }
        let sign = if x.is_sign_negative() { "-" } else { "" };
        if self.exp_format {
            let (i, f, e) = scientific_parts(x, self.precision);
            let mut f = f;
            while f.len() < self.precision { f.push('0'); }
            let int = format!("{sign}{i}");
            let exp = format!("{:0w$}", e.abs(), w = self.exp_size.max(2));
            format!("{}{int}.{f}e{}{exp}", " ".repeat(self.pad_left.saturating_sub(int.len())), if e < 0 { "-" } else { "+" })
        } else {
            let (i, f) = positional_parts(x, self.precision);
            let f = trim_zeros(&f).to_string();
            let int = format!("{sign}{i}");
            format!("{}{int}.{f}{}", " ".repeat(self.pad_left.saturating_sub(int.len())), " ".repeat(self.pad_right.saturating_sub(f.len())))
        }
    }
}

/// `str(a)` of a two-dimensional float array (or `numpy.matrix`) with `precision` and
/// `linewidth` as set by `numpy.set_printoptions`: `[[1.  2.5]\n [3.  4. ]]`. A row longer
/// than the line is wrapped as NumPy wraps it. Arrays of more than 1,000 elements, which
/// NumPy abbreviates, are not handled.
pub fn array2string_2d(rows: &[Vec<f64>], precision: usize, linewidth: usize) -> String {
    let all: Vec<f64> = rows.iter().flatten().copied().collect();
    assert!(all.len() <= 1000, "arrays that NumPy abbreviates are not handled");
    let fmt = FloatFormat::new(&all, precision);
    let hanging = "  ";                                    // inside "[[": two columns
    let elem_width = linewidth - 1 - 1;                    // the two closing brackets
    let mut out = String::from("[");
    for (r, row) in rows.iter().enumerate() {
        let (mut s, mut line) = (String::new(), String::from(hanging));
        for (k, &v) in row.iter().enumerate() {
            let word = fmt.format(v);
            if line.len() + word.len() > elem_width && line.len() > hanging.len() {
                s.push_str(line.trim_end());
                s.push('\n');
                line = String::from(hanging);
            }
            line.push_str(&word);
            if k + 1 < row.len() { line.push(' '); }
        }
        s.push_str(&line);
        if r > 0 { out.push_str("\n "); }
        out.push('[');
        out.push_str(&s[hanging.len()..]);
        out.push(']');
    }
    out.push(']');
    out
}
