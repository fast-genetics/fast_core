// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `DataFrame.to_csv(..., index=False)` (`pandas/io/formats/csvs.py`, `get_values_for_csv`
//! in `pandas/core/indexes/base.py`, Python's `csv.writer` with `QUOTE_MINIMAL` and the line
//! terminator `'\n'`).
//!
//! float64 columns: `values.astype(str)` (the shortest repr, as Python's `repr`) or
//! `float_format % x`, missing values as `na_rep`. int64, uint64 and bool columns: `str()`.
//! Object columns: `str()` of each value (a float as its repr, also with `float_format`,
//! which pandas applies to float64 columns only), missing values as `na_rep`.

use fast_numpy::text::{fixed, repr_float};

use super::{Column, Frame, Obj, WriteOptions};

fn float_text(x: f64, opt: &WriteOptions) -> String {
    if x.is_nan() { return opt.na_rep.clone(); }
    match opt.float_format { Some(p) => fixed(x, p), None => repr_float(x) }
}

fn cell(c: &Column, r: usize, opt: &WriteOptions) -> String {
    match c {
        Column::Int(v) => v[r].to_string(),
        Column::UInt(v) => v[r].to_string(),
        Column::Float(v) => float_text(v[r], opt),
        Column::Bool(v) => if v[r] { "True".into() } else { "False".into() },
        Column::Obj(v) => match &v[r] {
            Obj::Str(s) => s.clone(),
            Obj::Int(i) => i.to_string(),
            Obj::UInt(i) => i.to_string(),
            Obj::Float(x) => if x.is_nan() { opt.na_rep.clone() } else { repr_float(*x) },
            Obj::Bool(b) => if *b { "True".into() } else { "False".into() },
        },
    }
}

/// One record as `csv.writer.writerow` writes it.
fn write_row(out: &mut String, fields: &[String], sep: char) {
    let start = out.len();
    for (k, f) in fields.iter().enumerate() {
        if k > 0 { out.push(sep); }
        if f.chars().any(|c| c == sep || c == '"' || c == '\n' || c == '\r') {
            out.push('"');
            out.push_str(&f.replace('"', "\"\""));
            out.push('"');
        } else {
            out.push_str(f);
        }
    }
    // a record of one empty field is written as "" so that it is not a blank line
    if !fields.is_empty() && out.len() == start { out.push_str("\"\""); }
    out.push('\n');
}

/// `frame.to_csv(None, sep=..., header=..., index=False, float_format=..., na_rep=...,
/// columns=...)`. A name in `columns` that is not in the frame panics (pandas raises
/// KeyError).
pub fn to_csv(frame: &Frame, opt: &WriteOptions) -> String {
    let idx: Vec<usize> = match &opt.columns {
        None => (0..frame.cols.len()).collect(),
        Some(cs) => cs.iter().map(|c| frame.names.iter().position(|n| n == c).unwrap_or_else(|| panic!("to_csv: no column {c}"))).collect(),
    };
    let mut out = String::new();
    if opt.header {
        let h: Vec<String> = idx.iter().map(|&k| frame.names[k].clone()).collect();
        write_row(&mut out, &h, opt.sep);
    }
    let mut row = Vec::with_capacity(idx.len());
    for r in 0..frame.nrows() {
        row.clear();
        for &k in &idx { row.push(cell(&frame.cols[k], r, opt)); }
        write_row(&mut out, &row, opt.sep);
    }
    out
}
