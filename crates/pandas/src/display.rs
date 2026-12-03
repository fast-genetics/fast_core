// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The text pandas 2.3.3 prints for frames and series, character for character
//! (`pandas/io/formats/format.py`, `string.py`, `printing.py`), when the display options are
//! set as a script sets them (not in an interactive session, so the terminal size plays no
//! part) and floats are written by a `display.float_format` of the form `'{:.Nf}'.format`.
//!
//! * [`frame_repr`]: `str(df)` / `print(df)`: the index on the left, numeric column headers
//!   with a leading space, every column right-justified, rows cut to the first and last
//!   `min_rows / 2` when there are more than `max_rows` (with `[R rows x C columns]` below),
//!   columns cut to the first and last `max_columns / 2` when there are more, and the columns
//!   wrapped in blocks ending with ` \` when a line would be wider than `display.width`.
//! * [`frame_to_string`]: `df.to_string(index=...)`, which neither cuts nor wraps.
//! * [`series_repr`]: `str(series)`, with its footer line (`dtype: float64`, and `Name:` and
//!   `Length:` where pandas writes them).
//!
//! Not handled: empty frames and series, MultiIndex, index or column names (`.name`), dtypes
//! other than float64, int64 and object, and `display.max_columns = 0` or `max_rows = 0`
//! (which ask for the terminal's size).

/// One value of an object column: a Python float (or `numpy.float64`), int, or str.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell { Float(f64), Int(i64), Str(String) }

/// A column with its dtype: float64, int64, object of str only, or object of mixed values
/// (as a column made from a list of floats and the string `'NA'`).
#[derive(Clone, Debug, PartialEq)]
pub enum Col { Float(Vec<f64>), Int(Vec<i64>), Str(Vec<String>), Obj(Vec<Cell>) }

impl Col {
    pub fn len(&self) -> usize {
        match self { Col::Float(v) => v.len(), Col::Int(v) => v.len(), Col::Str(v) => v.len(), Col::Obj(v) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    fn is_numeric(&self) -> bool { matches!(self, Col::Float(_) | Col::Int(_)) }
    fn dtype(&self) -> &'static str {
        match self { Col::Float(_) => "float64", Col::Int(_) => "int64", _ => "object" }
    }
    fn take(&self, rows: &[usize]) -> Col {
        match self {
            Col::Float(v) => Col::Float(rows.iter().map(|&i| v[i]).collect()),
            Col::Int(v) => Col::Int(rows.iter().map(|&i| v[i]).collect()),
            Col::Str(v) => Col::Str(rows.iter().map(|&i| v[i].clone()).collect()),
            Col::Obj(v) => Col::Obj(rows.iter().map(|&i| v[i].clone()).collect()),
        }
    }
}

/// A frame: row labels (str), and named columns of equal length.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame { pub index: Vec<String>, pub columns: Vec<(String, Col)> }

/// The display options that matter here. `float_decimals` is N of
/// `display.float_format = '{:.Nf}'.format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub max_rows: usize,
    pub min_rows: usize,
    pub max_columns: usize,
    pub width: usize,
    pub max_colwidth: usize,
    pub float_decimals: usize,
}

impl Options {
    /// As LDSC sets them at start: `max_rows` 500, `max_columns` 500, `width` 1000,
    /// `max_colwidth` 1000, `float_format` `'{:.4f}'.format`, and `min_rows` left at 10.
    /// (`ldscore` sets `max_rows` to 200 before its summaries.)
    pub fn ldsc() -> Options { Options { max_rows: 500, min_rows: 10, max_columns: 500, width: 1000, max_colwidth: 1000, float_decimals: 4 } }
}

fn clen(s: &str) -> usize { s.chars().count() }

fn rjust(s: &str, w: usize) -> String { let n = clen(s); if n >= w { s.to_string() } else { format!("{}{s}", " ".repeat(w - n)) } }
fn ljust(s: &str, w: usize) -> String { let n = clen(s); if n >= w { s.to_string() } else { format!("{s}{}", " ".repeat(w - n)) } }
/// Python's `str.center`.
fn center(s: &str, w: usize) -> String {
    let n = clen(s);
    if n >= w { return s.to_string(); }
    let marg = w - n;
    let left = marg / 2 + (marg & w & 1);
    format!("{}{s}{}", " ".repeat(left), " ".repeat(marg - left))
}

/// `pprint_thing` with `escape_chars=("\t", "\r", "\n")`.
fn escape(s: &str) -> String { s.replace('\t', "\\t").replace('\r', "\\r").replace('\n', "\\n") }

/// `trim_front` of `pandas/core/indexes/base.py`.
fn trim_front(mut v: Vec<String>) -> Vec<String> {
    while !v.is_empty() && v.iter().all(|x| !x.is_empty() && x.starts_with(' ')) {
        for x in v.iter_mut() { x.remove(0); }
    }
    v
}

/// The labels of an object Index as `Index._format_flat` writes them.
fn format_labels(labels: &[String]) -> Vec<String> { trim_front(labels.iter().map(|l| format!(" {}", escape(l))).collect()) }

/// `_make_fixed_width`.
fn fixed_width(strings: Vec<String>, right: bool, minimum: usize, max_colwidth: usize) -> Vec<String> {
    if strings.is_empty() { return strings; }
    let mut max_len = strings.iter().map(|s| clen(s)).max().unwrap().max(minimum);
    if max_len > max_colwidth { max_len = max_colwidth; }
    strings.into_iter().map(|x| {
        let x = if max_colwidth > 3 && clen(&x) > max_len { format!("{}...", x.chars().take(max_len - 3).collect::<String>()) } else { x };
        if right { rjust(&x, max_len) } else { ljust(&x, max_len) }
    }).collect()
}

fn float_text(x: f64, o: &Options) -> String { fast_numpy::text::fixed(x, o.float_decimals) }

/// `format_array` of a column, before it is made fixed-width.
fn format_values(c: &Col, leading_space: bool, o: &Options) -> Vec<String> {
    let sp = if leading_space { " " } else { "" };
    match c {
        Col::Float(v) => v.iter().map(|&x| if x.is_nan() { "NaN".to_string() } else { float_text(x, o) }).collect(),
        // f"{x: d}": a space in place of the sign of a positive number
        Col::Int(v) => v.iter().map(|&x| if leading_space && x >= 0 { format!(" {x}") } else { format!("{x}") }).collect(),
        Col::Str(v) => v.iter().map(|s| format!("{sp}{}", escape(s))).collect(),
        Col::Obj(v) => v.iter().map(|cell| match cell {
            Cell::Float(x) if !x.is_nan() => float_text(*x, o),
            Cell::Float(_) => format!("{sp}NaN"),
            Cell::Int(i) => format!("{sp}{i}"),
            Cell::Str(s) => format!("{sp}{}", escape(s)),
        }).collect(),
    }
}

/// `printing.adjoin`.
fn adjoin(space: usize, lists: &[Vec<String>]) -> String {
    let k = lists.len();
    let lengths: Vec<usize> = lists.iter().enumerate().map(|(i, l)| l.iter().map(|s| clen(s)).max().unwrap_or(0) + if i + 1 < k { space } else { 0 }).collect();
    let max_n = lists.iter().map(|l| l.len()).max().unwrap_or(0);
    let cols: Vec<Vec<String>> = lists.iter().enumerate().map(|(i, l)| {
        let mut v = vec![" ".repeat(lengths[i]); max_n - l.len()];
        v.extend(l.iter().map(|s| ljust(s, lengths[i])));
        v
    }).collect();
    (0..max_n).map(|r| cols.iter().map(|c| c[r].as_str()).collect::<String>()).collect::<Vec<_>>().join("\n")
}

/// `_binify` of `string.py`: where the blocks of a wrapped frame end.
fn binify(cols: &[usize], line_width: isize) -> Vec<usize> {
    let mut bins = Vec::new();
    let mut curr: isize = 0;
    let last = cols.len().wrapping_sub(1);
    for (i, &w) in cols.iter().enumerate() {
        let wa = w as isize + 1;
        curr += wa;
        let wrap = if i == last { curr + 1 > line_width && i > 0 } else { curr + 2 > line_width && i > 0 };
        if wrap { bins.push(i); curr = wa; }
    }
    bins.push(cols.len());
    bins
}

/// `str(df)`: what `print(df)` writes for a frame with a str index, under the options `o`.
pub fn frame_repr(df: &Frame, o: &Options) -> String { render_frame(df, true, true, o) }

/// `df.to_string(index=index)`: the whole frame, neither cut nor wrapped.
pub fn frame_to_string(df: &Frame, index: bool, o: &Options) -> String { render_frame(df, index, false, o) }

fn render_frame(df: &Frame, index: bool, repr: bool, o: &Options) -> String {
    let nrows = df.index.len();
    let ncols = df.columns.len();
    assert!(nrows > 0 && ncols > 0, "empty frames are not handled");
    assert!(df.columns.iter().all(|(_, c)| c.len() == nrows), "columns of unequal length");
    let (max_rows, max_cols) = if repr { (o.max_rows, o.max_columns) } else { (0, 0) };
    assert!(!repr || (max_rows > 0 && max_cols > 0), "max_rows = 0 and max_columns = 0 ask for the terminal size: not handled");
    // _calc_max_rows_fitted / _adjust_max_rows
    let mut rows_fitted = max_rows;
    if rows_fitted > 0 && nrows > rows_fitted && o.min_rows > 0 { rows_fitted = o.min_rows.min(rows_fitted); }
    let trunc_v = rows_fitted > 0 && nrows > rows_fitted;
    let trunc_h = max_cols > 0 && ncols > max_cols;
    // truncate: the columns, then the rows
    let mut cols: Vec<usize> = (0..ncols).collect();
    let mut tr_col_num = 0;
    if trunc_h {
        let col_num = max_cols / 2;
        if col_num >= 1 { cols = (0..col_num).chain(ncols - col_num..ncols).collect(); } else { cols = (0..max_cols).collect(); }
        tr_col_num = if col_num >= 1 { col_num } else { max_cols };
    }
    let mut rows: Vec<usize> = (0..nrows).collect();
    let mut tr_row_num = 0;
    if trunc_v {
        let row_num = rows_fitted / 2;
        if row_num >= 1 { rows = (0..row_num).chain(nrows - row_num..nrows).collect(); tr_row_num = row_num; } else {
            rows = (0..max_rows.min(nrows)).collect();
            tr_row_num = max_rows;
        }
    }
    // the column labels and whether each takes a leading space (by label, the last column wins)
    // (pandas pairs the labels of the columns shown with the dtypes of the first columns of the
    // whole frame: the same columns unless the frame is cut)
    let fmt_cols = format_labels(&cols.iter().map(|&j| df.columns[j].0.clone()).collect::<Vec<_>>());
    let mut need = std::collections::HashMap::new();
    for (l, (_, c)) in fmt_cols.iter().zip(&df.columns) { need.insert(l.clone(), c.is_numeric()); }
    let mut strcols: Vec<Vec<String>> = Vec::new();
    for (k, &j) in cols.iter().enumerate() {
        let c = df.columns[j].1.take(&rows);
        let label = &fmt_cols[k];
        let head = if need.get(label).copied().unwrap_or(false) { format!(" {label}") } else { label.clone() };
        let hw = clen(&head);
        let vals = fixed_width(format_values(&c, index, o), true, hw, o.max_colwidth);
        let max_len = vals.iter().map(|s| clen(s)).max().unwrap_or(0).max(hw);
        let mut col = vec![rjust(&head, max_len)];
        col.extend(vals);
        strcols.push(col);
    }
    if index {
        let labels: Vec<String> = rows.iter().map(|&i| df.index[i].clone()).collect();
        let mut idx = vec![String::new()];
        idx.extend(fixed_width(format_labels(&labels), false, 0, o.max_colwidth));
        strcols.insert(0, idx);
    }
    let index_length = rows.len() + 1;
    if trunc_h {
        let at = if index { tr_col_num + 1 } else { tr_col_num };
        strcols.insert(at, vec![" ...".to_string(); index_length]);
    }
    if trunc_v {
        let dot_col = if trunc_h { Some(if index { tr_col_num + 1 } else { tr_col_num }) } else { None };
        for (ix, col) in strcols.iter_mut().enumerate() {
            let mut cwidth = clen(&col[tr_row_num]);
            let is_dot = dot_col == Some(ix);
            let dots = if cwidth > 3 || is_dot { "..." } else { ".." };
            let s = if ix == 0 && index { ljust(dots, cwidth) } else {
                if is_dot { cwidth = 4; }
                rjust(dots, cwidth)
            };
            col.insert(tr_row_num + 1, s);
        }
    }
    let mut text = if !repr { adjoin(1, &strcols) } else {
        // _join_multiline
        let mut lwidth = o.width as isize;
        let idx = if index { let i = strcols.remove(0); lwidth -= i.iter().map(|s| clen(s)).max().unwrap() as isize + 1; Some(i) } else { None };
        let widths: Vec<usize> = strcols.iter().map(|c| c.iter().map(|s| clen(s)).max().unwrap_or(0)).collect();
        let bins = binify(&widths, lwidth);
        let nbins = bins.len();
        let mut blocks = Vec::new();
        let mut start = 0;
        for (i, &end) in bins.iter().enumerate() {
            let mut row: Vec<Vec<String>> = strcols[start..end].to_vec();
            if let Some(ix) = &idx { row.insert(0, ix.clone()); }
            if nbins > 1 {
                let n = row.last().unwrap().len();
                if end <= strcols.len() && i < nbins - 1 {
                    let mut c = vec![" \\".to_string()];
                    c.extend(vec!["  ".to_string(); n - 1]);
                    row.push(c);
                } else {
                    row.push(vec![" ".to_string(); n]);
                }
            }
            blocks.push(adjoin(1, &row));
            start = end;
        }
        blocks.join("\n\n")
    };
    if repr && (trunc_h || trunc_v) { text.push_str(&format!("\n\n[{nrows} rows x {ncols} columns]")); }
    text
}

/// `str(series)` of a Series with a str index, including its footer line (`dtype: ...`,
/// after `Name: ...` when `name` is given and `Length: N` when the rows are cut). LDSC strips
/// `"\ndtype: float64"` / `"\ndtype: int64"` from it itself.
pub fn series_repr(index: &[String], values: &Col, name: Option<&str>, o: &Options) -> String {
    let n = index.len();
    assert!(n > 0 && values.len() == n, "empty or unequal series are not handled");
    let mut max_rows = o.max_rows;
    let trunc = max_rows > 0 && n > max_rows;
    let mut rows: Vec<usize> = (0..n).collect();
    let mut row_num = 0;
    if trunc {
        if o.min_rows > 0 { max_rows = o.min_rows.min(max_rows); }
        if max_rows == 1 { rows = vec![0]; row_num = 1; } else {
            row_num = max_rows / 2;
            rows = (0..row_num).chain(n - row_num..n).collect();
        }
    }
    let mut footer = Vec::new();
    if let Some(nm) = name { footer.push(format!("Name: {}", escape(nm))); }
    if trunc { footer.push(format!("Length: {n}")); }
    footer.push(format!("dtype: {}", values.dtype()));
    let mut fmt_index = format_labels(&rows.iter().map(|&i| index[i].clone()).collect::<Vec<_>>());
    let mut fmt_values = fixed_width(format_values(&values.take(&rows), true, o), true, 0, o.max_colwidth);
    if trunc {
        let width = clen(&fmt_values[row_num - 1]);
        let dots = if width > 3 { "..." } else { ".." };
        fmt_values.insert(row_num, center(dots, width));
        // the index list has its header (the name of the index) in front in pandas
        fmt_index.insert(row_num, String::new());
    }
    let mut text = adjoin(3, &[fmt_index, fmt_values]);
    text.push('\n');
    text.push_str(&footer.join(", "));
    text
}
