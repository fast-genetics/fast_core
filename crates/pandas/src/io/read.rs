// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `TextReader` (`pandas/_libs/parsers.pyx`) and the parts of `CParserWrapper`,
//! `ParserBase` and `TextFileReader` (`pandas/io/parsers/`) that `read_csv` goes through.

use std::collections::HashSet;

use super::number::{parse_double, py_float, py_int_str, py_repr_str, str_to_int64, str_to_uint64, to_boolean, IntErr, UintState};
use super::tokenizer::Tokenizer;
use super::{Column, Dtype, ErrorClass, Frame, Header, Obj, ReadError, ReadOptions, Sep, Usecols};

const STR_NA_VALUES: [&str; 19] = [
    "-1.#IND", "1.#QNAN", "1.#IND", "-1.#QNAN", "#N/A N/A", "#N/A", "N/A", "n/a", "NA", "<NA>", "#NA", "NULL", "null", "NaN", "-NaN",
    "nan", "-nan", "", "None",
];
const DEFAULT_BUFFER_HEURISTIC: usize = 1 << 20;

fn err(class: ErrorClass, message: impl Into<String>) -> ReadError { ReadError { class, message: message.into() } }
fn parser_err(m: String) -> ReadError { err(ErrorClass::ParserError, format!("Error tokenizing data. C error: {m}")) }

/// A column label: an int (no header, no names) or a str.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Label { Int(usize), Str(String) }

impl Label {
    fn text(&self) -> String { match self { Label::Int(i) => i.to_string(), Label::Str(s) => s.clone() } }
    fn repr(&self) -> String { match self { Label::Int(i) => i.to_string(), Label::Str(s) => py_repr_str(s) } }
}

fn decode(b: &[u8]) -> Result<String, ReadError> {
    match std::str::from_utf8(b) {
        Ok(s) => Ok(s.to_string()),
        Err(e) => {
            let p = e.valid_up_to();
            let what = match e.error_len() { None => "unexpected end of data", Some(_) if (0x80..0xc2).contains(&b[p]) || b[p] > 0xf4 => "invalid start byte", Some(_) => "invalid continuation byte" };
            Err(err(ErrorClass::UnicodeDecodeError, format!("'utf-8' codec can't decode byte 0x{:02x} in position {p}: {what}", b[p])))
        }
    }
}

/// `_clean_na_values(na_values, keep_default_na=True)`: the NA strings and the NA floats.
fn clean_na_values(na: &Option<Vec<String>>) -> (HashSet<Vec<u8>>, Vec<f64>) {
    let mut set: HashSet<String> = STR_NA_VALUES.iter().map(|s| s.to_string()).collect();
    let mut fv = Vec::new();
    if let Some(vals) = na {
        for x in vals {
            // _stringify_na_values
            set.insert(x.clone());
            if let Some(v) = py_float(x) {
                if v.is_finite() {
                    if v == v.trunc() {
                        let i = format!("{:.0}", v);
                        let i = if i == "-0" { "0".to_string() } else { i };
                        set.insert(format!("{i}.0"));
                        set.insert(i);
                    }
                    set.insert(fast_numpy::text::repr_float(v));
                }
            }
            if let Some(i) = py_int_str(x) { set.insert(i); }
        }
        // _floatify_na_values over the whole set
        for s in &set {
            if let Some(v) = py_float(s) {
                if !v.is_nan() { fv.push(v); }
            }
        }
    }
    (set.into_iter().map(|s| s.into_bytes()).collect(), fv)
}

/// A column of one piece before `_maybe_upcast`: bool keeps pandas' NA byte (255).
enum Raw { Int(Vec<i64>), UInt(Vec<u64>), Float(Vec<f64>), Bool(Vec<u8>), Obj(Vec<Obj>) }

enum ConvErr { Overflow, Value, Err(ReadError) }

struct Reader<'a> {
    tok: Tokenizer<'a>,
    parser_start: usize,
    header: Option<Vec<String>>,
    names: Option<Vec<String>>,
    table_width: usize,
    usecols_names: Option<Vec<String>>,
    usecols_pos: Option<Vec<usize>>,
    dtype: Vec<(String, Dtype)>,
    na_set: HashSet<Vec<u8>>,
    na_fset: Vec<f64>,
    buffer_lines: usize,
}

impl<'a> Reader<'a> {
    fn has_usecols(&self) -> bool { self.usecols_names.is_some() || self.usecols_pos.is_some() }
    fn n_usecols(&self) -> usize { self.usecols_names.as_ref().map(|u| u.len()).or(self.usecols_pos.as_ref().map(|u| u.len())).unwrap_or(0) }
    fn tokenize(&mut self, n: Option<usize>) -> Result<(), ReadError> { self.tok.tokenize(n).map_err(parser_err) }

    fn in_usecols(&self, i: usize, name: &Option<String>) -> bool {
        if let Some(p) = &self.usecols_pos { return p.contains(&i); }
        if let Some(u) = &self.usecols_names { return name.as_ref().is_some_and(|n| u.contains(n)); }
        true
    }

    /// `_get_column_name`
    fn column_name(&self, i: usize, nused: usize) -> Option<String> {
        if self.has_usecols() && self.names.is_some() {
            let names = self.names.as_ref().unwrap();
            if names.len() == self.n_usecols() { names.get(nused).cloned() } else { names.get(i).cloned() }
        } else if let Some(h) = &self.header {
            if i >= h.len() { Some(i.to_string()) } else { Some(h[i].clone()) }
        } else {
            None
        }
    }

    fn word(&self, r: usize, i: usize) -> &[u8] { self.tok.word(r, i) }

    fn try_int64(&self, i: usize, start: usize, end: usize) -> Result<Option<(Vec<i64>, usize)>, ConvErr> {
        let mut v = Vec::with_capacity(end - start);
        let mut na = 0;
        for r in start..end {
            let w = self.word(r, i);
            if self.na_set.contains(w) { na += 1; v.push(i64::MIN); continue; }
            match str_to_int64(w) {
                Ok(x) => v.push(x),
                Err(IntErr::Overflow) => return Err(ConvErr::Overflow),
                Err(_) => return Ok(None),
            }
        }
        Ok(Some((v, na)))
    }

    fn try_uint64(&self, i: usize, start: usize, end: usize) -> Result<Option<Vec<u64>>, ConvErr> {
        let mut st = UintState::default();
        let mut v = Vec::with_capacity(end - start);
        for r in start..end {
            let w = self.word(r, i);
            if self.na_set.contains(w) { st.seen_null = true; v.push(0); continue; }
            match str_to_uint64(&mut st, w) {
                Ok(x) => v.push(x),
                Err(IntErr::Overflow) => return Err(ConvErr::Overflow),
                Err(_) => return Ok(None),
            }
        }
        if st.seen_uint && (st.seen_sint || st.seen_null) { return Err(ConvErr::Value); }
        if st.seen_sint { return Err(ConvErr::Overflow); }
        Ok(Some(v))
    }

    fn try_double(&self, i: usize, start: usize, end: usize) -> Option<(Vec<f64>, usize)> {
        let mut v = Vec::with_capacity(end - start);
        let mut na = 0;
        for r in start..end {
            let w = self.word(r, i);
            if self.na_set.contains(w) { na += 1; v.push(f64::NAN); continue; }
            let x = parse_double(w)?;
            if !self.na_fset.is_empty() && self.na_fset.iter().any(|&f| f == x) { na += 1; v.push(f64::NAN); } else { v.push(x); }
        }
        Some((v, na))
    }

    fn try_bool(&self, i: usize, start: usize, end: usize) -> Option<(Vec<u8>, usize)> {
        let mut v = Vec::with_capacity(end - start);
        let mut na = 0;
        for r in start..end {
            let w = self.word(r, i);
            if self.na_set.contains(w) { na += 1; v.push(255); continue; }
            if w == b"True" || w == b"TRUE" || w == b"true" { v.push(1); continue; }
            if w == b"False" || w == b"FALSE" || w == b"false" { v.push(0); continue; }
            v.push(to_boolean(w)? as u8);
        }
        Some((v, na))
    }

    fn string_convert(&self, i: usize, start: usize, end: usize, na_filter: bool) -> Result<(Vec<Obj>, usize), ReadError> {
        let mut v = Vec::with_capacity(end - start);
        let mut na = 0;
        for r in start..end {
            let w = self.word(r, i);
            if na_filter && self.na_set.contains(w) { na += 1; v.push(Obj::Float(f64::NAN)); continue; }
            v.push(Obj::Str(decode(w)?));
        }
        Ok((v, na))
    }

    /// `_convert_with_dtype` for the inferred order int64, float64, bool, object.
    fn convert_inferred(&self, k: usize, i: usize, start: usize, end: usize) -> Result<Option<(Raw, usize)>, ConvErr> {
        match k {
            0 => match self.try_int64(i, start, end) {
                Ok(Some((v, na))) => Ok(Some((Raw::Int(v), na))),
                Ok(None) => Ok(None),
                Err(ConvErr::Overflow) => Ok(self.try_uint64(i, start, end)?.map(|v| (Raw::UInt(v), 0))),
                Err(e) => Err(e),
            },
            1 => Ok(self.try_double(i, start, end).map(|(v, na)| (Raw::Float(v), na))),
            2 => Ok(self.try_bool(i, start, end).map(|(v, na)| (Raw::Bool(v), na))),
            _ => self.string_convert(i, start, end, true).map(|(v, na)| Some((Raw::Obj(v), na))).map_err(ConvErr::Err),
        }
    }

    /// `_convert_tokens` followed by `_maybe_upcast`.
    fn convert_tokens(&self, i: usize, start: usize, end: usize, dtype: Option<Dtype>) -> Result<Column, ReadError> {
        let (res, na) = match dtype {
            Some(Dtype::Str) => {
                let (v, na) = self.string_convert(i, start, end, true)?;
                (Raw::Obj(v), na)
            }
            Some(Dtype::Float64) => match self.try_double(i, start, end) {
                Some((v, na)) => (Raw::Float(v), na),
                None => {
                    let (res, na) = self.infer(i, start, end)?;
                    match res {
                        Raw::Bool(b) => {
                            let v = b.iter().map(|&x| if x == 255 { f64::NAN } else { x as f64 }).collect();
                            return Ok(Column::Float(v));
                        }
                        Raw::Int(v) => (Raw::Float(v.iter().map(|&x| x as f64).collect()), na),
                        Raw::UInt(v) => (Raw::Float(v.iter().map(|&x| x as f64).collect()), na),
                        Raw::Float(v) => (Raw::Float(v), na),
                        Raw::Obj(v) => {
                            // astype(float64) of the object array, then the "safe" check
                            for o in &v {
                                if let Obj::Str(s) = o {
                                    if py_float(s).is_none() {
                                        return Err(err(ErrorClass::ValueError, format!("could not convert string to float: {}", py_repr_str(s))));
                                    }
                                }
                            }
                            return Err(err(ErrorClass::ValueError, format!("cannot safely convert passed user dtype of float64 for object dtyped data in column {i}")));
                        }
                    }
                }
            },
            None => self.infer(i, start, end)?,
        };
        Ok(upcast(res, na))
    }

    fn infer(&self, i: usize, start: usize, end: usize) -> Result<(Raw, usize), ReadError> {
        for k in 0..4 {
            match self.convert_inferred(k, i, start, end) {
                Ok(Some(r)) => return Ok(r),
                Ok(None) => continue,
                Err(ConvErr::Value) => {
                    let (v, na) = self.string_convert(i, start, end, false)?;
                    return Ok((Raw::Obj(v), na));
                }
                Err(ConvErr::Overflow) => {
                    let (v, na) = self.string_convert(i, start, end, true)?;
                    return Ok((Raw::Obj(v), na));
                }
                Err(ConvErr::Err(e)) => return Err(e),
            }
        }
        unreachable!()
    }

    /// `_convert_column_data`: the columns of rows [parser_start, parser_start + rows).
    fn convert_column_data(&mut self, rows: Option<usize>) -> Result<Vec<(usize, Column)>, ReadError> {
        let start = self.parser_start;
        let end = match rows { None => self.tok.lines, Some(r) => (start + r).min(self.tok.lines) };
        let num_cols = self.tok.line_fields[..self.tok.lines].iter().copied().max().unwrap_or(0);
        let names_larger = self.names.as_ref().is_some_and(|n| !n.is_empty() && n.len() > num_cols);
        if self.table_width > num_cols && ((self.has_usecols() && self.n_usecols() > 0 && self.table_width < self.n_usecols()) || names_larger) {
            return Err(err(ErrorClass::ParserError, format!("Too many columns specified: expected {} and found {num_cols}", self.table_width)));
        }
        if let Some(p) = &self.usecols_pos {
            let mut missing: Vec<usize> = p.iter().copied().filter(|&c| c >= num_cols).collect();
            missing.sort();
            if !missing.is_empty() {
                let m: Vec<String> = missing.iter().map(|x| x.to_string()).collect();
                return Err(err(ErrorClass::ParserError, format!("Defining usecols with out-of-bounds indices is not allowed. [{}] are out of bounds.", m.join(", "))));
            }
        }
        let mut out = Vec::new();
        let mut nused = 0;
        for i in 0..self.table_width {
            if self.has_usecols() && self.n_usecols() > 0 && nused == self.n_usecols() { break; }
            let name = self.column_name(i, nused);
            if self.has_usecols() && !self.in_usecols(i, &name) { continue; }
            nused += 1;
            let dt = name.as_ref().and_then(|n| self.dtype.iter().find(|(k, _)| k == n).map(|(_, d)| *d));
            out.push((i, self.convert_tokens(i, start, end, dt)?));
        }
        self.parser_start += end - start;
        Ok(out)
    }

    /// `_read_rows(rows, trim)`: `None` is StopIteration.
    fn read_rows(&mut self, rows: Option<usize>) -> Result<Option<Vec<(usize, Column)>>, ReadError> {
        match rows {
            Some(r) => {
                let buffered = self.tok.lines as i64 - self.parser_start as i64;
                if buffered < r as i64 { self.tokenize(Some((r as i64 - buffered) as usize))?; }
            }
            None => self.tokenize(None)?,
        }
        if self.parser_start >= self.tok.lines { return Ok(None); }
        let cols = self.convert_column_data(rows)?;
        if let Some((_, c)) = cols.first() {
            let n = c.len();
            self.tok.consume_rows(n);
            self.parser_start -= n;
        }
        Ok(Some(cols))
    }

    /// `read_low_memory(rows)` and `_concatenate_chunks`, or `read(rows)`.
    fn read(&mut self, rows: Option<usize>, low_memory: bool) -> Result<Option<Vec<(usize, Column)>>, ReadError> {
        if !low_memory { return self.read_rows(rows); }
        let mut chunks: Vec<Vec<(usize, Column)>> = Vec::new();
        let mut rows_read = 0;
        loop {
            let crows = match rows { None => self.buffer_lines, Some(r) => { if rows_read >= r { break; } self.buffer_lines.min(r - rows_read) } };
            match self.read_rows(Some(crows))? {
                None => break,
                Some(c) => {
                    if c.is_empty() { break; }
                    rows_read += c[0].1.len();
                    chunks.push(c);
                }
            }
        }
        if chunks.is_empty() { return Ok(None); }
        let keys: Vec<usize> = chunks[0].iter().map(|(k, _)| *k).collect();
        let mut out = Vec::new();
        for (j, k) in keys.into_iter().enumerate() {
            let parts: Vec<Column> = chunks.iter_mut().map(|c| std::mem::replace(&mut c[j].1, Column::Int(Vec::new()))).collect();
            out.push((k, concat(parts)));
        }
        Ok(Some(out))
    }
}

fn upcast(r: Raw, na: usize) -> Column {
    match r {
        Raw::Int(v) => if na > 0 { Column::Float(v.iter().map(|&x| if x == i64::MIN { f64::NAN } else { x as f64 }).collect()) } else { Column::Int(v) },
        Raw::UInt(v) => if na > 0 { Column::Float(v.iter().map(|&x| if x == u64::MAX { f64::NAN } else { x as f64 }).collect()) } else { Column::UInt(v) },
        Raw::Float(v) => Column::Float(v),
        Raw::Bool(v) => if na > 0 {
            Column::Obj(v.iter().map(|&x| if x == 255 { Obj::Float(f64::NAN) } else { Obj::Bool(x == 1) }).collect())
        } else { Column::Bool(v.iter().map(|&x| x == 1).collect()) },
        Raw::Obj(v) => Column::Obj(v),
    }
}

fn to_obj(c: Column) -> Vec<Obj> {
    match c {
        Column::Int(v) => v.into_iter().map(Obj::Int).collect(),
        Column::UInt(v) => v.into_iter().map(|x| if x > i64::MAX as u64 { Obj::UInt(x) } else { Obj::Int(x as i64) }).collect(),
        Column::Float(v) => v.into_iter().map(Obj::Float).collect(),
        Column::Bool(v) => v.into_iter().map(Obj::Bool).collect(),
        Column::Obj(v) => v,
    }
}

/// `concat_compat` of the pieces of one column.
fn concat(parts: Vec<Column>) -> Column {
    if parts.len() == 1 { return parts.into_iter().next().unwrap(); }
    let kinds: HashSet<&str> = parts.iter().map(|c| c.dtype()).collect();
    if kinds.len() == 1 {
        let mut it = parts.into_iter();
        let mut first = it.next().unwrap();
        for c in it {
            match (&mut first, c) {
                (Column::Int(a), Column::Int(b)) => a.extend(b),
                (Column::UInt(a), Column::UInt(b)) => a.extend(b),
                (Column::Float(a), Column::Float(b)) => a.extend(b),
                (Column::Bool(a), Column::Bool(b)) => a.extend(b),
                (Column::Obj(a), Column::Obj(b)) => a.extend(b),
                _ => unreachable!(),
            }
        }
        return first;
    }
    if kinds.contains("object") {
        return Column::Obj(parts.into_iter().flat_map(to_obj).collect());
    }
    // numpy's common type of int64, uint64, float64 and bool
    let has_b = kinds.contains("bool");
    let target = if kinds.contains("float64") || (kinds.contains("int64") && kinds.contains("uint64")) { "float64" } else if kinds.contains("int64") { "int64" } else { "uint64" };
    let merged = match target {
        "float64" => Column::Float(parts.into_iter().flat_map(|c| -> Vec<f64> {
            match c { Column::Int(v) => v.iter().map(|&x| x as f64).collect(), Column::UInt(v) => v.iter().map(|&x| x as f64).collect(), Column::Float(v) => v, Column::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(), _ => unreachable!() }
        }).collect()),
        "int64" => Column::Int(parts.into_iter().flat_map(|c| -> Vec<i64> {
            match c { Column::Int(v) => v, Column::Bool(v) => v.iter().map(|&x| x as i64).collect(), _ => unreachable!() }
        }).collect()),
        _ => Column::UInt(parts.into_iter().flat_map(|c| -> Vec<u64> {
            match c { Column::UInt(v) => v, Column::Bool(v) => v.iter().map(|&x| x as u64).collect(), _ => unreachable!() }
        }).collect()),
    };
    if has_b { Column::Obj(to_obj(merged)) } else { merged }
}

/// The state of a reading: the C reader and what the Python wrapper keeps.
struct Wrapper<'a> {
    reader: Reader<'a>,
    /// the labels after the usecols filter (`self.names` / `orig_names`)
    names: Vec<Label>,
    usecols_len: Option<usize>,
    usecols_names: Option<Vec<String>>,
    usecols_pos: Option<Vec<usize>>,
    dtype: Vec<(String, Dtype)>,
    low_memory: bool,
    first_chunk: bool,
}

fn dedup<T: PartialEq + Clone>(v: &[T]) -> Vec<T> {
    let mut o: Vec<T> = Vec::new();
    for x in v { if !o.contains(x) { o.push(x.clone()); } }
    o
}

fn open<'a>(bytes: &'a [u8], opt: &ReadOptions) -> Result<Wrapper<'a>, ReadError> {
    let (delim_ws, delim) = match opt.sep { Sep::Whitespace => (true, b','), Sep::Char(c) => (false, c) };
    if let Some(n) = &opt.names {
        if dedup(n).len() != n.len() { return Err(err(ErrorClass::ValueError, "Duplicate names are not allowed.")); }
    }
    let header_row = match opt.header { Header::Row0 => true, Header::None => false, Header::Infer => opt.names.is_none() };
    let (usecols_names, usecols_pos) = match &opt.usecols {
        None => (None, None),
        Some(Usecols::Names(n)) => (Some(dedup(n)), None),
        Some(Usecols::Positions(p)) => (None, Some(dedup(p))),
    };
    let (na_set, na_fset) = clean_na_values(&opt.na_values);
    let mut tok = Tokenizer::new(bytes, delim_ws, delim);
    tok.usecols = opt.usecols.is_some();
    let mut r = Reader {
        tok, parser_start: 0, header: None, names: opt.names.clone(), table_width: 0, usecols_names: usecols_names.clone(),
        usecols_pos: usecols_pos.clone(), dtype: opt.dtype.clone(), na_set, na_fset, buffer_lines: 1,
    };
    // _get_header
    let mut header: Option<Vec<String>> = None;
    let mut data_line = 0usize;
    let mut field_count;
    if header_row {
        r.tok.header_end = 0;
        r.parser_start = 1;
        if r.tok.lines < 1 { r.tokenize(Some(2))?; }
        let mut this = Vec::new();
        let mut unnamed = Vec::new();
        if r.tok.lines > 0 {
            for i in 0..r.tok.line_fields[0] {
                let mut name = decode(r.tok.word(0, i))?;
                if name.is_empty() { name = format!("Unnamed: {i}"); unnamed.push(i); }
                this.push(name);
            }
        }
        // mangle duplicates: named columns first, then unnamed
        let order: Vec<usize> = (0..this.len()).filter(|i| !unnamed.contains(i)).chain(unnamed.iter().copied()).collect();
        let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
        for i in order {
            let mut col = this[i].clone();
            let old = col.clone();
            let mut cur = counts.get(&col).copied().unwrap_or(0);
            if cur > 0 {
                while cur > 0 {
                    counts.insert(old.clone(), cur + 1);
                    col = format!("{old}.{cur}");
                    if this.contains(&col) { cur += 1; } else { cur = counts.get(&col).copied().unwrap_or(0); }
                }
                if let Some(d) = r.dtype.iter().find(|(k, _)| *k == old).map(|(_, d)| *d) {
                    if !r.dtype.iter().any(|(k, _)| *k == col) { r.dtype.push((col.clone(), d)); }
                }
            }
            this[i] = col.clone();
            counts.insert(col, cur + 1);
        }
        data_line = 1;
        header = Some(match &opt.names { Some(n) => n.clone(), None => this });
    } else if let Some(n) = &opt.names {
        r.tok.header_end = u64::MAX;
        if r.tok.lines < 1 {
            if !r.has_usecols() { r.tok.expected_fields = n.len() as i64; }
            r.tokenize(Some(1))?;
        }
        header = Some(n.clone());
        field_count = if r.tok.lines < 1 { n.len() } else { r.tok.line_fields[0] };
        if !r.has_usecols() { r.tok.expected_fields = field_count.max(n.len()) as i64; }
    } else {
        r.tok.header_end = u64::MAX;
        if r.tok.lines < 1 { r.tokenize(Some(1))?; }
    }
    let mut leading = 0;
    if let Some(h) = &header {
        if r.tok.lines < data_line + 1 {
            field_count = h.len();
        } else {
            field_count = r.tok.line_fields[data_line];
            if let Some(n) = &opt.names { field_count = field_count.max(n.len()); }
            let passed = h.len();
            if r.has_usecols() {
                let nuse = r.n_usecols();
                if nuse == passed {
                } else if opt.names.is_none() && nuse < passed {
                    leading = field_count - passed;
                } else if passed != field_count {
                    return Err(err(ErrorClass::ValueError, "Number of passed names did not match number of header fields in the file"));
                }
            } else if passed < field_count {
                leading = field_count - passed;
            }
        }
    } else {
        field_count = r.tok.line_fields[0];
    }
    if leading > 0 {
        return Err(err(ErrorClass::Unsupported, "the first data row has more fields than the header or names: pandas would make the leading fields an index"));
    }
    r.header = header.clone();
    r.table_width = field_count;
    if r.table_width == 0 { return Err(err(ErrorClass::EmptyDataError, "No columns to parse from file")); }
    let heuristic = DEFAULT_BUFFER_HEURISTIC / r.table_width;
    let mut b = 1;
    while b * 2 < heuristic { b *= 2; }
    r.buffer_lines = b;

    // CParserWrapper.__init__
    let mut names: Vec<Label> = match &header { Some(h) => h.iter().map(|s| Label::Str(s.clone())).collect(), None => (0..r.table_width).map(Label::Int).collect() };
    let usecols_len = usecols_names.as_ref().map(|u| u.len()).or(usecols_pos.as_ref().map(|u| u.len()));
    let in_use = |i: usize, n: &Label| -> bool {
        if let Some(p) = &usecols_pos { return p.contains(&i) || matches!(n, Label::Int(k) if p.contains(k)); }
        if let Some(u) = &usecols_names { return matches!(n, Label::Str(s) if u.contains(s)); }
        true
    };
    let missing_msg = |names: &[Label]| -> Option<ReadError> {
        let missing: Vec<String> = match (&usecols_names, &usecols_pos) {
            (Some(u), _) => u.iter().filter(|c| !names.contains(&Label::Str((*c).clone()))).map(|c| py_repr_str(c)).collect(),
            (_, Some(p)) => { let mut p = p.clone(); p.sort(); p.iter().filter(|c| !names.contains(&Label::Int(**c))).map(|c| Label::Int(*c).repr()).collect() }
            _ => vec![],
        };
        if missing.is_empty() { None } else {
            Some(err(ErrorClass::ValueError, format!("Usecols do not match columns, columns expected but not found: [{}]", missing.join(", "))))
        }
    };
    if let Some(ul) = usecols_len.filter(|&l| l > 0) {
        if usecols_names.is_some() {
            if let Some(e) = missing_msg(&names) { return Err(e); }
        }
        if names.len() > ul {
            names = names.iter().enumerate().filter(|(i, n)| in_use(*i, n)).map(|(_, n)| n.clone()).collect();
        }
        if names.len() < ul {
            if let Some(e) = missing_msg(&names) { return Err(e); }
        }
    }
    Ok(Wrapper { reader: r, names, usecols_len, usecols_names, usecols_pos, dtype: opt.dtype.clone(), low_memory: opt.low_memory, first_chunk: true })
}

impl<'a> Wrapper<'a> {
    fn filter_usecols(&self, names: Vec<Label>) -> Vec<Label> {
        match self.usecols_len {
            Some(l) if names.len() != l => names.into_iter().enumerate().filter(|(i, n)| {
                if let Some(p) = &self.usecols_pos { return p.contains(i) || matches!(n, Label::Int(k) if p.contains(k)); }
                if let Some(u) = &self.usecols_names { return matches!(n, Label::Str(s) if u.contains(s)); }
                true
            }).map(|(_, n)| n).collect(),
            _ => names,
        }
    }

    /// `CParserWrapper.read(nrows)` and the frame of `TextFileReader.read`; `None` at the end.
    fn read(&mut self, nrows: Option<usize>) -> Result<Option<Frame>, ReadError> {
        match self.reader.read(nrows, self.low_memory)? {
            None => {
                if !self.first_chunk { return Ok(None); }
                self.first_chunk = false;
                let names = self.filter_usecols(dedup_names(&self.names));
                let mut f = Frame::default();
                for n in names {
                    let t = n.text();
                    let d = self.dtype.iter().find(|(k, _)| matches!(&n, Label::Str(s) if s == k)).map(|(_, d)| *d);
                    f.cols.push(if d == Some(Dtype::Float64) { Column::Float(vec![]) } else { Column::Obj(vec![]) });
                    f.names.push(t);
                }
                Ok(Some(f))
            }
            Some(data) => {
                self.first_chunk = false;
                let mut names = dedup_names(&self.names);
                if self.usecols_len.is_some() { names = self.filter_usecols(names); }
                let mut f = Frame::default();
                for (n, (_, c)) in names.into_iter().zip(data) {
                    f.names.push(n.text());
                    f.cols.push(c);
                }
                Ok(Some(f))
            }
        }
    }
}

/// `dedup_names`: later duplicates become `name.1`, `name.2`, ... (the header was already
/// renamed by the C reader; this matters only for integer labels, which never repeat).
fn dedup_names(names: &[Label]) -> Vec<Label> {
    let mut out: Vec<Label> = Vec::new();
    let mut counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for n in names {
        match n {
            Label::Str(s) => {
                let mut col = s.clone();
                let mut cur = counts.get(&col).copied().unwrap_or(0);
                while cur > 0 {
                    counts.insert(col.clone(), cur + 1);
                    col = format!("{col}.{cur}");
                    cur = counts.get(&col).copied().unwrap_or(0);
                }
                counts.insert(col.clone(), cur + 1);
                out.push(Label::Str(col));
            }
            l => out.push(l.clone()),
        }
    }
    out
}

/// `pd.read_csv(f, sep=..., header=..., names=..., usecols=..., na_values=..., dtype=...,
/// low_memory=...)` of the bytes of a file.
pub fn read_csv(bytes: &[u8], opt: &ReadOptions) -> Result<Frame, ReadError> {
    let mut w = open(bytes, opt)?;
    Ok(w.read(None)?.unwrap_or_default())
}

/// `pd.read_csv(f, ..., iterator=True, chunksize=n)`: the errors of opening the reader now,
/// those of reading with the chunk they arise in. After an error the iterator ends.
pub fn read_csv_chunks<'a>(bytes: &'a [u8], opt: &ReadOptions, chunksize: usize) -> Result<Chunks<'a>, ReadError> {
    Ok(Chunks { w: open(bytes, opt)?, chunksize, done: false })
}

/// The chunks of [`read_csv_chunks`].
pub struct Chunks<'a> {
    w: Wrapper<'a>,
    chunksize: usize,
    done: bool,
}

impl<'a> Iterator for Chunks<'a> {
    type Item = Result<Frame, ReadError>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.done { return None; }
        match self.w.read(Some(self.chunksize)) {
            Ok(Some(f)) => Some(Ok(f)),
            Ok(None) => { self.done = true; None }
            Err(e) => { self.done = true; Some(Err(e)) }
        }
    }
}
