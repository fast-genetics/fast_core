// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Text tables as pandas 2.3.3 reads them with `read_csv` (the C engine) and writes them with
//! `DataFrame.to_csv`: every token split as the C tokenizer splits it, every column given the
//! type the C parser infers for it, every number with the bits `precise_xstrtod` and
//! `str_to_int64` give it, every error with pandas' class and text, and every byte of the
//! written table.
//!
//! * [`read_csv`] is `pd.read_csv(f, ...)`; [`read_csv_chunks`] is
//!   `pd.read_csv(f, ..., iterator=True, chunksize=n)`. The caller decompresses.
//! * The default `low_memory=True` is reproduced: the C parser converts a table in pieces
//!   of `buffer_lines` rows (the largest power of two below `2**20 // width`, where the
//!   width is the number of fields of the header, or of the first line), infers the type of
//!   each piece on its own and concatenates the pieces as `numpy.concatenate` would after
//!   `np_find_common_type` (int64 and float64 give float64; any object piece makes the
//!   column object, holding Python ints, floats and bools beside the strings; a bool piece
//!   with a numeric one gives object). A chunk of `read_csv_chunks` is cut in the same way.
//! * [`to_csv`] is `df.to_csv(path, sep=..., index=False, ...)`.
//!
//! Not reproduced (an error of class [`ErrorClass::Unsupported`]): a first data row with more
//! fields than the header (pandas makes the extra leading fields an index).
//! `UnicodeDecodeError` texts are close to Python's, not tested.

mod number;
mod read;
mod tokenizer;
mod write;

pub use number::{parse_double, precise_xstrtod, py_float, py_repr_str};
pub use read::{read_csv, read_csv_chunks, Chunks};
pub use write::to_csv;

/// One value of an object column. A missing value is `Float(NaN)` (pandas' `np.nan`).
#[derive(Clone, Debug, PartialEq)]
pub enum Obj {
    Str(String),
    Int(i64),
    /// a Python int above `i64::MAX`
    UInt(u64),
    Float(f64),
    Bool(bool),
}

impl Obj {
    pub fn is_na(&self) -> bool { matches!(self, Obj::Float(x) if x.is_nan()) }
    /// The text of a string value; `None` for anything else.
    pub fn as_str(&self) -> Option<&str> { if let Obj::Str(s) = self { Some(s) } else { None } }
}

/// A column with its numpy dtype: int64, uint64, float64, bool, object.
#[derive(Clone, Debug, PartialEq)]
pub enum Column {
    Int(Vec<i64>),
    UInt(Vec<u64>),
    Float(Vec<f64>),
    Bool(Vec<bool>),
    Obj(Vec<Obj>),
}

impl Column {
    pub fn len(&self) -> usize {
        match self { Column::Int(v) => v.len(), Column::UInt(v) => v.len(), Column::Float(v) => v.len(), Column::Bool(v) => v.len(), Column::Obj(v) => v.len() }
    }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// numpy's name of the dtype.
    pub fn dtype(&self) -> &'static str {
        match self { Column::Int(_) => "int64", Column::UInt(_) => "uint64", Column::Float(_) => "float64", Column::Bool(_) => "bool", Column::Obj(_) => "object" }
    }
}

/// A table: column labels (an integer label, as pandas gives without a header and without
/// `names`, is written as its decimal text) and columns of equal length.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Frame {
    pub names: Vec<String>,
    pub cols: Vec<Column>,
}

impl Frame {
    pub fn nrows(&self) -> usize { self.cols.first().map_or(0, |c| c.len()) }
    /// The first column of that name.
    pub fn col(&self, name: &str) -> Option<&Column> { self.names.iter().position(|n| n == name).map(|k| &self.cols[k]) }
}

/// `sep`: `Whitespace` is `sep=r'\s+'` (runs of blanks and tabs); `Char(b',')` the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sep { Whitespace, Char(u8) }

/// `header`: `Infer` (pandas' default: row 0 if `names` is not given, else none), `Row0`
/// (`header=0`) or `None` (`header=None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Header { Infer, Row0, None }

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Usecols { Names(Vec<String>), Positions(Vec<usize>) }

/// A forced column type: `str` (also `object`) or `float`/`np.float64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype { Str, Float64 }

#[derive(Clone, Debug)]
pub struct ReadOptions {
    pub sep: Sep,
    pub header: Header,
    pub names: Option<Vec<String>>,
    pub usecols: Option<Usecols>,
    /// added to pandas' default NA strings (`keep_default_na=True`)
    pub na_values: Option<Vec<String>>,
    /// by column name
    pub dtype: Vec<(String, Dtype)>,
    pub low_memory: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions { sep: Sep::Char(b','), header: Header::Infer, names: None, usecols: None, na_values: None, dtype: Vec::new(), low_memory: true }
    }
}

impl ReadOptions {
    /// `sep=r'\s+'`, the rest as pandas' defaults.
    pub fn whitespace() -> Self { ReadOptions { sep: Sep::Whitespace, ..Default::default() } }
}

/// The class of the exception pandas raises. `ParserError` and `EmptyDataError` are
/// subclasses of `ValueError` in pandas, so `except ValueError` catches all three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass { ParserError, EmptyDataError, ValueError, UnicodeDecodeError, Unsupported }

impl ErrorClass {
    pub fn name(&self) -> &'static str {
        match self {
            ErrorClass::ParserError => "ParserError",
            ErrorClass::EmptyDataError => "EmptyDataError",
            ErrorClass::ValueError => "ValueError",
            ErrorClass::UnicodeDecodeError => "UnicodeDecodeError",
            ErrorClass::Unsupported => "Unsupported",
        }
    }
}

/// The exception: its class and `str(e)`. (`str(e.args)` is `"('" + message + "',)"` with
/// Python's quoting of the message.)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadError {
    pub class: ErrorClass,
    pub message: String,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.message) }
}
impl std::error::Error for ReadError {}

/// Options of `to_csv(..., index=False)`.
#[derive(Clone, Debug)]
pub struct WriteOptions {
    pub sep: char,
    pub header: bool,
    /// `float_format='%.{p}f'`; `None` writes float64 columns as Python's `repr`
    pub float_format: Option<usize>,
    pub na_rep: String,
    pub columns: Option<Vec<String>>,
}

impl Default for WriteOptions {
    fn default() -> Self { WriteOptions { sep: ',', header: true, float_format: None, na_rep: String::new(), columns: None } }
}
