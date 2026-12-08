// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! R's serialization, version 3 in XDR, as `serialize()`, `saveRDS()` and `save()` of R 4.x
//! write it (src/main/serialize.c, src/main/saveload.c), for the data objects a model file
//! holds: NULL, logical, integer, double and character vectors, lists, pairlists and symbols,
//! with their attributes. Read and written byte for byte: an object read with [`read`] and
//! written with [`write`] gives the stream R wrote.
//!
//! * `saveRDS(x, file)` is the stream of `x`, gzip-compressed ([`read_rds`], [`write_rds`]).
//! * `save(a, b, file = f)` is the line `RDX3`, then the stream of a pairlist whose tags are
//!   the names and whose values are the objects, gzip-compressed ([`read_rda`], [`write_rda`]).
//!
//! What R writes in a compact form is read into the plain form and marked, so that it is
//! written back as R wrote it: the integer and real sequences of ALTREP (`1:n`,
//! `seq_len(n)`), and the wrappers R puts around a vector to carry "sorted" and "no NA"
//! ([`Altrep`]). Closures, environments, external pointers, S4 objects and byte code are not
//! data and are refused with a message.
//!
//! The compressed bytes of a file are zlib's and depend on its version; what is identical to
//! R is the stream inside. [`gunzip`] and [`gzip`] are the plain gzip container.
use std::io::{Read, Write};

/// An R object: its value and its attributes, in the order R holds them.
#[derive(Clone, Debug, PartialEq)]
pub struct Robj {
    pub value: Value,
    pub attrs: Vec<(String, Robj)>,
    /// The "gp" bits of the object's header as R wrote them (0 for nearly every data object).
    pub levels: u32,
    /// How R had stored the vector, when not plainly.
    pub altrep: Option<Altrep>,
}

/// The compact forms of R that are read into plain vectors.
#[derive(Clone, Debug, PartialEq)]
pub enum Altrep {
    /// `compact_intseq`: length, first value, step, as the three doubles R stores.
    IntSeq([f64; 3]),
    /// `compact_realseq`: the same for doubles.
    RealSeq([f64; 3]),
    /// `wrap_integer`, `wrap_real`, `wrap_logical`, `wrap_string`: the two integers of the
    /// wrapper's metadata (sortedness, no-NA).
    Wrap([i32; 2]),
    /// `deferred_string`: `as.character()` of a number vector that R had not yet carried out.
    /// The numbers and the second part of the state (the value of `scipen`).
    Deferred(Box<Robj>, Box<Robj>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    /// Logical: 0, 1 or `NA_INTEGER` (i32::MIN).
    Lgl(Vec<i32>),
    /// Integer, with `NA_INTEGER` as i32::MIN.
    Int(Vec<i32>),
    /// Double, bit for bit (NA_real_ is the NaN with payload 1954).
    Real(Vec<f64>),
    /// Character: `None` is NA_character_. With each string the encoding bits R wrote.
    Str(Vec<Rstring>),
    /// A list (VECSXP).
    List(Vec<Robj>),
    /// A pairlist (LISTSXP): tag and value of each node.
    Pairlist(Vec<(Option<String>, Robj)>),
    /// A symbol.
    Sym(String),
}

/// One element of a character vector.
#[derive(Clone, Debug, PartialEq)]
pub struct Rstring {
    pub text: Option<Vec<u8>>,
    /// The encoding bits of the CHARSXP: 64 for ASCII, 8 for UTF-8, 4 for Latin-1, 2 for bytes, 0 for native.
    pub levels: u32,
}

impl Rstring {
    pub fn new(s: &str) -> Rstring { Rstring { text: Some(s.as_bytes().to_vec()), levels: if s.is_ascii() { 64 } else { 8 } } }
    pub fn na() -> Rstring { Rstring { text: None, levels: 0 } }
    pub fn as_str(&self) -> Option<&str> { self.text.as_deref().and_then(|b| std::str::from_utf8(b).ok()) }
}

/// R's NA_real_: the quiet NaN with the low word 1954.
pub const NA_REAL: f64 = f64::from_bits(0x7FF0_0000_0000_07A2);
pub const NA_INT: i32 = i32::MIN;

impl Robj {
    pub fn new(value: Value) -> Robj { Robj { value, attrs: Vec::new(), levels: 0, altrep: None } }
    pub fn null() -> Robj { Robj::new(Value::Null) }
    pub fn real(x: Vec<f64>) -> Robj { Robj::new(Value::Real(x)) }
    pub fn int(x: Vec<i32>) -> Robj { Robj::new(Value::Int(x)) }
    pub fn lgl(x: Vec<bool>) -> Robj { Robj::new(Value::Lgl(x.into_iter().map(|b| b as i32).collect())) }
    pub fn strs<S: AsRef<str>>(x: &[S]) -> Robj { Robj::new(Value::Str(x.iter().map(|s| Rstring::new(s.as_ref())).collect())) }
    /// A named list: `list(a = ..., b = ...)`.
    pub fn named_list(items: Vec<(&str, Robj)>) -> Robj {
        let names: Vec<&str> = items.iter().map(|(n, _)| *n).collect();
        let mut o = Robj::new(Value::List(items.into_iter().map(|(_, v)| v).collect()));
        o.attrs.push(("names".into(), Robj::strs(&names)));
        o
    }
    /// A matrix of doubles in column order, with `dim` and, if given, `dimnames`.
    pub fn matrix(x: Vec<f64>, nrow: usize, ncol: usize) -> Robj {
        assert_eq!(x.len(), nrow * ncol);
        let mut o = Robj::real(x);
        o.attrs.push(("dim".into(), Robj::int(vec![nrow as i32, ncol as i32])));
        o
    }
    pub fn with_attr(mut self, name: &str, v: Robj) -> Robj { self.set_attr(name, v); self }
    pub fn set_attr(&mut self, name: &str, v: Robj) {
        if let Some(a) = self.attrs.iter_mut().find(|(n, _)| n == name) { a.1 = v } else { self.attrs.push((name.into(), v)) }
    }
    pub fn attr(&self, name: &str) -> Option<&Robj> { self.attrs.iter().find(|(n, _)| n == name).map(|(_, v)| v) }
    /// The element of a named list.
    pub fn get(&self, name: &str) -> Option<&Robj> {
        let names = self.attr("names")?.as_strs()?;
        let i = names.iter().position(|n| n.as_str() == Some(name))?;
        match &self.value { Value::List(v) => v.get(i), _ => None }
    }
    pub fn names(&self) -> Vec<String> {
        self.attr("names").and_then(|n| n.as_strs()).map(|v| v.iter().map(|s| s.as_str().unwrap_or("NA").to_string()).collect()).unwrap_or_default()
    }
    pub fn as_real(&self) -> Option<&[f64]> { if let Value::Real(v) = &self.value { Some(v) } else { None } }
    pub fn as_int(&self) -> Option<&[i32]> { if let Value::Int(v) = &self.value { Some(v) } else { None } }
    pub fn as_lgl(&self) -> Option<&[i32]> { if let Value::Lgl(v) = &self.value { Some(v) } else { None } }
    pub fn as_strs(&self) -> Option<&[Rstring]> { if let Value::Str(v) = &self.value { Some(v) } else { None } }
    pub fn as_list(&self) -> Option<&[Robj]> { if let Value::List(v) = &self.value { Some(v) } else { None } }
    /// Numbers as doubles, from a double, integer or logical vector (NA becomes NA_real_).
    pub fn to_f64(&self) -> Option<Vec<f64>> {
        match &self.value {
            Value::Real(v) => Some(v.clone()),
            Value::Int(v) | Value::Lgl(v) => Some(v.iter().map(|&i| if i == NA_INT { NA_REAL } else { i as f64 }).collect()),
            _ => None,
        }
    }
    pub fn dim(&self) -> Option<(usize, usize)> {
        let d = self.attr("dim")?.as_int()?;
        if d.len() == 2 { Some((d[0] as usize, d[1] as usize)) } else { None }
    }
    /// Whether R has the object bit set: it has a class attribute.
    fn is_object(&self) -> bool { self.attrs.iter().any(|(n, _)| n == "class") }
}

// ---------------------------------------------------------------------------------------------
// reading

const REFSXP: u32 = 255;
const NILVALUE_SXP: u32 = 254;
const GLOBALENV_SXP: u32 = 253;
const MISSINGARG_SXP: u32 = 251;
const BASENAMESPACE_SXP: u32 = 250;
const NAMESPACESXP: u32 = 249;
const EMPTYENV_SXP: u32 = 242;
const BASEENV_SXP: u32 = 241;
const ATTRLANGSXP: u32 = 240;
const ATTRLISTSXP: u32 = 239;
const ALTREP_SXP: u32 = 238;

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
    refs: Vec<String>,
}

impl<'a> Reader<'a> {
    fn need(&self, n: usize) -> Result<(), String> { if self.p + n > self.b.len() { Err("serialized object is cut short".into()) } else { Ok(()) } }
    fn int(&mut self) -> Result<i32, String> {
        self.need(4)?;
        let v = i32::from_be_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }
    fn len(&mut self) -> Result<usize, String> {
        let n = self.int()?;
        if n == -1 {
            let hi = self.int()? as u32 as u64;
            let lo = self.int()? as u32 as u64;
            Ok(((hi << 32) | lo) as usize)
        } else if n < 0 { Err("negative length in serialized object".into()) } else { Ok(n as usize) }
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        self.need(n)?;
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn ints(&mut self, n: usize) -> Result<Vec<i32>, String> {
        let s = self.bytes(n.checked_mul(4).ok_or("length overflow")?)?;
        Ok(s.chunks_exact(4).map(|c| i32::from_be_bytes(c.try_into().unwrap())).collect())
    }
    fn reals(&mut self, n: usize) -> Result<Vec<f64>, String> {
        let s = self.bytes(n.checked_mul(8).ok_or("length overflow")?)?;
        Ok(s.chunks_exact(8).map(|c| f64::from_bits(u64::from_be_bytes(c.try_into().unwrap()))).collect())
    }
    fn attrs(&mut self) -> Result<Vec<(String, Robj)>, String> {
        let a = self.item()?;
        match a.value {
            Value::Pairlist(v) => v.into_iter().map(|(t, o)| t.map(|t| (t, o)).ok_or_else(|| "attribute without a name".to_string())).collect(),
            Value::Null => Ok(Vec::new()),
            _ => Err("attributes are not a pairlist".into()),
        }
    }
    fn charsxp(&mut self, flags: u32) -> Result<Rstring, String> {
        if flags & 0xFF != 9 { return Err(format!("expected a string, found type {}", flags & 0xFF)); }
        let levels = flags >> 12;
        let n = self.int()?;
        if n == -1 { return Ok(Rstring { text: None, levels }); }
        Ok(Rstring { text: Some(self.bytes(n as usize)?.to_vec()), levels })
    }
    fn item(&mut self) -> Result<Robj, String> {
        let flags = self.int()? as u32;
        let ty = flags & 0xFF;
        let has_attr = flags & (1 << 9) != 0;
        let has_tag = flags & (1 << 10) != 0;
        let levels = flags >> 12;
        let mut o = match ty {
            NILVALUE_SXP => return Ok(Robj::null()),
            REFSXP => {
                let mut i = (flags >> 8) as usize;
                if i == 0 { i = self.int()? as usize; }
                let s = self.refs.get(i.wrapping_sub(1)).ok_or("bad reference in serialized object")?.clone();
                return Ok(Robj::new(Value::Sym(s)));
            }
            1 => {
                let f = self.int()? as u32;
                let s = self.charsxp(f)?;
                let name = String::from_utf8_lossy(s.text.as_deref().unwrap_or(b"NA")).into_owned();
                self.refs.push(name.clone());
                return Ok(Robj::new(Value::Sym(name)));
            }
            2 | ATTRLISTSXP => {
                // a pairlist: read node after node
                let mut nodes = Vec::new();
                let mut first_attrs = Vec::new();
                let (mut f, mut first) = (flags, true);
                loop {
                    let t = f & 0xFF;
                    if t == NILVALUE_SXP { break; }
                    if t != 2 && t != ATTRLISTSXP { return Err("a pairlist ends in something that is not NULL".into()); }
                    let node_attrs = if f & (1 << 9) != 0 { self.attrs()? } else { Vec::new() };
                    if first { first_attrs = node_attrs; first = false; }
                    let tag = if f & (1 << 10) != 0 {
                        match self.item()?.value { Value::Sym(s) => Some(s), _ => return Err("the tag of a pairlist is not a symbol".into()) }
                    } else { None };
                    let car = self.item()?;
                    nodes.push((tag, car));
                    f = self.int()? as u32;
                }
                let mut o = Robj::new(Value::Pairlist(nodes));
                o.attrs = first_attrs;
                o.levels = levels;
                return Ok(o);
            }
            ALTREP_SXP => {
                let info = self.item()?;
                let class = match &info.value {
                    Value::Pairlist(v) => match v.first().map(|x| &x.1.value) { Some(Value::Sym(s)) => s.clone(), _ => String::new() },
                    _ => String::new(),
                };
                // the state of a wrapper is one cons cell of the vector and its metadata, not a list
                let state = if class.starts_with("wrap_") || class == "deferred_string" {
                    let f = self.int()? as u32;
                    if f & 0xFF != 2 || f & ((1 << 9) | (1 << 10)) != 0 { return Err("state of a wrapper is not a plain pair".into()); }
                    let car = self.item()?;
                    let cdr = self.item()?;
                    Robj::new(Value::List(vec![car, cdr]))
                } else { self.item()? };
                let attr = self.item()?;
                let mut o = match class.as_str() {
                    "compact_intseq" | "compact_realseq" => {
                        let st = state.as_real().ok_or("state of a compact sequence is not double")?;
                        if st.len() != 3 { return Err("state of a compact sequence has not three numbers".into()); }
                        let (n, n1, inc) = (st[0] as usize, st[1], st[2]);
                        if class == "compact_intseq" {
                            let mut o = Robj::int((0..n).map(|i| (n1 + inc * i as f64) as i32).collect());
                            o.altrep = Some(Altrep::IntSeq([st[0], st[1], st[2]]));
                            o
                        } else {
                            let mut o = Robj::real((0..n).map(|i| n1 + inc * i as f64).collect());
                            o.altrep = Some(Altrep::RealSeq([st[0], st[1], st[2]]));
                            o
                        }
                    }
                    "wrap_real" | "wrap_integer" | "wrap_logical" | "wrap_string" | "wrap_list" => {
                        let parts = match state.value { Value::List(v) => v, _ => return Err("state of a wrapper is not a list".into()) };
                        if parts.len() != 2 { return Err("state of a wrapper has not two parts".into()); }
                        let meta = parts[1].as_int().ok_or("metadata of a wrapper is not integer")?;
                        let m = [meta.first().copied().unwrap_or(0), meta.get(1).copied().unwrap_or(0)];
                        let mut o = parts.into_iter().next().unwrap();
                        o.altrep = Some(Altrep::Wrap(m));
                        o
                    }
                    "deferred_string" => {
                        let parts = match state.value { Value::List(v) => v, _ => return Err("state of a deferred string is not a pair".into()) };
                        let text: Vec<Rstring> = match &parts[0].value {
                            Value::Int(v) => v.iter().map(|&i| if i == NA_INT { Rstring::na() } else { Rstring::new(&i.to_string()) }).collect(),
                            Value::Real(v) => v.iter().map(|&x| if x.to_bits() == NA_REAL.to_bits() { Rstring::na() } else { Rstring::new(&crate::text::as_character(x)) }).collect(),
                            _ => return Err("a deferred string of something that is not a number".into()),
                        };
                        let mut it = parts.into_iter();
                        let (arg, sc) = (it.next().unwrap(), it.next().unwrap());
                        let mut o = Robj::new(Value::Str(text));
                        o.altrep = Some(Altrep::Deferred(Box::new(arg), Box::new(sc)));
                        o
                    }
                    other => return Err(format!("serialized object in the compact form '{other}', which is not supported")),
                };
                if let Value::Pairlist(v) = attr.value {
                    for (t, a) in v { if let Some(t) = t { o.attrs.push((t, a)); } }
                }
                return Ok(o);
            }
            10 => { let n = self.len()?; Robj::new(Value::Lgl(self.ints(n)?)) }
            13 => { let n = self.len()?; Robj::new(Value::Int(self.ints(n)?)) }
            14 => { let n = self.len()?; Robj::new(Value::Real(self.reals(n)?)) }
            16 => {
                let n = self.len()?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n { let f = self.int()? as u32; v.push(self.charsxp(f)?); }
                Robj::new(Value::Str(v))
            }
            19 => {
                let n = self.len()?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n { v.push(self.item()?); }
                Robj::new(Value::List(v))
            }
            9 => {
                let s = self.charsxp(flags)?;
                return Ok(Robj::new(Value::Str(vec![s])));
            }
            3 | 99 => return Err("the object holds a function, which is not data".into()),
            4 | GLOBALENV_SXP | EMPTYENV_SXP | BASEENV_SXP | NAMESPACESXP | BASENAMESPACE_SXP => return Err("the object holds an environment, which is not data".into()),
            6 | ATTRLANGSXP | MISSINGARG_SXP => return Err("the object holds a call or a formula, which is not supported".into()),
            other => return Err(format!("the object holds something of R's type {other}, which is not supported")),
        };
        let _ = has_tag;
        o.levels = levels;
        if has_attr { o.attrs = self.attrs()?; }
        Ok(o)
    }
}

/// The header of a stream: R's version that wrote it and the oldest that reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub writer: (u8, u8, u8),
    pub min_reader: (u8, u8, u8),
    pub encoding: String,
}

impl Header {
    /// What R 4.5.2 writes in a UTF-8 locale.
    pub fn r452() -> Header { Header { writer: (4, 5, 2), min_reader: (3, 5, 0), encoding: "UTF-8".into() } }
}

fn unpack(v: i32) -> (u8, u8, u8) { ((v >> 16) as u8, (v >> 8) as u8, v as u8) }
fn pack(v: (u8, u8, u8)) -> i32 { ((v.0 as i32) << 16) | ((v.1 as i32) << 8) | v.2 as i32 }

/// Read a serialization stream (`serialize(x, NULL)`, or an uncompressed `.rds`).
pub fn read(bytes: &[u8]) -> Result<(Header, Robj), String> {
    if bytes.len() < 2 || &bytes[..2] != b"X\n" {
        return Err("not a serialized R object in XDR format (it does not start with 'X')".into());
    }
    let mut r = Reader { b: bytes, p: 2, refs: Vec::new() };
    let version = r.int()?;
    if version != 3 && version != 2 { return Err(format!("serialization version {version} is not supported")); }
    let writer = unpack(r.int()?);
    let min_reader = unpack(r.int()?);
    let encoding = if version == 3 {
        let n = r.int()? as usize;
        String::from_utf8_lossy(r.bytes(n)?).into_owned()
    } else { String::new() };
    let o = r.item()?;
    Ok((Header { writer, min_reader, encoding }, o))
}

// ---------------------------------------------------------------------------------------------
// writing

struct Writer {
    out: Vec<u8>,
    refs: Vec<String>,
}

impl Writer {
    fn int(&mut self, v: i32) { self.out.extend_from_slice(&v.to_be_bytes()); }
    fn len(&mut self, n: usize) {
        if n > i32::MAX as usize { self.int(-1); self.int((n >> 32) as i32); self.int(n as u32 as i32); } else { self.int(n as i32); }
    }
    fn sym(&mut self, s: &str) {
        if let Some(i) = self.refs.iter().position(|r| r == s) {
            self.int((((i + 1) as i32) << 8) | REFSXP as i32);
        } else {
            self.refs.push(s.to_string());
            self.int(1);
            self.charsxp(&Rstring::new(s));
        }
    }
    fn charsxp(&mut self, s: &Rstring) {
        match &s.text {
            None => { self.int(9); self.int(-1); }
            Some(t) => { self.int((9 | (s.levels << 12)) as i32); self.int(t.len() as i32); self.out.extend_from_slice(t); }
        }
    }
    fn attr_list(&mut self, attrs: &[(String, Robj)]) {
        for (name, v) in attrs {
            self.int(2 | (1 << 10));
            self.sym(name);
            self.item(v);
        }
        self.int(NILVALUE_SXP as i32);
    }
    fn flags(o: &Robj, ty: u32) -> i32 {
        let mut f = ty | (o.levels << 12);
        if o.is_object() { f |= 1 << 8; }
        if !o.attrs.is_empty() { f |= 1 << 9; }
        f as i32
    }
    fn item(&mut self, o: &Robj) {
        if let Some(alt) = &o.altrep {
            self.altrep(o, alt);
            return;
        }
        match &o.value {
            Value::Null => self.int(NILVALUE_SXP as i32),
            Value::Sym(s) => self.sym(s),
            Value::Lgl(v) => { self.int(Self::flags(o, 10)); self.len(v.len()); for &x in v { self.int(x); } }
            Value::Int(v) => { self.int(Self::flags(o, 13)); self.len(v.len()); for &x in v { self.int(x); } }
            Value::Real(v) => {
                self.int(Self::flags(o, 14));
                self.len(v.len());
                self.out.reserve(v.len() * 8);
                for &x in v { self.out.extend_from_slice(&x.to_bits().to_be_bytes()); }
            }
            Value::Str(v) => { self.int(Self::flags(o, 16)); self.len(v.len()); for s in v { self.charsxp(s); } }
            Value::List(v) => { self.int(Self::flags(o, 19)); self.len(v.len()); for x in v { self.item(x); } }
            Value::Pairlist(nodes) => {
                if nodes.is_empty() { self.int(NILVALUE_SXP as i32); return; }
                for (i, (tag, car)) in nodes.iter().enumerate() {
                    let mut f = 2u32;
                    let with_attr = i == 0 && !o.attrs.is_empty();
                    if with_attr { f |= 1 << 9; }
                    if tag.is_some() { f |= 1 << 10; }
                    if i == 0 { f |= o.levels << 12; if o.is_object() { f |= 1 << 8; } }
                    self.int(f as i32);
                    if with_attr { self.attr_list(&o.attrs); }
                    if let Some(t) = tag { self.sym(t); }
                    self.item(car);
                }
                self.int(NILVALUE_SXP as i32);
            }
        }
        if !o.attrs.is_empty() && !matches!(o.value, Value::Pairlist(_) | Value::Null | Value::Sym(_)) { self.attr_list(&o.attrs); }
    }
    fn altrep(&mut self, o: &Robj, alt: &Altrep) {
        let (class, ty, state): (&str, i32, Robj) = match alt {
            Altrep::IntSeq(s) => ("compact_intseq", 13, Robj::real(s.to_vec())),
            Altrep::RealSeq(s) => ("compact_realseq", 14, Robj::real(s.to_vec())),
            Altrep::Deferred(arg, sc) => ("deferred_string", 16, Robj::new(Value::List(vec![(**arg).clone(), (**sc).clone()]))),
            Altrep::Wrap(m) => {
                let (class, ty) = match &o.value {
                    Value::Real(_) => ("wrap_real", 14),
                    Value::Int(_) => ("wrap_integer", 13),
                    Value::Lgl(_) => ("wrap_logical", 10),
                    Value::Str(_) => ("wrap_string", 16),
                    _ => ("wrap_list", 19),
                };
                let mut inner = o.clone();
                inner.altrep = None;
                inner.attrs.clear();
                (class, ty, Robj::new(Value::List(vec![inner, Robj::int(m.to_vec())])))
            }
        };
        let mut f = ALTREP_SXP | (o.levels << 12);
        if o.is_object() { f |= 1 << 8; }
        if !o.attrs.is_empty() { f |= 1 << 9; }
        self.int(f as i32);
        // the class of the compact form: a pairlist of the class symbol, the package symbol and the type
        self.int(2);
        self.sym(class);
        self.int(2);
        self.sym("base");
        self.int(2);
        self.item(&Robj::int(vec![ty]));
        self.int(NILVALUE_SXP as i32);
        match (&state.value, alt) {
            (Value::List(v), Altrep::Wrap(_) | Altrep::Deferred(..)) => { self.int(2); self.item(&v[0]); self.item(&v[1]); }
            _ => self.item(&state),
        }
        if o.attrs.is_empty() { self.int(NILVALUE_SXP as i32) } else { self.attr_list(&o.attrs) }
    }
}

/// Write a serialization stream, version 3 in XDR.
pub fn write(h: &Header, o: &Robj) -> Vec<u8> {
    let mut w = Writer { out: Vec::new(), refs: Vec::new() };
    w.out.extend_from_slice(b"X\n");
    w.int(3);
    w.int(pack(h.writer));
    w.int(pack(h.min_reader));
    w.int(h.encoding.len() as i32);
    w.out.extend_from_slice(h.encoding.as_bytes());
    w.item(o);
    w.out
}

// ---------------------------------------------------------------------------------------------
// files

/// The content of a gzip file, or the bytes themselves when they are not gzip.
pub fn gunzip(bytes: &[u8]) -> Result<Vec<u8>, String> {
    if bytes.len() >= 2 && bytes[0] == 0x1f && bytes[1] == 0x8b {
        let mut out = Vec::new();
        flate2::read::MultiGzDecoder::new(bytes).read_to_end(&mut out).map_err(|e| format!("cannot decompress: {e}"))?;
        Ok(out)
    } else if bytes.len() >= 6 && (&bytes[..3] == b"BZh" || &bytes[..6] == b"\xfd7zXZ\0") {
        Err("the file is compressed with bzip2 or xz; only gzip (the default of save() and saveRDS()) is read".into())
    } else {
        Ok(bytes.to_vec())
    }
}

/// A gzip file of the bytes, with the header R's `gzfile()` writes (no name, no time, level 6).
pub fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut e = flate2::GzBuilder::new().mtime(0).operating_system(3).write(Vec::new(), flate2::Compression::new(6));
    e.write_all(bytes).unwrap();
    e.finish().unwrap()
}

/// Read a file of `saveRDS()` (compressed or not).
pub fn read_rds(bytes: &[u8]) -> Result<(Header, Robj), String> { read(&gunzip(bytes)?) }

/// The file `saveRDS(x, file)` writes.
pub fn write_rds(h: &Header, o: &Robj) -> Vec<u8> { gzip(&write(h, o)) }

/// Read a file of `save()`: the names and the objects.
pub fn read_rda(bytes: &[u8]) -> Result<(Header, Vec<(String, Robj)>), String> {
    let raw = gunzip(bytes)?;
    if raw.len() < 5 || &raw[..5] != b"RDX3\n" {
        if raw.len() >= 5 && &raw[..5] == b"RDX2\n" { /* the same container with stream version 2 */ } else {
            return Err("not a file of R's save() (it does not start with 'RDX3')".into());
        }
    }
    let (h, o) = read(&raw[5..])?;
    match o.value {
        Value::Pairlist(v) => Ok((h, v.into_iter().map(|(t, o)| (t.unwrap_or_default(), o)).collect())),
        Value::Null => Ok((h, Vec::new())),
        _ => Err("the file of save() does not hold a list of named objects".into()),
    }
}

/// The uncompressed content of the file `save(..., file)` writes.
pub fn rda_stream(h: &Header, objects: &[(String, Robj)]) -> Vec<u8> {
    let mut out = b"RDX3\n".to_vec();
    let list = Robj::new(Value::Pairlist(objects.iter().map(|(n, o)| (Some(n.clone()), o.clone())).collect()));
    out.extend_from_slice(&write(h, &list));
    out
}

/// The file `save(..., file)` writes.
pub fn write_rda(h: &Header, objects: &[(String, Robj)]) -> Vec<u8> { gzip(&rda_stream(h, objects)) }
