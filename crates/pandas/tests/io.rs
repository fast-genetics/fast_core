// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
// fast_pandas::io against pandas 2.3.3: tests/fixtures/io_{read,write,floats}.txt, made by
// tests/fixtures/io_gen.py. Every value with every bit, every dtype, every error text, every
// written byte.
mod common;
use common::{fixture, same, unhex};
use fast_pandas::io::*;

fn unpct(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut o = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' {
            o.push(u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap(), 16).unwrap());
            i += 3;
        } else {
            o.push(b[i]);
            i += 1;
        }
    }
    o
}
fn unpct_s(s: &str) -> String { String::from_utf8(unpct(s)).unwrap() }

/// The column of a COL record: dtype, length, run-length-encoded values.
fn parse_col(dtype: &str, n: usize, toks: &[&str]) -> Column {
    let mut vals: Vec<&str> = Vec::new();
    for t in toks {
        match t.rsplit_once('*') {
            Some((v, k)) if k.chars().all(|c| c.is_ascii_digit()) && !k.is_empty() => {
                for _ in 0..k.parse::<usize>().unwrap() { vals.push(v); }
            }
            _ => vals.push(t),
        }
    }
    assert_eq!(vals.len(), n);
    match dtype {
        "int64" => Column::Int(vals.iter().map(|v| v.parse().unwrap()).collect()),
        "uint64" => Column::UInt(vals.iter().map(|v| v.parse().unwrap()).collect()),
        "float64" => Column::Float(vals.iter().map(|v| unhex(v)).collect()),
        "bool" => Column::Bool(vals.iter().map(|v| *v == "T").collect()),
        "object" => Column::Obj(vals.iter().map(|v| {
            let (t, x) = v.split_at(2);
            match t {
                "s:" => Obj::Str(unpct_s(x)),
                "i:" => Obj::Int(x.parse().unwrap()),
                "u:" => Obj::UInt(x.parse().unwrap()),
                "f:" => Obj::Float(unhex(x)),
                "b:" => Obj::Bool(x == "T"),
                _ => panic!("value {v}"),
            }
        }).collect()),
        _ => panic!("dtype {dtype}"),
    }
}

fn same_obj(a: &Obj, b: &Obj) -> bool {
    match (a, b) { (Obj::Float(x), Obj::Float(y)) => same(*x, *y), _ => a == b }
}

/// Where two columns differ: None if identical.
fn col_diff(a: &Column, b: &Column) -> Option<String> {
    if a.dtype() != b.dtype() { return Some(format!("dtype {} vs {}", a.dtype(), b.dtype())); }
    if a.len() != b.len() { return Some(format!("length {} vs {}", a.len(), b.len())); }
    for r in 0..a.len() {
        let ok = match (a, b) {
            (Column::Int(x), Column::Int(y)) => x[r] == y[r],
            (Column::UInt(x), Column::UInt(y)) => x[r] == y[r],
            (Column::Float(x), Column::Float(y)) => same(x[r], y[r]),
            (Column::Bool(x), Column::Bool(y)) => x[r] == y[r],
            (Column::Obj(x), Column::Obj(y)) => same_obj(&x[r], &y[r]),
            _ => false,
        };
        if !ok {
            let show = |c: &Column| match c { Column::Int(v) => format!("{}", v[r]), Column::UInt(v) => format!("{}", v[r]), Column::Float(v) => format!("{:?}", v[r]), Column::Bool(v) => format!("{}", v[r]), Column::Obj(v) => format!("{:?}", v[r]) };
            return Some(format!("row {r}: {} vs {}", show(a), show(b)));
        }
    }
    None
}

/// The table of a GEN record, built by the rule of io_gen.py.
fn gen_table(w: &[&str]) -> Vec<u8> {
    let ncols: usize = w[1].parse().unwrap();
    let nrows: usize = w[2].parse().unwrap();
    let sep = unpct_s(w[3]);
    let cell = unpct_s(w[4]);
    let mut sets = std::collections::HashMap::new();
    for t in w[5..].chunks(3) { sets.insert((t[0].parse::<usize>().unwrap(), t[1].parse::<usize>().unwrap()), unpct_s(t[2])); }
    let mut out = String::new();
    out.push_str(&(0..ncols).map(|c| format!("c{c}")).collect::<Vec<_>>().join(&sep));
    out.push('\n');
    for r in 0..nrows {
        let base = cell.replace("{r}", &r.to_string());
        for c in 0..ncols {
            if c > 0 { out.push_str(&sep); }
            out.push_str(sets.get(&(r, c)).unwrap_or(&base));
        }
        out.push('\n');
    }
    out.into_bytes()
}

#[derive(Default)]
struct Expect { frames: Vec<Frame>, err: Option<(String, String)> }

#[test]
fn read_csv_cases() {
    let text = fixture("io_read.txt");
    let mut lines = text.lines();
    let (mut ncase, mut nval, mut nerr) = (0, 0usize, 0);
    let mut failures = Vec::new();
    while let Some(l) = lines.next() {
        let name = l.strip_prefix("CASE ").expect("CASE");
        let mut input = Vec::new();
        let mut opt = ReadOptions::default();
        let mut chunksize = None;
        let mut exp = Expect::default();
        for l in lines.by_ref() {
            let w: Vec<&str> = l.split(' ').collect();
            match w[0] {
                "IN" => input = unpct(w.get(1).copied().unwrap_or("")),
                "GEN" => input = gen_table(&w),
                "OPT" => match w[1] {
                    "sep" => opt.sep = if w[2] == "ws" { Sep::Whitespace } else { Sep::Char(unpct(w[2])[0]) },
                    "header" => opt.header = if w[2] == "none" { Header::None } else { Header::Row0 },
                    "names" => opt.names = Some(w[2..].iter().map(|s| unpct_s(s)).collect()),
                    "usecols_names" => opt.usecols = Some(Usecols::Names(w[2..].iter().map(|s| unpct_s(s)).collect())),
                    "usecols_pos" => opt.usecols = Some(Usecols::Positions(w[2..].iter().map(|s| s.parse().unwrap()).collect())),
                    "na_values" => opt.na_values = Some(w[2..].iter().map(|s| unpct_s(s)).collect()),
                    "dtype" => opt.dtype = w[2..].chunks(2).map(|p| (unpct_s(p[0]), if p[1] == "str" { Dtype::Str } else { Dtype::Float64 })).collect(),
                    "chunksize" => chunksize = Some(w[2].parse::<usize>().unwrap()),
                    "low_memory" => opt.low_memory = w[2] == "1",
                    o => panic!("option {o}"),
                },
                "FRAME" => exp.frames.push(Frame::default()),
                "COL" => {
                    let f = exp.frames.last_mut().unwrap();
                    f.names.push(unpct_s(w[1]));
                    let toks: Vec<&str> = w[4..].iter().copied().filter(|t| !t.is_empty()).collect();
                    f.cols.push(parse_col(w[2], w[3].parse().unwrap(), &toks));
                }
                "ERR" => exp.err = Some((w[1].to_string(), unpct_s(w.get(2).copied().unwrap_or("")))),
                "END" => break,
                o => panic!("record {o}"),
            }
        }
        ncase += 1;
        // run
        let mut got: Vec<Frame> = Vec::new();
        let mut gerr = None;
        match chunksize {
            None => match read_csv(&input, &opt) { Ok(f) => got.push(f), Err(e) => gerr = Some(e) },
            Some(n) => match read_csv_chunks(&input, &opt, n) {
                Ok(it) => for r in it { match r { Ok(f) => got.push(f), Err(e) => { gerr = Some(e); break; } } },
                Err(e) => gerr = Some(e),
            },
        }
        let mut fail = |m: String| failures.push(format!("{name}: {m}"));
        if got.len() != exp.frames.len() { fail(format!("{} frames, expected {}", got.len(), exp.frames.len())); }
        for (k, (g, e)) in got.iter().zip(&exp.frames).enumerate() {
            if g.names != e.names { fail(format!("frame {k}: names {:?} vs {:?}", g.names, e.names)); continue; }
            for (j, (a, b)) in g.cols.iter().zip(&e.cols).enumerate() {
                nval += b.len();
                if let Some(d) = col_diff(a, b) { fail(format!("frame {k} column {}: {d}", e.names[j])); }
            }
        }
        match (&gerr, &exp.err) {
            (None, None) => {}
            (Some(g), Some((c, m))) => {
                nerr += 1;
                if g.class.name() != c || &g.message != m { fail(format!("error {}: {:?}, expected {c}: {m:?}", g.class.name(), g.message)); }
            }
            (g, e) => fail(format!("error {:?}, expected {:?}", g, e)),
        }
    }
    eprintln!("read_csv: {ncase} cases, {nval} values, {nerr} errors");
    assert!(failures.is_empty(), "{} of {ncase} cases differ:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn to_csv_cases() {
    let text = fixture("io_write.txt");
    let mut lines = text.lines();
    let mut failures = Vec::new();
    let mut n = 0;
    while let Some(l) = lines.next() {
        let name = l.strip_prefix("CASE ").unwrap();
        let mut f = Frame::default();
        let mut opt = WriteOptions::default();
        let mut out = String::new();
        for l in lines.by_ref() {
            let w: Vec<&str> = l.split(' ').collect();
            match w[0] {
                "COL" => {
                    f.names.push(unpct_s(w[1]));
                    let toks: Vec<&str> = w[4..].iter().copied().filter(|t| !t.is_empty()).collect();
                    f.cols.push(parse_col(w[2], w[3].parse().unwrap(), &toks));
                }
                "OPT" => match w[1] {
                    "sep" => opt.sep = unpct_s(w[2]).chars().next().unwrap(),
                    "header" => opt.header = w[2] == "1",
                    "float_format" => {
                        let ff = unpct_s(w[2]);
                        opt.float_format = Some(ff.strip_prefix("%.").and_then(|s| s.strip_suffix('f')).unwrap().parse().unwrap());
                    }
                    "na_rep" => opt.na_rep = unpct_s(w.get(2).copied().unwrap_or("")),
                    "columns" => opt.columns = Some(w[2..].iter().map(|s| unpct_s(s)).collect()),
                    o => panic!("option {o}"),
                },
                "OUT" => out = unpct_s(w.get(1).copied().unwrap_or("")),
                "END" => break,
                o => panic!("record {o}"),
            }
        }
        n += 1;
        let got = to_csv(&f, &opt);
        if got != out {
            let k = got.bytes().zip(out.bytes()).position(|(a, b)| a != b).unwrap_or(got.len().min(out.len()));
            let lo = k.saturating_sub(40);
            failures.push(format!("{name}: at byte {k}: {:?} vs {:?}", &got[lo..(k + 40).min(got.len())], &out[lo..(k + 40).min(out.len())]));
        }
    }
    eprintln!("to_csv: {n} cases");
    assert!(failures.is_empty(), "{} of {n} cases differ:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn floats() {
    let text = fixture("io_floats.txt");
    let mut failures = Vec::new();
    let mut n = 0;
    for l in text.lines() {
        let w: Vec<&str> = l.split(' ').collect();
        let tok = unpct(w[0]);
        n += 1;
        // _try_double on its own (a column "0.5", tok is float64 iff it parses)
        let mut col = b"0.5\n".to_vec();
        col.extend_from_slice(&tok);
        col.push(b'\n');
        let f = read_csv(&col, &ReadOptions { header: Header::None, ..Default::default() }).unwrap();
        let got = match &f.cols[0] { Column::Float(v) => format!("{:?}", v[1].to_bits()), _ => "!".into() };
        let exp = if w[1] == "!" { "!".to_string() } else { format!("{:?}", unhex(w[1]).to_bits()) };
        let nan_both = got != "!" && exp != "!" && f64::from_bits(got.parse().unwrap()).is_nan() && unhex(w[1]).is_nan();
        if got != exp && !nan_both { failures.push(format!("{:?}: float {} vs {}", String::from_utf8_lossy(&tok), got, w[1])); }
        // the type inferred for the token alone
        let mut one = tok.clone();
        one.push(b'\n');
        let f = read_csv(&one, &ReadOptions { header: Header::None, ..Default::default() }).unwrap();
        let e = parse_col(w[2], 1, &[w[3]]);
        if let Some(d) = col_diff(&f.cols[0], &e) { failures.push(format!("{:?}: inferred {d}", String::from_utf8_lossy(&tok))); }
    }
    eprintln!("floats: {n} tokens");
    assert!(n >= 50000);
    assert!(failures.is_empty(), "{} of {n} tokens differ:\n{}", failures.len(), failures[..failures.len().min(60)].join("\n"));
}
