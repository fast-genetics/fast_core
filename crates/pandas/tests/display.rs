// fast_pandas::display against the pinned pandas: every character (tests/fixtures/display_gen.py).
mod common;
use common::*;
use fast_pandas::display::{self, Cell, Col, Frame, Options};

fn unsx(s: &str) -> String {
    let b: Vec<u8> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect();
    String::from_utf8(b).unwrap()
}

fn parse_col(f: &[&str]) -> (String, Col) {
    let name = unsx(f[1]);
    let v = &f[3..];
    let col = match f[2] {
        "float" => Col::Float(v.iter().map(|s| unhex(s)).collect()),
        "int" => Col::Int(v.iter().map(|s| s.parse().unwrap()).collect()),
        "str" => Col::Str(v.iter().map(|s| unsx(s)).collect()),
        "obj" => Col::Obj(v.iter().map(|s| match s.split_at(2) {
            ("f:", h) => Cell::Float(unhex(h)),
            ("i:", i) => Cell::Int(i.parse().unwrap()),
            ("s:", t) => Cell::Str(unsx(t)),
            _ => panic!("cell {s}"),
        }).collect()),
        d => panic!("dtype {d}"),
    };
    (name, col)
}

#[test]
fn text_of_frames_and_series() {
    let key = fixture("display_key.txt");
    let mut lines = key.lines();
    let (mut counts, mut bad) = (std::collections::BTreeMap::<String, usize>::new(), Vec::new());
    let mut ncase = 0;
    while let Some(head) = lines.next() {
        let h: Vec<&str> = head.split('\t').collect();
        assert_eq!(h[0], "case");
        ncase += 1;
        let kind = h[1].to_string();
        let mut o = Options::ldsc();
        o.max_rows = h[2].parse().unwrap();
        let mut name: Option<String> = None;
        let mut index = Vec::new();
        let mut cols = Vec::new();
        let want: String;
        loop {
            let l = lines.next().unwrap();
            let f: Vec<&str> = l.split('\t').collect();
            match f[0] {
                "name" => name = if f[1] == "-" { None } else { Some(unsx(f[1])) },
                "index" => index = f[1..].iter().map(|s| unsx(s)).collect(),
                "col" => cols.push(parse_col(&f)),
                "text" => {
                    let n: usize = f[1].parse().unwrap();
                    want = (0..n).map(|_| lines.next().unwrap()).collect::<Vec<_>>().join("\n");
                    break;
                }
                x => panic!("line {x}"),
            }
        }
        let got = match kind.as_str() {
            "series_repr" => display::series_repr(&index, &cols[0].1, name.as_deref(), &o),
            k => {
                let df = Frame { index, columns: cols };
                match k {
                    "frame_repr" => display::frame_repr(&df, &o),
                    "to_string_index" => display::frame_to_string(&df, true, &o),
                    "to_string_noindex" => display::frame_to_string(&df, false, &o),
                    _ => panic!("kind {k}"),
                }
            }
        };
        *counts.entry(kind.clone()).or_default() += 1;
        if got != want {
            let (g, w): (Vec<&str>, Vec<&str>) = (got.split('\n').collect(), want.split('\n').collect());
            let i = (0..g.len().max(w.len())).find(|&i| g.get(i) != w.get(i)).unwrap();
            bad.push(format!("case {ncase} {kind}: line {i} of {}/{}:\n  got  {:?}\n  want {:?}", g.len(), w.len(), g.get(i), w.get(i)));
        }
    }
    eprintln!("cases: {counts:?}");
    if !bad.is_empty() {
        for b in bad.iter().take(20) { eprintln!("{b}"); }
        panic!("{} of {ncase} cases differ", bad.len());
    }
}
