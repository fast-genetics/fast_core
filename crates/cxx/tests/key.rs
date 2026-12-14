// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! fast_cxx against a C++ program built with g++ 13 on glibc 2.39 and libstdc++ (GCC 14.2) and
//! fmt 7.0.3 (`tests/{num,int,str,seq}_fixture.tsv`, made by validation/cxx/make_key.sh in the
//! image of PWCoCo 1.1.1 with its flags): every character of every text, every bit of every
//! number (NaN payloads and signs included), every flag of every stream.
use fast_cxx::libstdcxx::{stod, stoi, Istream, StoError};
use fast_cxx::{fmt703, fmtg, glibc, ostream};

fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn hx(x: f64) -> String { format!("{:016x}", x.to_bits()) }
fn text(s: &str) -> Vec<u8> {
    if let Some(t) = s.strip_prefix("t:") { return t.as_bytes().to_vec(); }
    let b = s.strip_prefix("h:").unwrap();
    (0..b.len() / 2).map(|i| u8::from_str_radix(&b[2 * i..2 * i + 2], 16).unwrap()).collect()
}
fn show(b: &[u8]) -> String {
    if b.iter().all(|&c| c > 0x20 && c < 0x7f) { return format!("t:{}", String::from_utf8_lossy(b)); }
    let mut s = String::from("h:");
    for c in b { s.push_str(&format!("{c:02x}")); }
    s
}
fn state(s: &Istream) -> &'static str {
    match (s.eof(), s.fail()) { (false, false) => "g", (true, false) => "e", (false, true) => "f", (true, true) => "ef" }
}
fn key(name: &str) -> String { std::fs::read_to_string(format!("{}/tests/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap() }
fn report(name: &str, n: usize, bad: &[String]) {
    let all = std::env::var_os("FAST_CXX_SHOW_ALL").is_some();
    for l in bad.iter().take(if all { usize::MAX } else { 12 }) { eprintln!("{name}: {l}"); }
    assert!(n > 0);
    assert!(bad.is_empty(), "{name}: {} of {n} lines differ", bad.len());
}

#[test]
fn numbers_as_text() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in key("num_fixture.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let x = h(f[1]);
        let got = [ostream(x, 6), ostream(x, 17), fmt703::shortest(x), fmt703::fixed(x, 2), fmt703::exp(x, 2)];
        n += 1;
        for (k, g) in got.iter().enumerate() {
            if g != f[2 + k] { bad.push(format!("{} field {}: key {} port {}", f[1], k, f[2 + k], g)); }
        }
    }
    assert_eq!(n, 13064);
    report("num", n, &bad);
}

#[test]
fn integers_as_text() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in key("int_fixture.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let v: i128 = f[2].parse().unwrap();
        n += 1;
        if fmt703::int(v) != f[3] { bad.push(line.to_string()); }
    }
    report("int", n, &bad);
}

fn sto<T: ToString>(r: Result<T, StoError>) -> String {
    match r { Ok(v) => v.to_string(), Err(StoError::InvalidArgument) => "invalid_argument".into(), Err(StoError::OutOfRange) => "out_of_range".into() }
}

#[test]
fn text_as_numbers() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in key("str_fixture.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let t = text(f[1]);
        let r = glibc::strtod(&t);
        let mut got: Vec<String> = vec![format!("{} {} {}", hx(r.value), r.consumed, r.erange as u8)];
        got.push(match stod(&t) { Ok(v) => hx(v), Err(e) => sto::<i32>(Err(e)) });
        got.push(sto(stoi(&t)));
        got.push(hx(glibc::atof(&t)));
        got.push(glibc::atoi(&t).to_string());
        { let mut s = Istream::new(&t); let mut v = 777.0; s.read_f64(&mut v); got.push(format!("{} {} {}", hx(v), state(&s), s.consumed())); }
        { let mut s = Istream::new(&t); let mut v = 777i32; s.read_i32(&mut v); got.push(format!("{} {} {}", v, state(&s), s.consumed())); }
        { let mut s = Istream::new(&t); let mut v = 777u16; s.read_u16(&mut v); got.push(format!("{} {} {}", v, state(&s), s.consumed())); }
        { let mut s = Istream::new(&t); let mut v = Vec::new(); s.read_string(&mut v); got.push(format!("{} {} {}", show(&v), state(&s), s.consumed())); }
        n += 1;
        for (k, g) in got.iter().enumerate() {
            if g != f[2 + k] { bad.push(format!("{} field {}: key {} port {}", f[1], k, f[2 + k], g)); }
        }
    }
    report("str", n, &bad);
}

#[test]
fn streams_of_bim_and_fam_lines() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in key("seq_fixture.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let t = text(f[1]);
        let mut s = Istream::new(&t);
        let mut got: Vec<String> = Vec::new();
        let (mut a, mut b, mut c, mut d) = (b"x".to_vec(), b"x".to_vec(), b"x".to_vec(), b"x".to_vec());
        let (mut g, mut bp, mut u1, mut u2) = (777.0f64, 777i32, 777u16, 777u16);
        let mut round = 0;
        while round < 6 && s.good() {
            if f[2] == "bim" {
                s.read_string(&mut a); got.push(format!("{} {}", show(&a), state(&s)));
                s.read_string(&mut b); got.push(format!("{} {}", show(&b), state(&s)));
                s.read_f64(&mut g); got.push(format!("{} {}", hx(g), state(&s)));
                s.read_i32(&mut bp); got.push(format!("{} {}", bp, state(&s)));
                s.read_string(&mut c); got.push(format!("{} {}", show(&c), state(&s)));
                s.read_string(&mut d); got.push(format!("{} {}", show(&d), state(&s)));
            } else {
                s.read_string(&mut a); got.push(format!("{} {}", show(&a), state(&s)));
                s.read_string(&mut b); got.push(format!("{} {}", show(&b), state(&s)));
                s.read_string(&mut c); got.push(format!("{} {}", show(&c), state(&s)));
                s.read_string(&mut d); got.push(format!("{} {}", show(&d), state(&s)));
                s.read_u16(&mut u1); got.push(format!("{} {}", u1, state(&s)));
                s.read_u16(&mut u2); got.push(format!("{} {}", u2, state(&s)));
            }
            round += 1;
        }
        n += 1;
        if got[..] != f[3..] { bad.push(format!("{line}\n  port: {}", got.join("\t"))); }
    }
    report("seq", n, &bad);
}

/// cojo_fast's `atof`, `atoi` and `has_number_prefix` (moved unchanged) against glibc: the
/// lines where they differ are listed in validation/cxx/fmtg_known_differences.tsv with both
/// values; every other line must agree, and a listed line must still give the listed value
/// (one of the values separated by `|` where cojo_fast's `atof` depends on the platform: it scales
/// a hexadecimal mantissa by `2f64.powi(e)`, whose underflow differs between platforms).
#[test]
fn moved_atof_atoi_against_glibc() {
    let known = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../validation/cxx/fmtg_known_differences.tsv")).unwrap();
    let known: std::collections::BTreeMap<(String, String), (String, String)> = known
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| { let f: Vec<&str> = l.split('\t').collect(); ((f[0].to_string(), f[1].to_string()), (f[2].to_string(), f[3].to_string())) })
        .collect();
    let (mut n, mut bad, mut listed) = (0, Vec::new(), 0);
    for line in key("str_fixture.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let t = text(f[1]);
        let Ok(s) = std::str::from_utf8(&t) else { continue };   // cojo_fast reads text as str
        let consumed: usize = f[2].split(' ').nth(1).unwrap().parse().unwrap();
        let pairs = [
            ("atof", f[5].to_string(), hx(fmtg::atof(s))),
            ("atoi", f[6].to_string(), fmtg::atoi(s).to_string()),
            ("has_number_prefix", ((consumed > 0) as u8).to_string(), (fmtg::has_number_prefix(s) as u8).to_string()),
        ];
        n += 1;
        for (name, want, got) in pairs {
            match known.get(&(name.to_string(), f[1].to_string())) {
                Some((kw, kg)) => { listed += 1; if *kw != want || !kg.split('|').any(|k| k == got) { bad.push(format!("{name} {}: listed {kw} {kg}, now {want} {got}", f[1])); } }
                None => if want != got { bad.push(format!("{name}\t{}\t{want}\t{got}", f[1])); },
            }
        }
    }
    assert_eq!(listed, known.len(), "a listed line is not in the key");
    report("fmtg", n, &bad);
}
