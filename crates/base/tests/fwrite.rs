// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_base::fwrite::write_double` against data.table 1.18.6.1's `fwrite()` under R 4.5.2
//! (tests/fixtures/fwrite_double.tsv, made by validation/fread/make_key_fwrite.R in the image of
//! SAIGE 1.5.3): the double as its 64 bits in hexadecimal, `scipen`, `dec`, `forceDecimal` (T or
//! F), and the text, with `na = "NA"`. Every byte.
use fast_base::fwrite::{write_double, WriteOptions};

#[test]
fn fwrite_double() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/fwrite_double.tsv")).unwrap();
    let (mut n, mut bad) = (0usize, Vec::new());
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        assert_eq!(f.len(), 5, "{line}");
        let x = f64::from_bits(u64::from_str_radix(f[0], 16).unwrap());
        let o = WriteOptions { na: "NA".into(), dec: f[2].as_bytes()[0], scipen: f[1].parse().unwrap(), force_decimal: f[3] == "T" };
        let got = write_double(x, &o);
        n += 1;
        if got != f[4] && bad.len() < 10 { bad.push(format!("{line}: port {got}")); }
    }
    eprintln!("fwrite_double: {n} lines");
    assert!(n > 12000);
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn defaults() {
    let o = WriteOptions::default();
    assert_eq!(write_double(f64::NAN, &o), "");
    assert_eq!(write_double(0.1, &o), "0.1");
    assert_eq!(write_double(-1e-20, &o), "-1e-20");
}
