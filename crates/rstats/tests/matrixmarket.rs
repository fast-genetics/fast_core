// SPDX-License-Identifier: GPL-3.0-or-later
//! `fast_rstats::matrixmarket` against files written by Matrix::writeMM of R
//! (tests/fixtures/matrixmarket_gen.R).
use fast_rstats::matrixmarket::{columns_of, print_value, write_symmetric};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name) }
fn double(hex: &str) -> f64 { f64::from_bits(u64::from_str_radix(hex, 16).unwrap()) }

#[test]
fn numbers_as_cholmod_writes_them() {
    let text = std::fs::read_to_string(fixture("matrixmarket_values.tsv")).unwrap();
    let (mut n, mut bad) = (0, Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let (bits, want) = line.split_once('\t').unwrap();
        let x = double(bits);
        let got = print_value(x);
        n += 1;
        if got != want && bad.len() < 10 { bad.push(format!("{x:e}: {got}, R writes {want}")); }
    }
    assert!(n > 5000, "only {n} values in the fixture");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn symmetric_matrices_byte_for_byte() {
    for k in 1..=6 {
        let want = std::fs::read(fixture(&format!("matrixmarket_sym_{k}.mtx"))).unwrap();
        let trip = std::fs::read_to_string(fixture(&format!("matrixmarket_sym_{k}.tsv"))).unwrap();
        let entries: Vec<(u32, u32, f64)> = trip.lines().map(|l| { let f: Vec<&str> = l.split('\t').collect(); (f[0].parse::<u32>().unwrap() - 1, f[1].parse::<u32>().unwrap() - 1, double(f[2])) }).collect();
        let n: usize = String::from_utf8_lossy(&want).lines().nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
        let mut got = Vec::new();
        write_symmetric(&mut got, n, &columns_of(n, &entries)).unwrap();
        assert!(got == want, "matrix {k} differs:\n{}", String::from_utf8_lossy(&got).lines().zip(String::from_utf8_lossy(&want).lines()).find(|(a, b)| a != b).map(|(a, b)| format!("{a} | R: {b}")).unwrap_or_default());
    }
}
