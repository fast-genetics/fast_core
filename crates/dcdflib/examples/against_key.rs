// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Compare the port with a key of any size read from standard input:
//!   validation/dcdflib/make_key.sh 2000000 | cargo run --release -p fast_dcdflib --example against_key
use std::io::BufRead;
fn main() {
    let (mut n, mut bad) = (0u64, 0u64);
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let (x, want) = line.split_once('\t').unwrap();
        let x = f64::from_bits(u64::from_str_radix(x, 16).unwrap());
        n += 1;
        if fast_dcdflib::pchisq1(x).to_bits() != u64::from_str_radix(want, 16).unwrap() {
            bad += 1;
            if bad <= 10 { eprintln!("{line}: port {:016x}", fast_dcdflib::pchisq1(x).to_bits()); }
        }
    }
    println!("{n} results, {bad} differ");
    if bad > 0 || n == 0 { std::process::exit(1); }
}
