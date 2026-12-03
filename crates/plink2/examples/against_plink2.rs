// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Compare every fileset of a directory made by `validation/plink2/make_key.sh large <dir>`
//! with plink2's matrices:
//!   cargo run --release -p fast_plink2 --example against_plink2 -- <dir>
#[path = "../tests/common/mod.rs"]
mod common;

fn main() {
    let dir = std::env::args().nth(1).expect("a directory");
    let mut prefixes: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "bed")).map(|p| p.with_extension("").to_str().unwrap().to_string()).collect();
    prefixes.sort();
    let (mut n, mut bad) = (0, Vec::new());
    for p in &prefixes {
        let (k, b) = common::compare(p);
        n += k; bad.extend(b);
    }
    for b in &bad { eprintln!("{b}"); }
    println!("{} filesets, {n} comparisons, {} differ", prefixes.len(), bad.len());
    if !bad.is_empty() || n == 0 { std::process::exit(1); }
}
