// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The panel against PLINK 1.9 itself (`tests/fixtures/panel_key`, made by
//! validation/panel/make_key.py with v1.90b7.2): for 40 synthetic filesets of every kind, PLINK's
//! exit status and error message (for a damaged .bed file, the stop of the first computation
//! that reads it, `bed_stop`), or the counts of its log, the variants in the order it loads them
//! with chromosome code, position, alleles and every founder's genotype (--recode A-transpose),
//! and the allele it counts with the founders' chromosomes (--freq); on the plain path and on
//! the fast one with 1 and 4 threads.
use fast_plink::panel::{marker_reverse, Geno};
use fast_plink::{Panel, Run};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const RUNS: [Run; 3] = [Run::PLAIN, Run { threads: 1, plain: false }, Run { threads: 4, plain: false }];
/// Opened by the port with `not_ported` set, where PLINK stops: a `.bim` header line and a `.bed`
/// file that is not variant-major (PLINK's rules for them are not ported; every computation
/// refuses such a panel).
const REFUSED_LATER: [&str; 3] = ["bim_header_line", "bed_sample_major", "bed_without_magic"];

fn read(p: &Path) -> String { std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())) }
fn has(v: &[u64], s: usize) -> bool { v[s / 64] >> (s % 64) & 1 == 1 }
fn copies(g: &Geno, s: usize) -> String {
    if has(&g.hom1, s) { "2".into() } else if has(&g.het, s) { "1".into() } else if has(&g.hom2, s) { "0".into() } else { "NA".into() }
}

fn check(dir: &Path, run: Run) -> Result<(), String> {
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let exp = dir.join("expected");
    let load: HashMap<String, usize> = read(&exp.join("load.tsv")).lines().map(|l| { let (k, v) = l.split_once('\t').unwrap(); (k.to_string(), v.parse().unwrap()) }).collect();
    let prefix = dir.join("panel");
    let opened = Panel::open_with(prefix.to_str().unwrap(), run);
    if load["status"] != 0 {
        let want = read(&exp.join("error.txt"));
        let same = |stop: &fast_plink::Stop| -> Result<(), String> {
            let got = stop.log.join("\n");
            if stop.status as usize != load["status"] { return Err(format!("status {} instead of {}", stop.status, load["status"])); }
            if got.trim() != want.trim() { return Err(format!("error {got:?} instead of {want:?}")); }
            Ok(())
        };
        return match opened {
            Err(stop) => same(&stop),
            // a damaged .bed file stops the first computation that reads it, with PLINK's message
            Ok(p) if p.bed_stop().is_some() => same(p.bed_stop().unwrap()),
            Ok(p) if REFUSED_LATER.contains(&name.as_str()) && p.not_ported().is_some() => Ok(()),
            Ok(_) => Err("opened where PLINK stops".into()),
        };
    }
    let p = opened.map_err(|s| format!("stopped where PLINK loads: {:?}", s.log))?;
    let counts = (p.len(), p.n_lines(), p.n_samples(), p.sex_counts(), p.founder_ct(), p.n_samples() - p.founder_ct());
    let want = (load["variants"], load["lines"], load["people"], (load["males"], load["females"], load["ambiguous"]), load["founders"], load["nonfounders"]);
    if counts != want { return Err(format!("counts {counts:?} instead of {want:?}")); }
    // the variants kept, in the order PLINK loads them, with every founder's genotype
    let traw: Vec<Vec<String>> = read(&exp.join("traw.tsv")).lines().map(|l| l.split('\t').map(String::from).collect()).collect();
    if traw.len() != p.len() { return Err(format!("{} variants instead of {}", p.len(), traw.len())); }
    let s = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    for (i, t) in traw.iter().enumerate() {
        let got = [p.chrom(i).to_string(), s(p.id(i)), p.pos(i).to_string(), s(p.allele1(i)), s(p.allele2(i))];
        if got.as_slice() != &t[..5] { return Err(format!("variant {i}: {got:?} instead of {:?}", &t[..5])); }
    }
    if p.not_ported().is_some() { return Ok(()); }   // X, Y, MT: PLINK's sex-dependent counting is not ported
    // the counted allele and the founders' chromosomes; every founder's genotype
    let freq: Vec<Vec<String>> = read(&exp.join("freq.tsv")).lines().map(|l| l.split('\t').map(String::from).collect()).collect();
    for i in 0..p.len() {
        let g = p.geno(i).map_err(|e| e.to_string())?;
        let n: u32 = [&g.hom1, &g.het, &g.hom2].iter().map(|v| v.iter().map(|w| w.count_ones()).sum::<u32>()).sum();
        let (a1, a2) = if marker_reverse(&g) { (s(p.allele2(i)), s(p.allele1(i))) } else { (s(p.allele1(i)), s(p.allele2(i))) };
        let got = [s(p.id(i)), a1, a2, (2 * n).to_string()];
        if got.as_slice() != freq[i].as_slice() { return Err(format!("freq of variant {i}: {got:?} instead of {:?}", freq[i])); }
        for smp in 0..p.n_samples() {
            if p.is_founder(smp) && copies(&g, smp) != traw[i][5 + smp] { return Err(format!("variant {i}, sample {smp}: {} instead of {}", copies(&g, smp), traw[i][5 + smp])); }
        }
    }
    Ok(())
}

#[test]
fn panels_as_plink_loads_them() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/panel_key");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&root).unwrap().map(|e| e.unwrap().path()).collect();
    dirs.sort();
    let mut bad = Vec::new();
    for d in &dirs { for run in RUNS { if let Err(e) = check(d, run) { bad.push(format!("{} ({run:?}): {e}", d.file_name().unwrap().to_string_lossy())); } } }
    for b in &bad { eprintln!("{b}"); }
    assert_eq!(dirs.len(), 40);
    assert!(bad.is_empty(), "{} of {} differ from PLINK", bad.len(), dirs.len() * RUNS.len());
}
