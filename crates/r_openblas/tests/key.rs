// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_r_openblas against R 4.5.2 linked to OpenBLAS 0.3.34, every bit
//! (tests/fixtures/r_openblas_key.txt, made by validation/r_openblas/make_key.R).
use fast_r_openblas::glm::{glm_fit, Family};
use fast_r_openblas::*;
use std::collections::HashMap;

struct Case { kind: String, p: HashMap<String, String>, input: HashMap<String, Vec<f64>>, out: Vec<(String, Vec<u64>)> }

fn cases() -> Vec<Case> {
    let path = std::env::var("FAST_R_OPENBLAS_KEY").unwrap_or_else(|_| format!("{}/tests/fixtures/r_openblas_key.txt", env!("CARGO_MANIFEST_DIR")));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut v = Vec::new();
    let mut cur: Option<Case> = None;
    for line in text.lines() {
        if line.starts_with('#') { continue; }
        let mut it = line.split(' ');
        match it.next() {
            Some("case") => {
                let kind = it.next().unwrap().to_string();
                let p = it.map(|kv| { let (k, v) = kv.split_once('=').unwrap(); (k.to_string(), v.to_string()) }).collect();
                cur = Some(Case { kind, p, input: HashMap::new(), out: Vec::new() });
            }
            Some("in") => { let name = it.next().unwrap().to_string(); cur.as_mut().unwrap().input.insert(name, it.filter(|s| !s.is_empty()).map(|s| s.parse().unwrap()).collect()); }
            Some("out") => {
                let name = it.next().unwrap().to_string();
                let words: Vec<&str> = it.filter(|s| !s.is_empty()).collect();
                // a long output is kept as `h:` and the hash of its words (HASHED marks it)
                let v = match words.first().and_then(|w| w.strip_prefix("h:")) {
                    Some(h) => vec![HASHED, u64::from_str_radix(h, 16).unwrap()],
                    None => words.iter().map(|s| u64::from_str_radix(s, 16).unwrap()).collect(),
                };
                cur.as_mut().unwrap().out.push((name, v));
            }
            Some("end") => v.push(cur.take().unwrap()),
            _ => {}
        }
    }
    v
}

fn bits(x: &[f64]) -> Vec<u64> { x.iter().map(|v| v.to_bits()).collect() }

/// The first word of an output of which the key holds the hash (not a value R computes here: a signalling NaN pattern).
const HASHED: u64 = 0x7ff4_0000_0000_dead;

/// FNV-1a of the words, every NaN as the same word.
fn fnv(words: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &w in words {
        let w = if f64::from_bits(w).is_nan() { 0x7ff8_0000_0000_0000 } else { w };
        for b in w.to_le_bytes() { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    }
    h
}

/// Compare every output of a case that `got` knows; returns the number of outputs that differ.
fn check(c: &Case, got: &HashMap<&str, Vec<u64>>, shown: &mut usize) -> usize {
    let mut bad = 0;
    for (name, want) in &c.out {
        let Some(g) = got.get(name.as_str()) else { continue };
        // NA and NaN: compare as "is NaN"
        let same = if want.len() == 2 && want[0] == HASHED { fnv(g) == want[1] }
                   else { g.len() == want.len() && g.iter().zip(want).all(|(a, b)| a == b || (f64::from_bits(*a).is_nan() && f64::from_bits(*b).is_nan())) };
        if !same {
            bad += 1;
            if *shown < 8 {
                *shown += 1;
                let i = g.iter().zip(want).position(|(a, b)| a != b).unwrap_or(0);
                eprintln!("{} {:?}: {name} differs ({} of {} words; lengths {} and {}); word {i}: {:016x} for {:016x}", c.kind, c.p, g.iter().zip(want).filter(|(a, b)| a != b).count(), want.len(), g.len(), want.len(),
                          g.get(i).copied().unwrap_or(0), want.get(i).copied().unwrap_or(0));
            }
        }
    }
    bad
}

#[test]
fn qr_and_lm_fit() {
    let (mut n, mut bad, mut shown) = (0, 0, 0);
    for c in cases().iter().filter(|c| c.kind == "qr") {
        let (nr, p): (usize, usize) = (c.p["n"].parse().unwrap(), c.p["p"].parse().unwrap());
        let x = Matrix::new(nr, p, c.input["x"].clone());
        let y = &c.input["y"];
        let q = qr(&x, 1e-7);
        let f = lm_fit(&x, y, 1e-7).unwrap();
        let mut got = HashMap::new();
        got.insert("qr", bits(&q.qr.data));
        got.insert("qraux", bits(&q.qraux));
        got.insert("pivot", q.pivot.iter().map(|&j| ((j + 1) as f64).to_bits()).collect());
        got.insert("rank", vec![(q.rank as f64).to_bits()]);
        got.insert("Q", bits(&qr_q(&q).data));
        got.insert("R", bits(&qr_r(&q).data));
        got.insert("coef", bits(&f.coefficients));
        got.insert("residuals", bits(&f.residuals));
        got.insert("effects", bits(&f.effects));
        got.insert("lmrank", vec![(f.rank as f64).to_bits()]);
        n += 1;
        bad += (check(c, &got, &mut shown) > 0) as usize;
    }
    assert!(n > 80 && bad == 0, "{bad} of {n} cases differ");
}

#[test]
fn glm() {
    let (mut n, mut bad, mut shown) = (0, 0, 0);
    for c in cases().iter().filter(|c| c.kind == "glm") {
        let (nr, p): (usize, usize) = (c.p["n"].parse().unwrap(), c.p["p"].parse().unwrap());
        let fam = if c.p["family"] == "binomial" { Family::Binomial } else { Family::Gaussian };
        let x = Matrix::new(nr, p, c.input["x"].clone());
        let f = glm_fit(&x, &c.input["y"], Some(&c.input["weights"]), Some(&c.input["offset"]), fam).unwrap();
        let mut got = HashMap::new();
        got.insert("coef", bits(&f.coefficients));
        got.insert("eta", bits(&f.linear_predictors));
        got.insert("mu", bits(&f.fitted_values));
        got.insert("residuals", bits(&f.residuals));
        got.insert("deviance", vec![f.deviance.to_bits()]);
        got.insert("weights", bits(&f.weights));
        n += 1;
        let mut b = check(c, &got, &mut shown);
        if f.iter.to_string() != c.p["iter"] || (f.converged as u8).to_string() != c.p["converged"] || f.rank.to_string() != c.p["rank"] {
            b += 1;
            eprintln!("{:?}: iter {}, converged {}, rank {}", c.p, f.iter, f.converged, f.rank);
        }
        bad += (b > 0) as usize;
    }
    assert!(n > 150 && bad == 0, "{bad} of {n} cases differ");
}

#[test]
fn products_and_solve() {
    let (mut n, mut bad, mut shown) = (0, 0, 0);
    for c in cases().iter().filter(|c| c.kind == "prod") {
        let (nr, p): (usize, usize) = (c.p["n"].parse().unwrap(), c.p["p"].parse().unwrap());
        let a = Matrix::new(nr, p, c.input["A"].clone());
        let b = Matrix::new(p, 3, c.input["B"].clone());
        let v = Matrix::new(p, 1, c.input["v"].clone());
        let u = Matrix::new(nr, 1, c.input["u"].clone());
        let cc = Matrix::new(nr, 2, c.input["C"].clone());
        let s = Matrix::new(p, p, c.input["S"].clone());
        let r1 = Matrix::new(p, 2, c.input["R1"].clone());
        let r = Matrix::new(p, 1, c.input["r"].clone());
        let mut got = HashMap::new();
        got.insert("AB", bits(&matprod(&a, &b).unwrap().data));
        got.insert("Av", bits(&matprod(&a, &v).unwrap().data));
        got.insert("uA", bits(&matprod(&t(&u), &a).unwrap().data));
        got.insert("tAC", bits(&matprod(&t(&a), &cc).unwrap().data));
        got.insert("tAu", bits(&matprod(&t(&a), &u).unwrap().data));
        got.insert("crossAC", bits(&crossprod(&a, &cc).unwrap().data));
        got.insert("crossAu", bits(&crossprod(&a, &u).unwrap().data));
        got.insert("crossuA", bits(&crossprod(&u, &a).unwrap().data));
        got.insert("solveS", bits(&solve_inverse(&s).unwrap().data));
        got.insert("solveSR", bits(&solve(&s, &r1).unwrap().data));
        got.insert("solveSr", bits(&solve(&s, &r).unwrap().data));
        n += 1;
        bad += (check(c, &got, &mut shown) > 0) as usize;
    }
    assert!(n > 60 && bad == 0, "{bad} of {n} cases differ");
}
