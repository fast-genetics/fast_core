// fast_numpy::reduce and ::stats against the pinned NumPy: every bit (tests/fixtures/reduce_gen.py).
mod common;
use common::*;
use fast_numpy::{reduce, stats};

fn check(what: &str, case: &str, got: &[f64], want: &[f64], bad: &mut Vec<String>) {
    if got.len() != want.len() || got.iter().zip(want).any(|(a, b)| !same(*a, *b)) {
        let at = got.iter().zip(want).position(|(a, b)| !same(*a, *b));
        bad.push(format!("{what} {case}: first difference at {at:?}: {:?} against {:?}", at.map(|i| got[i]), at.map(|i| want[i])));
    }
}

#[test]
fn reductions_and_statistics() {
    let (mut n, mut bad) = (0, Vec::new());
    for line in fixture("reduce.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        n += 1;
        match f[0] {
            "vec" => {
                let case = format!("{} n={}", f[1], f[2]);
                let a = unhex_list(f[3]);
                let rev: Vec<f64> = a.iter().rev().copied().collect();
                check("sum", &case, &[reduce::pairwise_sum(&a)], &[unhex(f[4])], &mut bad);
                check("mean", &case, &[reduce::mean(&a)], &[unhex(f[5])], &mut bad);
                check("var", &case, &[reduce::var(&a, 0)], &[unhex(f[6])], &mut bad);
                check("std", &case, &[reduce::std(&a, 0)], &[unhex(f[7])], &mut bad);
                if a.len() > 1 { check("var ddof=1", &case, &[reduce::var(&a, 1)], &[unhex(f[8])], &mut bad); }
                check("median", &case, &[stats::median(&a)], &[unhex(f[9])], &mut bad);
                check("dot", &case, &[reduce::dot(&a, &rev)], &[unhex(f[10])], &mut bad);
            }
            "mat" => {
                let (rows, cols): (usize, usize) = (f[2].parse().unwrap(), f[3].parse().unwrap());
                let case = format!("{} {rows}x{cols}", f[1]);
                let a = unhex_list(f[4]);
                check("sum axis 0", &case, &reduce::sum_rows(&a, rows, cols), &unhex_list(f[5]), &mut bad);
                check("sum axis 1", &case, &reduce::sum_cols(&a, rows, cols), &unhex_list(f[6]), &mut bad);
                check("sum all", &case, &[reduce::pairwise_sum(&a)], &[unhex(f[7])], &mut bad);
                let m: Vec<f64> = reduce::sum_rows(&a, rows, cols).iter().map(|s| s / rows as f64).collect();
                check("mean axis 0", &case, &m, &unhex_list(f[8]), &mut bad);
                if rows > 1 {
                    let c = stats::cov_of_rows(&a, rows, cols);
                    check("cov", &case, &c, &unhex_list(f[9]), &mut bad);
                    let d: Vec<f64> = c.iter().map(|v| v / rows as f64).collect();
                    check("cov / n", &case, &d, &unhex_list(f[10]), &mut bad);
                }
            }
            "linspace" => {
                let (a, b, num): (f64, f64, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse().unwrap());
                let y = stats::linspace(a, b, num);
                check("linspace", line.get(..30).unwrap_or(line), &y, &unhex_list(f[4]), &mut bad);
                let fl: Vec<String> = y.iter().map(|v| (v.floor() as i64).to_string()).collect();
                if fl.join(" ") != f[5] { bad.push(format!("floor(linspace) {a} {b} {num}")); }
            }
            other => panic!("unknown case {other}"),
        }
    }
    for b in bad.iter().take(25) { eprintln!("{b}"); }
    assert!(bad.is_empty(), "{} of the checks on {n} cases differ", bad.len());
    eprintln!("reduce and stats: {n} cases identical to NumPy 2.4.3");
}
