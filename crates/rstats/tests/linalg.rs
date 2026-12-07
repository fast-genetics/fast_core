// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The linear algebra routines against R (fixtures/linalg_*.txt, made by fixtures/linalg_gen.R).
mod stats_fixture;
use fast_rstats::linalg::{self, Matrix};
use stats_fixture::{run, Case, Out};

fn square(c: &Case, k: &str) -> Matrix {
    match c.arg_usize("n") { Some(n) => { let v = c.vec(k); Matrix::new(n, v.len() / n, v.to_vec()) } None => c.mat(k) }
}
fn put(out: &mut Out, r: Result<Matrix, String>) {
    match r { Ok(m) => out.mat("value", &m), Err(e) => out.err(&e) }
}

#[test]
fn linalg_matches_r() {
    for name in ["linalg_prod", "linalg_solve"] { run(name, &|c, out| {
        match c.func.as_str() {
            "matprod" => put(out, linalg::matprod(&c.mat("x"), &c.mat("y"))),
            "crossprod" => put(out, linalg::crossprod(&c.mat("x"), Some(&c.mat("y")))),
            "crossprod1" => put(out, linalg::crossprod(&c.mat("x"), None)),
            "t" => out.mat("value", &c.mat("x").t()),
            "diag" => out.dbl("value", &c.mat("x").diag()),
            "solve" => put(out, linalg::solve(&square(c, "a"), &square(c, "b"))),
            "solve1" => {
                let mut a = square(c, "a");
                if c.arg("scale").is_some() { for v in a.data.iter_mut() { *v *= f64::from_bits(((1023 - 300) as u64) << 52); } }
                match c.arg_f64("tol") {
                    Some(tol) => put(out, linalg::solve::solve_tol(&a, &Matrix::identity(a.nrow), tol)),
                    None => put(out, linalg::solve_inverse(&a)),
                }
            }
            "eigen1" => match linalg::eigen_symmetric_1x1(&c.mat("a")) {
                Ok(e) => { out.dbl("values", &e.values); out.mat("vectors", &e.vectors); }
                Err(e) => out.err(&e),
            },
            _ => return false,
        }
        true
    }); }
}

/// `isSymmetric` and `all.equal` of numbers against R 4.3.3 (fixtures/linalg_symmetric.tsv).
#[test]
fn symmetric_as_r() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/linalg_symmetric.tsv")).unwrap();
    let h = |s: &str| -> Vec<f64> { s.split_whitespace().map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap())).collect() };
    let (mut n, mut bad) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "sym" => { let k: usize = f[1].parse().unwrap(); (linalg::is_symmetric(&Matrix::new(k, k, h(f[2]))), f[3].trim() == "1") }
            "eq" => (linalg::all_equal_numeric(&h(f[3]), &h(f[4]), h(f[1])[0]), f[5].trim() == "1"),
            _ => continue,
        };
        n += 1;
        if got != want { bad += 1; if bad < 10 { eprintln!("line {n}: {} gives {got}, R {want}", f[0]); } }
    }
    assert!(n > 1900 && bad == 0, "{bad} of {n} differ");
}
