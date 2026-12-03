// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The answer key of `fast_numpy::linalg` (fixtures/linalg_numpy.tsv, made by
//! fixtures/linalg_gen.py with numpy 2.4.3 and the reference BLAS and LAPACK 3.11.0): every
//! bit of every output of lstsq, solve, svd(compute_uv=False) and cond. The inputs are made
//! from the recipes in the fixture by the generator of linalg_gen.py, repeated here bit for bit.
use fast_numpy::linalg;

const GOLD: u64 = 0x9E3779B97F4A7C15;

/// u(S, k) of linalg_gen.py: splitmix64 of (S << 40) + k, its top 53 bits times 2^-53.
fn u01(seed: u64, k: u64) -> f64 {
    let mut z = (seed << 40).wrapping_add(k).wrapping_add(GOLD);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * f64::from_bits((1023u64 - 53) << 52)
}

/// Python's float.fromhex of float.hex() output.
fn parse_hex(s: &str) -> f64 {
    match s {
        "inf" => return f64::INFINITY,
        "-inf" => return f64::NEG_INFINITY,
        "nan" => return f64::NAN,
        _ => {}
    }
    let (neg, body) = match s.strip_prefix('-') { Some(b) => (true, b), None => (false, s) };
    let body = body.strip_prefix("0x").unwrap_or_else(|| panic!("not hexadecimal: {s}"));
    let (mant, exp) = body.split_once('p').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (int, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let m = u64::from_str_radix(&format!("{int}{frac}"), 16).unwrap();
    assert!(m < 1 << 53, "too many digits: {s}");
    let e = exp - 4 * frac.len() as i32;
    let pow2 = |k: i32| f64::from_bits(((1023 + k) as u64) << 52);
    let e1 = e.clamp(-1000, 960);
    let v = (m as f64) * pow2(e1) * pow2(e - e1);
    if neg { -v } else { v }
}

/// The matrix of a recipe, by columns, with its shape.
fn make(recipe: &str) -> (usize, usize, Vec<f64>) {
    let tok: Vec<&str> = recipe.split(' ').collect();
    let m: usize = tok[0].parse().unwrap();
    let n: usize = tok[1].parse().unwrap();
    let base: Vec<&str> = tok[2].split(':').collect();
    let mut a = vec![0.0f64; m * n];
    match base[0] {
        "rand" => { let s = base[1].parse().unwrap(); for k in 0..m * n { a[k] = 2.0 * u01(s, k as u64) - 1.0; } }
        "pos" => { let s = base[1].parse().unwrap(); for k in 0..m * n { a[k] = 1.0 + 99.0 * u01(s, k as u64); } }
        "int" => {
            let s = base[1].parse().unwrap();
            let kk: f64 = base[2].parse::<i64>().unwrap() as f64;
            for k in 0..m * n { a[k] = (u01(s, k as u64) * (2.0 * kk + 1.0)).floor() - kk; }
        }
        "xtx" => {
            let s = base[1].parse().unwrap();
            let m0: usize = base[2].parse().unwrap();
            assert_eq!(m, n);
            let x: Vec<f64> = (0..m0 * n).map(|k| 2.0 * u01(s, k as u64) - 1.0).collect();
            for i in 0..m0 { for j in 0..n { for l in 0..n { a[j + l * n] += x[i + j * m0] * x[i + l * m0]; } } }
        }
        "hex" => { for (k, h) in base[1].split(',').enumerate() { a[k] = parse_hex(h); } }
        _ => panic!("unknown recipe {recipe}"),
    }
    for t in &tok[3..] {
        let p: Vec<&str> = t.split(':').collect();
        let col = |s: &str| s.parse::<usize>().unwrap();
        match p[0] {
            "ones" => { let j = col(p[1]); for i in 0..m { a[i + j * m] = 1.0; } }
            "zero" => { let j = col(p[1]); for i in 0..m { a[i + j * m] = 0.0; } }
            "dup" => { let (j, k) = (col(p[1]), col(p[2])); for i in 0..m { a[i + j * m] = a[i + k * m]; } }
            "coll" => {
                let (j, k) = (col(p[1]), col(p[2]));
                let d: f64 = p[3].parse().unwrap();
                let s: u64 = p[4].parse().unwrap();
                for i in 0..m { a[i + j * m] = a[i + k * m] + d * (2.0 * u01(s, i as u64) - 1.0); }
            }
            "scale" => { let j = col(p[1]); let v: f64 = p[2].parse().unwrap(); for i in 0..m { a[i + j * m] = v * a[i + j * m]; } }
            "wrow" => {
                let s: u64 = p[1].parse().unwrap();
                for i in 0..m { let w = 0.5 + u01(s, i as u64); for j in 0..n { a[i + j * m] = w * a[i + j * m]; } }
            }
            "adddiag" => { let v: f64 = p[1].parse().unwrap(); for i in 0..m.min(n) { a[i + i * m] += v; } }
            _ => panic!("unknown modifier {t}"),
        }
    }
    (m, n, a)
}

fn field<'a>(fields: &'a [&'a str], key: &str) -> Option<&'a str> {
    fields.iter().find_map(|f| f.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
}
fn hexes(s: &str) -> Vec<f64> { if s.is_empty() { vec![] } else { s.split(',').map(parse_hex).collect() } }
fn same(a: &[f64], b: &[f64]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()) }
fn hx(v: &[f64]) -> String { v.iter().map(|x| format!("{x:e}")).collect::<Vec<_>>().join(",") }

#[test]
fn linalg_matches_numpy() {
    let text = include_str!("fixtures/linalg_numpy.tsv");
    let mut counts: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut failures = Vec::new();
    for line in text.lines() {
        if line.starts_with('#') || line.is_empty() { continue; }
        let f: Vec<&str> = line.split('\t').collect();
        let func = f[0];
        let (m, n, a) = make(f[1]);
        let mut why = None;
        match func {
            "lstsq" | "lstsq_col" => {
                let (_, _, b) = make(f[2]);
                let want_x = hexes(field(&f, "x").unwrap());
                let want_r = hexes(field(&f, "resid").unwrap());
                let want_rank: usize = field(&f, "rank").unwrap().parse().unwrap();
                let want_s = hexes(field(&f, "s").unwrap());
                match linalg::lstsq_cols(&a, m, n, &b) {
                    Ok(r) => {
                        if r.rank != want_rank { why = Some(format!("rank {} != {}", r.rank, want_rank)); }
                        else if !same(&r.s, &want_s) { why = Some(format!("s {} != {}", hx(&r.s), hx(&want_s))); }
                        else if !same(&r.x, &want_x) { why = Some(format!("x {} != {}", hx(&r.x), hx(&want_x))); }
                        else if !same(&r.residuals, &want_r) { why = Some(format!("resid {} != {}", hx(&r.residuals), hx(&want_r))); }
                    }
                    Err(e) => why = Some(format!("error {e}")),
                }
            }
            "svd" => {
                let want_s = hexes(field(&f, "s").unwrap());
                let want_c = parse_hex(field(&f, "cond").unwrap());
                match (linalg::svdvals_cols(&a, m, n), linalg::cond_cols(&a, m, n)) {
                    (Ok(s), Ok(c)) => {
                        if !same(&s, &want_s) { why = Some(format!("s {} != {}", hx(&s), hx(&want_s))); }
                        else if c.to_bits() != want_c.to_bits() { why = Some(format!("cond {c:e} != {want_c:e}")); }
                    }
                    (r1, r2) => why = Some(format!("error {:?} {:?}", r1.err(), r2.err())),
                }
            }
            "solve" => {
                let (_, _, b) = make(f[2]);
                let got = linalg::solve_cols(&a, n, &b);
                match (field(&f, "x"), field(&f, "err"), got) {
                    (Some(x), None, Ok(g)) => { let want = hexes(x); if !same(&g, &want) { why = Some(format!("x {} != {}", hx(&g), hx(&want))); } }
                    (None, Some(e), Err(g)) => { if g.0 != e { why = Some(format!("error {} != {}", g.0, e)); } }
                    (_, _, g) => why = Some(format!("outcome differs: {g:?}")),
                }
            }
            _ => panic!("unknown function {func}"),
        }
        let c = counts.entry(format!("{func} n={n:>3}")).or_default();
        c.0 += 1;
        if let Some(w) = why { c.1 += 1; failures.push(format!("{func} [{}]: {w}", f[1])); }
    }
    for (k, (all, bad)) in &counts { eprintln!("{k}: {} of {all} identical", all - bad); }
    for f in failures.iter().take(30) { eprintln!("{f}"); }
    assert!(failures.is_empty(), "{} cases differ from numpy", failures.len());
}
