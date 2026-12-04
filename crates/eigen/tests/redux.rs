// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Reductions and the vector exp against Eigen 3.3.9 itself (`tests/redux_fixture.tsv`, made
//! by validation/eigen/make_key.sh with R's compiler flags): every bit of every result.
use fast_eigen::v339 as e;

fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }
fn v(s: &str) -> Vec<f64> { s.split(' ').filter(|t| !t.is_empty()).map(h).collect() }
fn same(a: f64, b: f64) -> bool { if a.is_nan() || b.is_nan() { a.is_nan() && b.is_nan() } else { a.to_bits() == b.to_bits() } }

#[test]
fn as_eigen() {
    let path = std::env::var("EIGEN_REDUX_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/redux_fixture.tsv").to_string());
    let text = std::fs::read_to_string(path).unwrap();
    let mut per: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let (mut n, mut bad) = (0usize, 0usize);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let a = v(f[1]);
        let ok = match f[0] {
            "sum" => same(e::sum(&a), h(f[2])),
            "prod" => same(e::prod(&a), h(f[2])),
            "max" => same(e::max_coeff(&a), h(f[2])),
            "max_index" => { let w: Vec<&str> = f[2].split(' ').collect(); let (m, at) = e::max_coeff_index(&a); same(m, h(w[0])) && at == w[1].parse::<usize>().unwrap() }
            "dot" => same(e::dot(&a, &v(f[2])), h(f[3])),
            "exp" => { let mut d = vec![0.0; a.len()]; e::exp_assign(&a, &mut d); d.iter().zip(v(f[2])).all(|(x, y)| same(*x, y)) }
            "exp_sum" => same(e::exp_sum(&a), h(f[2])),
            "exp_shift_sum" => { let c = e::max_coeff(&a); let s: Vec<f64> = a.iter().map(|x| x - c).collect(); same(e::exp_sum(&s), h(f[2])) }
            "scores" => {
                let w = v(f[2]);
                let c = e::max_coeff(&a);
                let s: Vec<f64> = a.iter().map(|x| x - c).collect();
                let mut d = vec![0.0; a.len()]; e::exp_assign(&s, &mut d);
                let t = e::sum(&d);
                same(c, w[0]) && same(t, w[1]) && d.iter().zip(&w[2..]).all(|(x, y)| same(x / t, *y))
            }
            "row_sum" => same(e::sum_seq(a.len(), |i| a[i]), h(f[2])),
            "row_prod" | "row1_prod" | "diag_prod" => same(e::prod_seq(a.len(), |i| a[i]), h(f[2])),
            "row_dot" => { let b = v(f[2]); same(e::dot_seq(a.len(), |i| a[i], |i| b[i]), h(f[3])) }
            "row_sqnorm" => same(e::dot_seq(a.len(), |i| a[i], |i| a[i]), h(f[2])),
            other => panic!("kernel {other}"),
        };
        n += 1;
        let c = per.entry(f[0].to_string()).or_default(); c.0 += 1;
        if !ok { bad += 1; c.1 += 1; if c.1 <= 2 { eprintln!("differs: {}", &line[..line.len().min(400)]); } }
    }
    for (k, (a, b)) in &per { if *b > 0 { eprintln!("{k}: {b} of {a} differ"); } }
    assert!(n > 1000 && bad == 0, "{bad} of {n} results differ from Eigen");
}
