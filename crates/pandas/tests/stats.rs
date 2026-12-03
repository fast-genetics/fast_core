// fast_pandas::stats against the pinned pandas: every bit (tests/fixtures/stats_gen.py).
mod common;
use common::*;
use fast_pandas::stats::{self, Layout};

fn check(what: &str, case: &str, got: &[f64], want: &[f64], bad: &mut Vec<String>) {
    if got.len() != want.len() {
        bad.push(format!("{what} {case}: {} values against {}", got.len(), want.len()));
    } else if let Some(i) = got.iter().zip(want).position(|(a, b)| !same(*a, *b)) {
        bad.push(format!("{what} {case}: first difference at {i}: {:e} against {:e}", got[i], want[i]));
    }
}

fn ints(s: &str) -> Vec<i64> { s.split_whitespace().map(|v| v.parse().unwrap()).collect() }

fn columns(a: &[f64], n: usize, k: usize) -> Vec<Vec<f64>> { (0..k).map(|j| (0..n).map(|i| a[i * k + j]).collect()).collect() }

#[test]
fn statistics() {
    let (mut counts, mut bad) = (std::collections::BTreeMap::<String, usize>::new(), Vec::new());
    for line in fixture("stats_key.tsv").lines() {
        let f: Vec<&str> = line.split('\t').collect();
        *counts.entry(f[0].to_string()).or_default() += 1;
        match f[0] {
            "ser" => {
                let case = format!("{} n={}", f[1], f[2]);
                let x = unhex_list(f[3]);
                let w: Vec<&str> = f[4].split_whitespace().collect();
                let want: Vec<f64> = w[..7].iter().map(|s| unhex(s)).collect();
                let got = [stats::sum(&x), stats::mean(&x), stats::var(&x), stats::std(&x), stats::min(&x), stats::max(&x), stats::median(&x)];
                for (k, name) in ["sum", "mean", "var", "std", "min", "max", "median"].iter().enumerate() {
                    check(name, &case, &got[k..k + 1], &want[k..k + 1], &mut bad);
                }
                if stats::count(&x).to_string() != w[7] { bad.push(format!("count {case}")); }
                for qv in f[5].split_whitespace() {
                    let (q, v) = qv.split_once(':').unwrap();
                    check(&format!("quantile({q})"), &case, &[stats::quantile(&x, q.parse().unwrap())], &[unhex(v)], &mut bad);
                }
                check("describe", &case, &stats::describe(&x), &unhex_list(f[6]), &mut bad);
            }
            "iser" => {
                let case = format!("int {} n={}", f[1], f[2]);
                let x = ints(f[3]);
                let w: Vec<&str> = f[4].split_whitespace().collect();
                if stats::sum_int(&x).to_string() != w[0] { bad.push(format!("sum {case}")); }
                let want: Vec<f64> = w[1..].iter().map(|s| unhex(s)).collect();
                let mn = *x.iter().min().unwrap() as f64;
                let mx = *x.iter().max().unwrap() as f64;
                check("mean var std min max median", &case, &[stats::mean_int(&x), stats::var_int(&x), stats::std_int(&x), mn, mx, stats::median_int(&x)], &want, &mut bad);
                check("quantile(0.9)", &case, &[stats::quantile_int(&x, 0.9)], &[unhex(f[5])], &mut bad);
                check("describe", &case, &stats::describe_int(&x), &unhex_list(f[6]), &mut bad);
            }
            "frame" => {
                let (n, k): (usize, usize) = (f[3].parse().unwrap(), f[4].parse().unwrap());
                let case = format!("{} {} {n}x{k}", f[1], f[2]);
                let cols = columns(&unhex_list(f[5]), n, k);
                let layout = if f[2] == "rows" { Layout::Rows } else { Layout::Columns };
                if f[2] != "concat" {
                    check("sum(axis=0)", &case, &stats::frame_sum_axis0(&cols, layout), &unhex_list(f[6]), &mut bad);
                    check("sum(axis=1)", &case, &stats::frame_sum_axis1(&cols, layout), &unhex_list(f[7]), &mut bad);
                }
                check("var()", &case, &stats::frame_var(&cols), &unhex_list(f[8]), &mut bad);
                if f[9] != "-" { check("corr()", &case, &stats::corr(&cols), &unhex_list(f[9]), &mut bad); }
            }
            "iframe" => {
                let (n, k): (usize, usize) = (f[1].parse().unwrap(), f[2].parse().unwrap());
                let case = format!("int frame {n}x{k}");
                let a = ints(f[3]);
                let cols: Vec<Vec<i64>> = (0..k).map(|j| (0..n).map(|i| a[i * k + j]).collect()).collect();
                if stats::frame_sum_int_axis0(&cols) != ints(f[4]) { bad.push(format!("sum(axis=0) {case}")); }
                let rs = stats::frame_sum_int_axis1(&cols);
                if rs != ints(f[5]) { bad.push(format!("sum(axis=1) {case}")); }
                check("sum(axis=1).describe()", &case, &stats::describe_int(&rs), &unhex_list(f[6]), &mut bad);
            }
            "sort" => {
                let case = format!("{} n={}", f[1], f[2]);
                let x = unhex_list(f[3]);
                let want: Vec<usize> = f[4].split_whitespace().map(|v| v.parse().unwrap()).collect();
                let got = stats::sort_order(&x);
                if got != want {
                    let i = got.iter().zip(&want).position(|(a, b)| a != b);
                    bad.push(format!("sort_values {case}: first difference at {i:?}"));
                }
            }
            other => panic!("unknown case {other}"),
        }
    }
    eprintln!("cases: {counts:?}");
    if !bad.is_empty() {
        for b in bad.iter().take(60) { eprintln!("{b}"); }
        panic!("{} differences", bad.len());
    }
}
