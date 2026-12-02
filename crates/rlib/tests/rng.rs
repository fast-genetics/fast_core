// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The random numbers against R 4.3.3, bit for bit. The fixtures `fixtures/rng_*.tsv` are made
//! by `fixtures/make_rng_fixtures.R`; each line is a seed, a name for what was drawn after
//! `set.seed(seed)`, and the values (doubles as their 64 bits in hexadecimal, integers in
//! decimal). Set MR_RLIB_FIXTURES to a directory to run a longer set made by the same script.

use fast_base::is_na;
use fast_rlib::rng::Rng;
use std::path::PathBuf;

fn lines(file: &str) -> Vec<(i32, String, Vec<String>)> {
    let dir = match std::env::var("MR_RLIB_FIXTURES") {
        Ok(d) => PathBuf::from(d),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
    };
    let path = dir.join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines().map(|l| {
        let mut c = l.split('\t');
        let seed: i32 = c.next().unwrap().parse().unwrap();
        let what = c.next().unwrap().to_string();
        (seed, what, c.map(String::from).collect())
    }).collect()
}
fn bits(cells: &[String]) -> Vec<f64> { cells.iter().map(|s| f64::from_bits(u64::from_str_radix(s, 16).unwrap())).collect() }
fn ints(cells: &[String]) -> Vec<f64> { cells.iter().map(|s| s.parse::<f64>().unwrap()).collect() }

/// The number of values that differ (a NaN equals a NaN of the same kind, NA or not).
fn differ(expected: &[f64], got: &[f64]) -> usize {
    if expected.len() != got.len() { return expected.len().max(got.len()); }
    expected.iter().zip(got).filter(|(e, g)| {
        if e.is_nan() { !(g.is_nan() && is_na(**e) == is_na(**g)) } else { e.to_bits() != g.to_bits() }
    }).count()
}

fn report(name: &str, n: usize, bad: usize) {
    eprintln!("{name}: {} values identical, {bad} different", n - bad);
    assert!(n > 0);
    assert_eq!(bad, 0, "{name}: {bad} of {n} values differ from R");
}

#[test]
fn runif() {
    let (mut n, mut bad) = (0, 0);
    for (seed, what, cells) in lines("rng_unif.tsv") {
        assert_eq!(what, "runif");
        let exp = bits(&cells);
        let mut rng = Rng::set_seed(seed);
        let got = rng.runif(exp.len(), &[0.], &[1.]);
        n += exp.len();
        bad += differ(&exp, &got);
    }
    report("runif", n, bad);
}

#[test]
fn rnorm_and_mixed() {
    let (mut n, mut bad) = (0, 0);
    for (seed, what, cells) in lines("rng_norm.tsv") {
        let exp = bits(&cells);
        let mut rng = Rng::set_seed(seed);
        let got: Vec<f64> = match what.as_str() {
            "rnorm" => rng.rnorm(exp.len(), &[0.], &[1.]),
            "mixed" => {
                let mut v = rng.rnorm(5, &[0.], &[1.]);
                v.extend(rng.sample(&[20.], None, false).unwrap());
                v.extend(rng.runif(3, &[0.], &[1.]));
                v.extend(rng.rnorm(4, &[1., -2.], &[0.5, 0., 3.]));
                v.extend(rng.sample(&[7.], Some(3), false).unwrap());
                v.extend(rng.runif(4, &[0., 2., 5., 5.], &[1., 2., 9., 9.]));
                v.extend(rng.sample(&[3.], Some(10), true).unwrap());
                v.extend(rng.rnorm(3, &[10., f64::INFINITY, -1.], &[2.]));
                v.extend(rng.runif(2, &[0.], &[1.]));
                v
            }
            "boot" => {
                let each = |v: &[f64]| -> Vec<f64> { v.iter().flat_map(|&x| std::iter::repeat(x).take(50)).collect() };
                rng.rnorm(300, &each(&[0.1, -0.2, 0.05, 0., 3., -1e-3]), &each(&[0.01, 0.02, 0.5, 1., 0., 1e-4]))
            }
            "invalid" => {
                let mut v = rng.rnorm(3, &[0., fast_base::NA_REAL, 1.], &[1., 1., -1.]);
                v.extend(rng.runif(3, &[0., 1., 0.], &[1., 0., f64::INFINITY]));
                v.extend(rng.runif(1, &[0.], &[1.]));
                v
            }
            o => panic!("unknown line {o}"),
        };
        n += exp.len();
        let d = differ(&exp, &got);
        if d > 0 { eprintln!("seed {seed} {what}: {d} of {} differ", exp.len()); }
        bad += d;
    }
    report("rnorm and mixed sequences", n, bad);
}

#[test]
fn sample() {
    let (mut n, mut bad) = (0, 0);
    for (seed, what, cells) in lines("rng_sample.tsv") {
        let mut rng = Rng::set_seed(seed);
        let (exp, got) = match what.as_str() {
            "sample(10)" => (ints(&cells), rng.sample(&[10.], None, false)),
            "sample(1000)" => (ints(&cells), rng.sample(&[1000.], None, false)),
            "sample(5,50,TRUE)" => (ints(&cells), rng.sample(&[5.], Some(50), true)),
            "sample(2^31-1,5)" => (ints(&cells), rng.sample(&[2147483647.], Some(5), false)),
            "sample(100,7)" => (ints(&cells), rng.sample(&[100.], Some(7), false)),
            "sample(1,1)" => (ints(&cells), rng.sample(&[1.], Some(1), false)),
            "sample(2e7,2000)" => (ints(&cells), rng.sample(&[2e7], Some(2000), false)),
            "sample(2e7,2000,TRUE)" => (ints(&cells), rng.sample(&[2e7], Some(2000), true)),
            "sample(4e15,6)" => (ints(&cells), rng.sample(&[4e15], Some(6), false)),
            "sample(2^40,6,TRUE)" => (ints(&cells), rng.sample_int(1099511627776., 6, true)),
            "sample(c(2.5,7,11,13))" => (bits(&cells), rng.sample(&[2.5, 7., 11., 13.], None, false)),
            "sample(c(7))" => (bits(&cells), rng.sample(&[7.], None, false)),
            "sample(c(0.5))" => (bits(&cells), rng.sample(&[0.5], None, false)),
            "sample(6.7)" => (ints(&cells), rng.sample(&[6.7], None, false)),
            o => panic!("unknown line {o}"),
        };
        let got = got.unwrap();
        n += exp.len();
        let d = differ(&exp, &got);
        if d > 0 { eprintln!("seed {seed} {what}: {d} of {} differ", exp.len()); }
        bad += d;
    }
    report("sample", n, bad);
}

#[test]
fn sample_errors() {
    let mut rng = Rng::set_seed(1);
    assert_eq!(rng.sample_int(5., 6, false).unwrap_err(), "cannot take a sample larger than the population when 'replace = FALSE'");
    assert_eq!(rng.sample_int(0., 1, true).unwrap_err(), "invalid first argument");
    assert_eq!(rng.sample_int(f64::NAN, 1, true).unwrap_err(), "invalid first argument");
    assert_eq!(rng.sample_int(0., 0, false).unwrap(), Vec::<f64>::new());
}

/// `.Random.seed` as R 4.3.3 writes and reads it (fixtures/rng_state.tsv, made by
/// fixtures/make_rng_state_fixtures.R): the state read from R, the 30 draws that follow and the
/// state after them; among the states, positions 0, below 0 and 625 (R reseeds) and beyond.
#[test]
fn random_seed_in_and_out() {
    let ls = lines("rng_state.tsv");
    let mut cases = 0;
    for c in ls.chunks(3) {
        let ins: Vec<i32> = c[0].2.iter().map(|v| if v == "NA" { i32::MIN } else { v.parse().unwrap() }).collect();
        let mut rng = Rng::from_random_seed(&ins).unwrap_or_else(|e| panic!("case {}: {e}", c[0].0));
        let draws: Vec<f64> = (0..30).map(|_| rng.unif_rand()).collect();
        assert_eq!(differ(&bits(&c[1].2), &draws), 0, "case {}: draws", c[0].0);
        let out: Vec<i32> = c[2].2.iter().map(|v| if v == "NA" { i32::MIN } else { v.parse().unwrap() }).collect();
        assert_eq!(rng.random_seed(), out, "case {}: .Random.seed after the draws", c[0].0);
        cases += 1;
    }
    assert_eq!(cases, 24);
    // set.seed writes the state that R writes
    let s1: Vec<i32> = ls[0].2.iter().map(|v| v.parse().unwrap()).collect();
    assert_eq!(Rng::set_seed(1).random_seed(), s1);
    // what R answers by seeding from the clock, and other generators
    let mut bad = s1.clone();
    bad[0] = 10402;
    assert!(Rng::from_random_seed(&bad).is_err());
    assert!(Rng::from_random_seed(&s1[..1]).is_err());
    assert!(Rng::from_random_seed(&s1[..300]).is_err());
    let mut neg = s1.clone();
    neg[1] = -3;
    assert!(Rng::from_random_seed(&neg).is_err());
    let zero: Vec<i32> = [10403, 624].into_iter().chain(std::iter::repeat(0).take(624)).collect();
    assert!(Rng::from_random_seed(&zero).is_err());
}
