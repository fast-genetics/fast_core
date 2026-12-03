// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The port against GCTA's own DCDFLIB (`tests/pchisq1_fixture.tsv`, made by
//! validation/dcdflib/make_key.sh): every bit of every result, NaNs included.
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn as_gcta_calls_dcdflib() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/pchisq1_fixture.tsv")).unwrap();
    let (mut n, mut bad) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let got = fast_dcdflib::pchisq1(h(f[0]));
        n += 1;
        if got.to_bits() != h(f[1]).to_bits() {
            bad += 1;
            if bad <= 10 { eprintln!("{line}: port {:016x}", got.to_bits()); }
        }
    }
    assert_eq!(n, 24826);
    assert_eq!(bad, 0, "{bad} of {n} results differ");
}

#[test]
fn usual_values() {
    use fast_dcdflib::pchisq1;
    assert_eq!(pchisq1(0.0), 1.0);
    assert_eq!(pchisq1(-1.0), -9.0);
    assert!((pchisq1(3.841458820694124) - 0.05).abs() < 1e-12);
    assert_eq!(pchisq1(1500.0), 0.0);
    assert!(pchisq1(1400.0) > 0.0);
    assert!(pchisq1(f64::NAN).is_nan());
}
