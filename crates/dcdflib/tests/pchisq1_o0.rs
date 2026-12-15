// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `fast_dcdflib::o0` against PWCoCo 1.1.1's own DCDFLIB built as PWCoCo builds it, without
//! optimisation (`tests/pchisq1_o0_fixture.tsv`, made by validation/dcdflib/make_key_o0.sh):
//! every bit of every result. The arguments are those of `pchisq1_fixture.tsv`; the two keys
//! differ on one line, and so do the two functions.
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn as_pwcoco_calls_dcdflib() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/pchisq1_o0_fixture.tsv")).unwrap();
    let (mut n, mut bad, mut other) = (0, 0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let got = fast_dcdflib::o0::pchisq1(h(f[0]));
        n += 1;
        if got.to_bits() != h(f[1]).to_bits() {
            bad += 1;
            if bad <= 10 { eprintln!("{line}: port {:016x}", got.to_bits()); }
        }
        if fast_dcdflib::pchisq1(h(f[0])).to_bits() != got.to_bits() { other += 1; }
    }
    assert_eq!(n, 24826);
    assert_eq!(bad, 0, "{bad} of {n} results differ");
    assert_eq!(other, 1, "the -O3 and the -O0 build differ on one argument of the key");
}
