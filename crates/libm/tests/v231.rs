// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! fast_libm::v231 against glibc 2.31 as a static executable holds it (tests/v231_fixture.tsv,
//! made by validation/libm/gen_v231.c): every bit of every result. Where both the result and
//! the port's are NaN, the sign is compared on x86-64 only (elsewhere an invalid operation
//! makes a NaN of the other sign).
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn log1p_and_hypot_as_glibc_2_31() {
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/v231_fixture.tsv")).unwrap();
    let (mut n, mut bad) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "log1p" => (fast_libm::v231::log1p(h(f[1])), h(f[2])),
            "hypot" => (fast_libm::v231::hypot(h(f[1]), h(f[2])), h(f[3])),
            name => panic!("{name}"),
        };
        n += 1;
        let same = got.to_bits() == want.to_bits() || (!cfg!(target_arch = "x86_64") && got.is_nan() && want.is_nan());
        if !same {
            bad += 1;
            if bad < 10 { eprintln!("{line}: got {:016x}", got.to_bits()); }
        }
    }
    assert!(n > 16000, "{n} lines");
    assert_eq!(bad, 0, "{bad} of {n} differ");
}
