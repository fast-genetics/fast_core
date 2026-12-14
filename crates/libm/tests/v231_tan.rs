// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `v231::tan` and `v231::atan2` against glibc 2.31 itself, every bit: tests/v231_tan_fixture.tsv,
//! made by validation/libm/gen_v231_tan.c in the image of SAIGE 1.5.3. The lines "cct" are the
//! terms of the Cauchy combination of p-values, tan((0.5 - p) pi), and "cdf" is atan2(1, x),
//! as Boost's Cauchy distribution calls it. `FAST_LIBM_TAN_KEY=<file>` reads a larger key made
//! by the same program.
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn glibc_2_31_tan_atan2() {
    let path = std::env::var("FAST_LIBM_TAN_KEY").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/v231_tan_fixture.tsv").to_string());
    let text = std::fs::read_to_string(&path).unwrap();
    let mut count: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let start = std::time::Instant::now();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "tan" => (fast_libm::v231::tan(h(f[1])), h(f[2])),
            "cct" => {
                // the argument as the caller computes it, then the tangent
                let a = (0.5 - h(f[1])) * std::f64::consts::PI;
                assert_eq!(a.to_bits(), h(f[2]).to_bits(), "{line}");
                (fast_libm::v231::tan(a), h(f[3]))
            }
            "atan2" | "cdf" => (fast_libm::v231::atan2(h(f[1]), h(f[2])), h(f[3])),
            other => panic!("{other}"),
        };
        let c = count.entry(f[0].to_string()).or_default();
        c.0 += 1;
        // a NaN is a NaN: its sign and payload are the processor's
        if !(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())) {
            c.1 += 1;
            if c.1 < 8 { eprintln!("{line}: got {:016x}", got.to_bits()); }
        }
    }
    let mut bad = 0;
    for (name, (n, b)) in &count { eprintln!("{name}: {} of {n} identical", n - b); bad += b; }
    eprintln!("{:.1} microseconds a call", start.elapsed().as_secs_f64() * 1e6 / text.lines().count() as f64);
    assert!(count.len() == 4 && count["tan"].0 >= 400, "the key is not whole");
    assert_eq!(bad, 0, "{bad} results differ");
}
