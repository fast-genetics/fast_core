// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The functions of glibc 2.31 as a program linked to the shared library calls them on x86-64
//! with FMA (tests/v231_dyn_fixture.tsv, made by validation/libm/gen_v231_dyn.c in an image
//! with that C library): `v231::atan` and `v231::log1p`, `v231::expm1`, every bit, and `exp`,
//! `log`, `pow`, `sin`, `cos` and `lgamma` of the crate (glibc 2.39), which give the same bits there.
//! `FAST_LIBM_KEY=<file>` reads a larger key made by the same program.
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn glibc_2_31_shared() {
    let path = std::env::var("FAST_LIBM_KEY").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/v231_dyn_fixture.tsv").to_string());
    let text = std::fs::read_to_string(&path).unwrap();
    let mut count: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let mut second = (0usize, 0usize);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let x = h(f[1]);
        let (got, want) = match f[0] {
            "atan" => {
                let e = fast_libm::v231::atan_exact(x);
                second.0 += 1;
                if e.to_bits() != h(f[2]).to_bits() && !(e.is_nan() && h(f[2]).is_nan()) { second.1 += 1; }
                (fast_libm::v231::atan(x), h(f[2]))
            }
            "log1p" => (fast_libm::v231::log1p(x), h(f[2])),
            "expm1" => (fast_libm::v231::expm1(x), h(f[2])),
            "exp" => (fast_libm::exp(x), h(f[2])),
            "log" => (fast_libm::log(x), h(f[2])),
            "sin" => (fast_libm::sin(x), h(f[2])),
            "cos" => (fast_libm::cos(x), h(f[2])),
            "lgamma" => (fast_libm::lgamma(x), h(f[2])),
            "pow" => (fast_libm::pow(x, h(f[2])), h(f[3])),
            name => panic!("{name}"),
        };
        let c = count.entry(f[0].to_string()).or_default();
        c.0 += 1;
        let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
        if !same {
            c.1 += 1;
            if c.1 < 6 { eprintln!("{line}: got {:016x}", got.to_bits()); }
        }
    }
    let mut bad = 0;
    for (name, (n, b)) in &count { eprintln!("{name}: {} of {n} identical", n - b); bad += b; }
    eprintln!("atan, second stage alone: {} of {} identical", second.0 - second.1, second.0);
    assert!(count.len() == 9 && count["atan"].0 >= 1500, "the key is not whole");
    assert_eq!(bad + second.1, 0, "{bad} results differ");
}
