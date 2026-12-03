// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The port against glibc 2.39 on x86-64 with FMA (`tests/libm_fixture.tsv`, made by
//! validation/libm/gen.c): every bit of every result, NaNs included (their sign and payload
//! are those of x86-64, so R's NA stays NA). Holds on every platform: nothing of the
//! platform's own C library is used.
fn h(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).unwrap()) }

#[test]
fn as_glibc_on_x86_64_with_fma() { check(false); }

/// The portable path, which a processor without FMA runs (on one with FMA, the public
/// functions take the copy built with the instruction).
#[test]
fn portable_path_as_glibc() { check(true); }

fn check(portable: bool) {
    let path = std::env::var("LIBM_FIXTURE").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/libm_fixture.tsv").to_string());
    let text = std::fs::read_to_string(path).unwrap();
    let (mut n, mut bad) = (0, 0);
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let (got, want) = match f[0] {
            "pow" => (if portable { fast_libm::portable::pow(h(f[1]), h(f[2])) } else { fast_libm::pow(h(f[1]), h(f[2])) }, h(f[3])),
            name => {
                let x = h(f[1]);
                use fast_libm::portable as p;
                let got = match (name, portable) {
                    ("exp", false) => fast_libm::exp(x), ("log", false) => fast_libm::log(x), ("log2", false) => fast_libm::log2(x), ("log10", false) => fast_libm::log10(x),
                    ("log1p", false) => fast_libm::log1p(x), ("expm1", false) => fast_libm::expm1(x), ("sin", false) => fast_libm::sin(x),
                    ("cos", false) => fast_libm::cos(x), ("acos", false) => fast_libm::acos(x), ("lgamma", false) => fast_libm::lgamma(x),
                    ("exp", true) => p::exp(x), ("log", true) => p::log(x), ("log2", true) => p::log2(x), ("log10", true) => p::log10(x),
                    ("log1p", true) => p::log1p(x), ("expm1", true) => p::expm1(x), ("sin", true) => p::sin(x),
                    ("cos", true) => p::cos(x), ("acos", true) => p::acos(x), ("lgamma", true) => p::lgamma(x), _ => panic!("{name}"),
                };
                (got, h(f[2]))
            }
        };
        n += 1;
        if got.to_bits() != want.to_bits() {
            bad += 1;
            if bad <= 10 { eprintln!("{line}: port {:016x}", got.to_bits()); }
        }
    }
    assert_eq!(n, 44609);
    assert_eq!(bad, 0, "{bad} of {n} results differ");
}
