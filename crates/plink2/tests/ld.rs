// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The LD matrix and the --maf filter against plink2 2.0.0-b.1.4 (`tests/fixtures`, made by
//! validation/plink2/make_key.sh): the variants kept, and every byte of every matrix, at
//! every level of vector instructions the processor has.
mod common;

const PANELS: [&str; 11] = [
    "n3_m40_miss0", "n3_m60_miss0.4", "n5_m60_miss0.02", "n63_m80_miss0", "n64_m80_miss0.01", "n65_m120_miss0.05",
    "n127_m100_miss0.3", "n503_m120_miss0", "n1000_m100_miss0.004", "n4099_m60_miss0.3", "nonfounders",
];

#[test]
fn as_plink2() {
    let (mut n, mut bad) = (0, Vec::new());
    for p in PANELS {
        let (k, b) = common::compare(&format!("{}/tests/fixtures/{p}", env!("CARGO_MANIFEST_DIR")));
        n += k; bad.extend(b);
    }
    assert_eq!(n, 88);
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// The key reaches what it is meant to reach: an undefined row, the route for variants with
/// very many missing calls, and samples left out for not being founders.
#[test]
fn the_key_reaches_every_route() {
    let dir = format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"));
    let nan = std::fs::read(format!("{dir}/n3_m60_miss0.4.maf0.bin")).unwrap();
    assert!(nan.chunks(4).any(|c| f32::from_le_bytes(c.try_into().unwrap()).is_nan()));
    let (heavy, _) = common::load(&format!("{dir}/n4099_m60_miss0.3"));
    assert!(heavy.n_miss.iter().all(|&m| m >= 1024));
    let (light, _) = common::load(&format!("{dir}/n1000_m100_miss0.004"));
    assert!(light.n_miss.iter().any(|&m| m > 0 && m < 1024));
    let (nf, _) = common::load(&format!("{dir}/nonfounders"));
    assert!(nf.n_samples < 1000 && nf.n_samples > 600);
    assert!(fast_plink2::Genotypes::new(vec![0xff; 4], 2, 5).ld_matrix(&[]).is_empty());
}
