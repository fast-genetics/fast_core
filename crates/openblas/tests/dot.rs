// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `arma::dot` of float columns against RcppArmadillo 15.0.2.2 with OpenBLAS 0.3.30 and its
//! Haswell kernel (tests/fixtures/arma_dot_haswell.tsv, made by validation/openblas/sdot_fixture.R
//! in the image of SAIGE 1.5.1), every bit.
use fast_openblas::v0330::arma_dot_f32_haswell;

fn floats(s: &str) -> Vec<f32> { s.split_whitespace().map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap())).collect() }

#[test]
fn arma_dot_as_openblas_haswell() {
    let text = include_str!("fixtures/arma_dot_haswell.tsv");
    let (mut n, mut bad) = (0, 0);
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split('\t').collect();
        let (x, y, want) = (floats(f[1]), floats(f[2]), floats(f[3])[0]);
        assert_eq!(x.len(), f[0].parse::<usize>().unwrap());
        let got = arma_dot_f32_haswell(&x, &y);
        n += 1;
        if got.to_bits() != want.to_bits() { bad += 1; if bad < 8 { eprintln!("n = {}: {got:e} ({:#x}), the library gives {want:e} ({:#x})", x.len(), got.to_bits(), want.to_bits()); } }
    }
    assert!(n > 300 && bad == 0, "{bad} of {n} differ");
}

/// The vector path and the plain path of `sdot_haswell_rows` give the same bits.
#[test]
fn rows_are_the_single_dot() {
    use fast_openblas::v0330::{sdot_haswell, sdot_haswell_rows, sdot_haswell_rows_plain};
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / 8388608.0 - 1.0) * 3.7 };
    for &n in &[1usize, 5, 31, 32, 33, 64, 100, 1984, 2000, 2001] {
        for &k in &[1usize, 2, 3, 7, 8] {
            let a: Vec<f32> = (0..n).map(|_| r()).collect();
            let rows: Vec<f32> = (0..n * k).map(|_| r()).collect();
            let (mut fast, mut plain) = (vec![0f32; k], vec![0f32; k]);
            sdot_haswell_rows(&a, &rows, &mut fast);
            sdot_haswell_rows_plain(&a, &rows, &mut plain);
            for i in 0..k {
                assert_eq!(fast[i].to_bits(), plain[i].to_bits(), "n {n}, row {i} of {k}");
                assert_eq!(plain[i].to_bits(), sdot_haswell(&a, &rows[i * n..(i + 1) * n]).to_bits());
            }
        }
    }
}
