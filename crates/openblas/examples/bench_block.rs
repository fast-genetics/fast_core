// SPDX-License-Identifier: GPL-3.0-or-later
//! Time per dot product of rows of 2000 floats, for the ways of going through many pairs.
use fast_openblas::v0330::*;
use std::time::Instant;
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(2000);
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / 8388608.0 - 1.0) * 1.7 };
    let mut m = AlignedRows::zeros(48, n);
    for i in 0..48 { for v in m.row_mut(i) { *v = r(); } }
    let (a, b, st) = (m.rows(0, 24), m.rows(24, 48), m.stride);
    let reps = 400;
    let mut sink = 0f32;
    let mut out = vec![0f32; 24];
    let t = Instant::now();
    for _ in 0..reps { for i in 0..24 { let x = m.row(i); for j in 24..48 { out[j - 24] = sdot_haswell(x, m.row(j)); } sink += out[3]; } }
    println!("one pair after the other, plain   {:7.1} ns per pair", t.elapsed().as_nanos() as f64 / (reps * 576) as f64);
    let mut scratch = Vec::new();
    for &(ni, nj) in &[(1usize, 3usize), (2, 3), (4, 3), (4, 6), (6, 6), (8, 6), (4, 9), (8, 9), (8, 12), (24, 24)] {
        for &stretch in &[256usize, 512, 1024, 4096] {
            let mut out = vec![0f32; ni * nj];
            let t = Instant::now();
            let mut pairs = 0usize;
            for _ in 0..reps {
                for i in (0..24).step_by(ni) { for j in (0..24).step_by(nj) {
                    if i + ni > 24 || j + nj > 24 { continue; }
                    sdot_haswell_block_stretch(&a[i * st..], ni, &b[j * st..], nj, n, st, &mut scratch, &mut out, stretch);
                    sink += out[0]; pairs += ni * nj;
                } }
            }
            println!("block {ni:2} x {nj:2}, stretch {stretch:4} {:7.1} ns per pair", t.elapsed().as_nanos() as f64 / pairs as f64);
        }
    }
    eprintln!("{sink}");
}
