// SPDX-License-Identifier: MIT
//! Time per dot product of rows of 2000 floats, for the ways of going through many pairs.
use fast_openblas::v0330::*;
use std::time::Instant;
fn main() {
    let n: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(2000);
    let rows = 48usize;
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut r = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / 8388608.0 - 1.0) * 1.7 };
    let m: Vec<f32> = (0..rows * n).map(|_| r()).collect();
    let (a, b) = m.split_at(24 * n);
    let reps = 40;
    let mut sink = 0f32;
    // one pair after the other
    let t = Instant::now();
    for _ in 0..reps { for i in 0..24 { for j in 0..24 { sink += sdot_haswell(&a[i * n..(i + 1) * n], &b[j * n..(j + 1) * n]); } } }
    println!("single, plain code      {:7.1} ns per pair", t.elapsed().as_nanos() as f64 / (reps * 576) as f64);
    let mut out = vec![0f32; 24];
    let t = Instant::now();
    for _ in 0..reps * 10 { for i in 0..24 { sdot_haswell_rows(&a[i * n..(i + 1) * n], b, &mut out); sink += out[3]; } }
    println!("rows, two at a time     {:7.1} ns per pair", t.elapsed().as_nanos() as f64 / (reps * 10 * 576) as f64);
    let mut scratch = Vec::new();
    for &(ni, nj) in &[(4usize, 4usize), (8, 8), (4, 8), (8, 24), (24, 24), (2, 2), (1, 2)] {
        for &st in &[64usize, 128, 256, 512, 1024, 4096] {
            let mut out = vec![0f32; ni * nj];
            let t = Instant::now();
            let mut pairs = 0usize;
            for _ in 0..reps * 10 {
                for i in (0..24).step_by(ni) { for j in (0..24).step_by(nj) {
                    if i + ni > 24 || j + nj > 24 { continue; }
                    sdot_haswell_block_stretch(&a[i * n..(i + ni) * n], ni, &b[j * n..(j + nj) * n], nj, n, &mut scratch, &mut out, st);
                    sink += out[0]; pairs += ni * nj;
                } }
            }
            println!("block {ni:2} x {nj:2}, stretch {st:4} {:7.1} ns per pair", t.elapsed().as_nanos() as f64 / pairs as f64);
        }
    }
    eprintln!("{sink}");
}
