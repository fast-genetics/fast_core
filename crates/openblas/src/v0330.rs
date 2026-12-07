// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! OpenBLAS 0.3.30, single precision.
//!
//! `sdot` follows kernel/x86_64/sdot.c with the microkernel sdot_microk_haswell-2.c (the
//! targets HASWELL and ZEN): the first n & -32 elements go through four accumulators of
//! eight floats each, with fused multiply-adds; the accumulators are folded (upper half onto
//! lower half, then 0+1, 2+3, their sum, and two horizontal adds); the remaining elements are
//! added in double, each product rounded to float first; the two parts are added in double
//! and the result is rounded to float.

/// `sdot(n, x, 1, y, 1)` with the Haswell kernel.
pub fn sdot_haswell(x: &[f32], y: &[f32]) -> f32 {
    let n = x.len().min(y.len());
    if n == 0 { return 0.0; }
    let n1 = n & !31;
    let mut mydot = 0.0f32;
    if n1 > 0 {
        let mut acc = [[0.0f32; 8]; 4];
        let mut i = 0;
        while i < n1 {
            for (a, lanes) in acc.iter_mut().enumerate() {
                let o = i + 8 * a;
                for (l, v) in lanes.iter_mut().enumerate() { *v = x[o + l].mul_add(y[o + l], *v); }
            }
            i += 32;
        }
        // vextractf128 and vaddps: the upper four lanes onto the lower four
        let mut q = [[0.0f32; 4]; 4];
        for a in 0..4 { for l in 0..4 { q[a][l] = acc[a][l] + acc[a][l + 4]; } }
        let mut s = [0.0f32; 4];
        for l in 0..4 { s[l] = (q[0][l] + q[1][l]) + (q[2][l] + q[3][l]); }
        // vhaddps twice
        mydot = (s[0] + s[1]) + (s[2] + s[3]);
    }
    let mut dot = 0.0f64;
    for i in n1..n { dot += (y[i] * x[i]) as f64; }
    dot += mydot as f64;
    dot as f32
}

/// `arma::dot(a, b)` of two columns of floats as Armadillo (RcppArmadillo 15.0) computes it
/// when it is linked to OpenBLAS: its own loop with two accumulators up to 32 elements, and
/// `sdot` above that.
pub fn arma_dot_f32_haswell(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n > 32 { return sdot_haswell(&a[..n], &b[..n]); }
    let (mut v1, mut v2) = (0.0f32, 0.0f32);
    let mut i = 0;
    while i + 1 < n {
        v1 += a[i] * b[i];
        v2 += a[i + 1] * b[i + 1];
        i += 2;
    }
    if i < n { v1 += a[i] * b[i]; }
    v1 + v2
}
