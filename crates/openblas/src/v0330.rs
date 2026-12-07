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

/// `sdot_haswell(a, row)` for every row of `rows` (rows of `a.len()` floats, one after the
/// other): `out[k]` for row k. The same operations in the same order as `sdot_haswell`, so the
/// same bits; on x86-64 with AVX2 and FMA the eight lanes of an accumulator are one register
/// and two rows are taken at a time, which is where the speed comes from.
pub fn sdot_haswell_rows(a: &[f32], rows: &[f32], out: &mut [f32]) {
    let n = a.len();
    assert!(n > 0 && rows.len() == n * out.len(), "sdot_haswell_rows: rows of the length of a, one result per row");
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the features were just detected; the slices have the lengths asserted above
            unsafe { rows_avx2(a, rows, out) };
            return;
        }
    }
    for (k, o) in out.iter_mut().enumerate() { *o = sdot_haswell(a, &rows[k * n..(k + 1) * n]); }
}

/// As `sdot_haswell_rows`, without vector instructions: the path of every other processor,
/// and what the vector path is tested against.
pub fn sdot_haswell_rows_plain(a: &[f32], rows: &[f32], out: &mut [f32]) {
    let n = a.len();
    assert!(n > 0 && rows.len() == n * out.len());
    for (k, o) in out.iter_mut().enumerate() { *o = sdot_haswell(a, &rows[k * n..(k + 1) * n]); }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows_avx2(a: &[f32], rows: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len();
    let n1 = n & !31;
    let pa = a.as_ptr();
    // the folding of the four accumulators of one row, as the kernel does it
    #[inline(always)]
    unsafe fn fold(acc: [__m256; 4]) -> f32 {
        let q0 = _mm_add_ps(_mm256_castps256_ps128(acc[0]), _mm256_extractf128_ps(acc[0], 1));
        let q1 = _mm_add_ps(_mm256_castps256_ps128(acc[1]), _mm256_extractf128_ps(acc[1], 1));
        let q2 = _mm_add_ps(_mm256_castps256_ps128(acc[2]), _mm256_extractf128_ps(acc[2], 1));
        let q3 = _mm_add_ps(_mm256_castps256_ps128(acc[3]), _mm256_extractf128_ps(acc[3], 1));
        let s = _mm_add_ps(_mm_add_ps(q0, q1), _mm_add_ps(q2, q3));
        let h = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(_mm_hadd_ps(h, h))
    }
    #[inline(always)]
    unsafe fn tail(a: &[f32], b: *const f32, n1: usize, mydot: f32) -> f32 {
        let mut dot = 0.0f64;
        for i in n1..a.len() { dot += (*b.add(i) * a[i]) as f64; }
        dot += mydot as f64;
        dot as f32
    }
    // two rows at a time: eight chains of fused multiply-adds that do not wait for each other
    let mut k = 0;
    while k + 1 < out.len() {
        let (p0, p1) = (rows.as_ptr().add(k * n), rows.as_ptr().add((k + 1) * n));
        let z = _mm256_setzero_ps();
        let (mut c0, mut c1, mut c2, mut c3, mut d0, mut d1, mut d2, mut d3) = (z, z, z, z, z, z, z, z);
        let mut i = 0;
        while i < n1 {
            let x0 = _mm256_loadu_ps(pa.add(i));
            let x1 = _mm256_loadu_ps(pa.add(i + 8));
            let x2 = _mm256_loadu_ps(pa.add(i + 16));
            let x3 = _mm256_loadu_ps(pa.add(i + 24));
            c0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0.add(i)), c0);
            d0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p1.add(i)), d0);
            c1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p0.add(i + 8)), c1);
            d1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1.add(i + 8)), d1);
            c2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(p0.add(i + 16)), c2);
            d2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(p1.add(i + 16)), d2);
            c3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(p0.add(i + 24)), c3);
            d3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(p1.add(i + 24)), d3);
            i += 32;
        }
        // the remaining elements of both rows, each in its own running sum in double
        let (mut t0, mut t1) = (0.0f64, 0.0f64);
        for i in n1..n {
            let x = *pa.add(i);
            t0 += (*p0.add(i) * x) as f64;
            t1 += (*p1.add(i) * x) as f64;
        }
        out[k] = (t0 + fold([c0, c1, c2, c3]) as f64) as f32;
        out[k + 1] = (t1 + fold([d0, d1, d2, d3]) as f64) as f32;
        k += 2;
    }
    if k < out.len() {
        let p0 = rows.as_ptr().add(k * n);
        let z = _mm256_setzero_ps();
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let mut i = 0;
        while i < n1 {
            c0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(p0.add(i)), c0);
            c1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(p0.add(i + 8)), c1);
            c2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(p0.add(i + 16)), c2);
            c3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(p0.add(i + 24)), c3);
            i += 32;
        }
        out[k] = tail(a, p0, n1, fold([c0, c1, c2, c3]));
    }
}

/// `arma_dot_f32_haswell(a, row)` for every row of `rows`.
pub fn arma_dot_f32_haswell_rows(a: &[f32], rows: &[f32], out: &mut [f32]) {
    let n = a.len();
    if n > 32 { sdot_haswell_rows(a, rows, out); }
    else { for (k, o) in out.iter_mut().enumerate() { *o = arma_dot_f32_haswell(a, &rows[k * n..(k + 1) * n]); } }
}

/// `sdot_haswell` of every row of `a` (`ni` rows of `n` floats) with every row of `b` (`nj`
/// rows): `out[i * nj + j]`. The same bits as `sdot_haswell`. With AVX2 and FMA the rows are
/// taken a stretch of 256 elements at a time, all pairs on one stretch before the next, with
/// the running sums of every pair kept in `scratch`: a few rows on each side then stay in the
/// first cache, which is what makes many dot products of long rows fast. Meant for small
/// `ni` and `nj` (8 by 8 for rows of a few thousand floats).
pub fn sdot_haswell_block(a: &[f32], ni: usize, b: &[f32], nj: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32]) {
    assert!(n > 0 && a.len() == ni * n && b.len() == nj * n && out.len() == ni * nj, "sdot_haswell_block: sizes");
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the features were just detected; the sizes were asserted above
            unsafe { block_avx2(a, ni, b, nj, n, scratch, out, 256) };
            return;
        }
    }
    sdot_haswell_block_plain(a, ni, b, nj, n, out);
}

/// As `sdot_haswell_block`, pair after pair without vector instructions.
pub fn sdot_haswell_block_plain(a: &[f32], ni: usize, b: &[f32], nj: usize, n: usize, out: &mut [f32]) {
    assert!(n > 0 && a.len() == ni * n && b.len() == nj * n && out.len() == ni * nj);
    for i in 0..ni { for j in 0..nj { out[i * nj + j] = sdot_haswell(&a[i * n..(i + 1) * n], &b[j * n..(j + 1) * n]); } }
}

/// `arma_dot_f32_haswell` of every row of `a` with every row of `b`.
pub fn arma_dot_f32_haswell_block(a: &[f32], ni: usize, b: &[f32], nj: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32]) {
    if n > 32 { sdot_haswell_block(a, ni, b, nj, n, scratch, out); }
    else { for i in 0..ni { for j in 0..nj { out[i * nj + j] = arma_dot_f32_haswell(&a[i * n..(i + 1) * n], &b[j * n..(j + 1) * n]); } } }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn block_avx2(a: &[f32], ni: usize, b: &[f32], nj: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32], stretch: usize) {
    use std::arch::x86_64::*;
    let n1 = n & !31;
    scratch.clear();
    scratch.resize(ni * nj * 32, 0.0);
    let sp = scratch.as_mut_ptr();
    let mut c = 0;
    while c < n1 {
        let len = stretch.min(n1 - c);
        for i in 0..ni {
            let pa = a.as_ptr().add(i * n + c);
            let mut j = 0;
            while j + 1 < nj {
                let (p0, p1) = (b.as_ptr().add(j * n + c), b.as_ptr().add((j + 1) * n + c));
                let s = sp.add((i * nj + j) * 32);
                let (mut c0, mut c1, mut c2, mut c3) = (_mm256_loadu_ps(s), _mm256_loadu_ps(s.add(8)), _mm256_loadu_ps(s.add(16)), _mm256_loadu_ps(s.add(24)));
                let (mut d0, mut d1, mut d2, mut d3) = (_mm256_loadu_ps(s.add(32)), _mm256_loadu_ps(s.add(40)), _mm256_loadu_ps(s.add(48)), _mm256_loadu_ps(s.add(56)));
                let mut k = 0;
                while k < len {
                    let x0 = _mm256_loadu_ps(pa.add(k));
                    let x1 = _mm256_loadu_ps(pa.add(k + 8));
                    let x2 = _mm256_loadu_ps(pa.add(k + 16));
                    let x3 = _mm256_loadu_ps(pa.add(k + 24));
                    c0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0.add(k)), c0);
                    d0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p1.add(k)), d0);
                    c1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p0.add(k + 8)), c1);
                    d1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1.add(k + 8)), d1);
                    c2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(p0.add(k + 16)), c2);
                    d2 = _mm256_fmadd_ps(x2, _mm256_loadu_ps(p1.add(k + 16)), d2);
                    c3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(p0.add(k + 24)), c3);
                    d3 = _mm256_fmadd_ps(x3, _mm256_loadu_ps(p1.add(k + 24)), d3);
                    k += 32;
                }
                _mm256_storeu_ps(s, c0); _mm256_storeu_ps(s.add(8), c1); _mm256_storeu_ps(s.add(16), c2); _mm256_storeu_ps(s.add(24), c3);
                _mm256_storeu_ps(s.add(32), d0); _mm256_storeu_ps(s.add(40), d1); _mm256_storeu_ps(s.add(48), d2); _mm256_storeu_ps(s.add(56), d3);
                j += 2;
            }
            if j < nj {
                let p0 = b.as_ptr().add(j * n + c);
                let s = sp.add((i * nj + j) * 32);
                let (mut c0, mut c1, mut c2, mut c3) = (_mm256_loadu_ps(s), _mm256_loadu_ps(s.add(8)), _mm256_loadu_ps(s.add(16)), _mm256_loadu_ps(s.add(24)));
                let mut k = 0;
                while k < len {
                    c0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k)), _mm256_loadu_ps(p0.add(k)), c0);
                    c1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k + 8)), _mm256_loadu_ps(p0.add(k + 8)), c1);
                    c2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k + 16)), _mm256_loadu_ps(p0.add(k + 16)), c2);
                    c3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(k + 24)), _mm256_loadu_ps(p0.add(k + 24)), c3);
                    k += 32;
                }
                _mm256_storeu_ps(s, c0); _mm256_storeu_ps(s.add(8), c1); _mm256_storeu_ps(s.add(16), c2); _mm256_storeu_ps(s.add(24), c3);
            }
        }
        c += len;
    }
    // the four sums of every pair folded as the kernel folds them, then the last elements
    for i in 0..ni {
        let ra = &a[i * n..(i + 1) * n];
        for j in 0..nj {
            let s = sp.add((i * nj + j) * 32);
            let q0 = _mm_add_ps(_mm_loadu_ps(s), _mm_loadu_ps(s.add(4)));
            let q1 = _mm_add_ps(_mm_loadu_ps(s.add(8)), _mm_loadu_ps(s.add(12)));
            let q2 = _mm_add_ps(_mm_loadu_ps(s.add(16)), _mm_loadu_ps(s.add(20)));
            let q3 = _mm_add_ps(_mm_loadu_ps(s.add(24)), _mm_loadu_ps(s.add(28)));
            let t = _mm_add_ps(_mm_add_ps(q0, q1), _mm_add_ps(q2, q3));
            let h = _mm_hadd_ps(t, t);
            let mydot = _mm_cvtss_f32(_mm_hadd_ps(h, h));
            let pb = b.as_ptr().add(j * n);
            let mut dot = 0.0f64;
            for e in n1..n { dot += (*pb.add(e) * ra[e]) as f64; }
            dot += mydot as f64;
            out[i * nj + j] = dot as f32;
        }
    }
}

/// `sdot_haswell_block` with a chosen length of the stretches (a multiple of 32), for
/// measurements; without AVX2 and FMA the plain path.
#[doc(hidden)]
pub fn sdot_haswell_block_stretch(a: &[f32], ni: usize, b: &[f32], nj: usize, n: usize, scratch: &mut Vec<f32>, out: &mut [f32], stretch: usize) {
    assert!(n > 0 && a.len() == ni * n && b.len() == nj * n && out.len() == ni * nj && stretch >= 32 && stretch % 32 == 0);
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 32 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the features were just detected; the sizes were asserted above
            unsafe { block_avx2(a, ni, b, nj, n, scratch, out, stretch) };
            return;
        }
    }
    sdot_haswell_block_plain(a, ni, b, nj, n, out);
}
