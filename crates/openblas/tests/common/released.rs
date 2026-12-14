// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The forms of release 0.23.0 of the kernels that 0.24.0 rewrote (`dgemm` and `dgemv`
//! without transposition of v0334, which v039 shares; `dgemv` with transposition, `dsymv_lower`
//! and the `gemm` kernel of v039), word for word: the old form timed by `examples/bench_v039.rs`, and the
//! reference of `tests/v039_fast.rs` for the `gemm` kernel (for the routines release 0.23.0
//! exports, the test runs that release itself).
#![allow(clippy::all, dead_code)]

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

fn row_blocks(m: usize, nbmax: usize) -> RowBlocks {
    let m3 = m & 3;
    RowBlocks { m1: (m & !3) as isize, m2: (m & (nbmax - 1)) - m3, nb: nbmax, nbmax, r0: 0, done: false }
}
struct RowBlocks { m1: isize, m2: usize, nb: usize, nbmax: usize, r0: usize, done: bool }
impl Iterator for RowBlocks {
    type Item = (usize, usize);
    #[inline(always)]
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.done { return None; }
        self.m1 -= self.nb as isize;
        if self.m1 < 0 {
            if self.m2 == 0 { self.done = true; return None; }
            self.nb = self.m2;
        }
        let out = (self.r0, self.nb);
        self.r0 += self.nb;
        if self.nb != self.nbmax { self.done = true; }
        Some(out)
    }
}
#[inline(always)]
fn beta_step<T: Copy + PartialEq + std::ops::MulAssign + From<f32>>(m: usize, n: usize, beta: T, c: &mut [T], ldc: usize) {
    if beta == T::from(1.0) { return; }
    for j in 0..n {
        let col = &mut c[j * ldc..j * ldc + m];
        if beta == T::from(0.0) { for v in col.iter_mut() { *v = T::from(0.0); } } else { for v in col.iter_mut() { *v *= beta; } }
    }
}
#[inline(always)]
pub fn dgemv_n(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let mb = m & !3;
    let n4 = n & !3;
    for i in 0..mb {
        let at = |j: usize| a[i + j * lda];
        let mut yi = y[i];
        let mut j = 0;
        while j < n4 {
            let t4 = fma(at(j + 2), x[j + 2], at(j) * x[j]);
            let t5 = fma(at(j + 3), x[j + 3], at(j + 1) * x[j + 1]);
            yi = fma(alpha, t5 + t4, yi);
            j += 4;
        }
        if n & 2 != 0 {
            let s = at(j + 1) * x[j + 1] + at(j) * x[j];
            yi = fma(alpha, s, yi);
            j += 2;
        }
        if n & 1 != 0 { yi += at(j) * (x[j] * alpha); }
        y[i] = yi;
    }
    dtail_n(m, n, alpha, a, lda, x, y);
}
#[inline(always)]
fn k_chunks(k: usize, q: usize, unroll: usize) -> KChunks { KChunks { k, q, unroll, ls: 0 } }

struct KChunks { k: usize, q: usize, unroll: usize, ls: usize }
impl Iterator for KChunks {
    type Item = (usize, usize);
    #[inline(always)]
    fn next(&mut self) -> Option<(usize, usize)> {
        if self.ls >= self.k { return None; }
        let (q, unroll) = (self.q, self.unroll);
        let mut min_l = self.k - self.ls;
        if min_l >= 2 * q { min_l = q; } else if min_l > q { min_l = ((min_l / 2 + unroll - 1) / unroll) * unroll; }
        let out = (self.ls, min_l);
        self.ls += min_l;
        Some(out)
    }
}
#[inline(always)]
pub fn dgemm(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 { return; }
    beta_step(m, n, beta, c, ldc);
    if k == 0 || alpha == 0.0 { return; }
    let (ta, tb) = (transa != b'N', transb != b'N');
    let m4 = m & !3;
    for (ls, min_l) in k_chunks(k, 256, 4) {
        let mut bcol = vec![0.0f64; min_l];
        let mut arow = vec![0.0f64; min_l];
        let l8 = min_l & !7;
        for j in 0..n {
            for l in 0..min_l { bcol[l] = if tb { b[j + (ls + l) * ldb] } else { b[ls + l + j * ldb] }; }
            let last_odd = n & 1 == 1 && j == n - 1;
            for i in 0..m {
                for l in 0..min_l { arow[l] = if ta { a[ls + l + i * lda] } else { a[i + (ls + l) * lda] }; }
                let total = if last_odd && i < m4 {
                    let mut acc = [0.0f64; 4];
                    for l in 0..l8 { acc[l & 3] = fma(arow[l], bcol[l], acc[l & 3]); }
                    for l in l8..min_l { acc[0] = fma(arow[l], bcol[l], acc[0]); }
                    (acc[0] + acc[1]) + (acc[2] + acc[3])
                } else {
                    let mut acc = 0.0f64;
                    for l in 0..min_l { acc = fma(arow[l], bcol[l], acc); }
                    acc
                };
                c[i + j * ldc] += alpha * total;
            }
        }
    }
}

/// The last `m & 3` rows of `y += alpha * A x` (unchanged; here for the whole old routine).
#[inline(always)]
fn dtail_n(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let m3 = m & 3;
    if m3 == 0 { return; }
    let r0 = m - m3;
    let at = |r: usize, j: usize| a[r0 + r + j * lda];
    for r in 0..m3 {
        let mut temp: f64 = 0.0;
        let mut j = 0;
        if lda == m3 {
            let n4 = n & !3;
            if m3 == 1 {
                while j < n4 { temp += at(r, j) * x[j] + at(r, j + 1) * x[j + 1] + at(r, j + 2) * x[j + 2] + at(r, j + 3) * x[j + 3]; j += 4; }
            } else {
                while j < n4 {
                    temp += at(r, j) * x[j] + at(r, j + 1) * x[j + 1];
                    temp += at(r, j + 2) * x[j + 2] + at(r, j + 3) * x[j + 3];
                    j += 4;
                }
            }
        }
        while j < n { temp += at(r, j) * x[j]; j += 1; }
        y[r0 + r] += alpha * temp;
    }
}

/// v039's `dgemv` of 0.23.0 (the form without transposition is v0334's kernel).
#[inline(always)]
pub fn dgemv039(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if m == 0 || n == 0 { return; }
    let leny = if trans == b'N' { m } else { n };
    if beta != 1.0 {
        if beta == 0.0 { for v in y[..leny].iter_mut() { *v = 0.0; } } else { for v in y[..leny].iter_mut() { *v *= beta; } }
    }
    if alpha == 0.0 { return; }
    if trans == b'N' { dgemv_n(m, n, alpha, a, lda, x, y) } else { dgemv_t(m, n, alpha, a, lda, x, y) }
}

pub fn dscal(n: usize, alpha: f64, x: &mut [f64], incx: usize) {
    if n == 0 || incx == 0 || alpha == 1.0 { return; }
    let mut ix = 0;
    if alpha == 0.0 { for _ in 0..n { x[ix] = 0.0; ix += incx; } return; }
    for _ in 0..n { x[ix] *= alpha; ix += incx; }
}
pub fn dgemv_t(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 2048) {
        for j in 0..n4 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] = fma(c[i], x[r0 + i], acc[i & 3]); }
            let t = (acc[0] + acc[2]) + (acc[1] + acc[3]);
            y[j] += t * alpha;
        }
        let mut j = n4;
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let c = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f64; 2];
                for i in 0..nb { acc[i & 1] += c[i] * x[r0 + i]; }
                y[jj] += (acc[0] + acc[1]) * alpha;
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
            y[j] += ((acc[0] + acc[2]) + (acc[1] + acc[3])) * alpha;
        }
    }
    let m3 = m & 3;
    if m3 == 0 { return; }
    let r0 = m - m3;
    let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
    for j in 0..n {
        let c = &a[r0 + j * lda..];
        match m3 {
            3 => y[j] += c[0] * xt[0] + c[1] * xt[1] + c[2] * xt[2],
            2 => y[j] += c[0] * xt[0] + c[1] * xt[1],
            _ => y[j] += c[0] * xt[0],
        }
    }
}
pub fn dsymv_lower(n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    if n == 0 { return; }
    if beta != 1.0 { dscal(n, beta, y, 1); }
    if alpha == 0.0 { return; }
    let m = n;
    let offset1 = n & !3;
    let mut j = 0;
    while j < offset1 {
        let tmp1 = [alpha * x[j], alpha * x[j + 1], alpha * x[j + 2], alpha * x[j + 3]];
        let mut tmp2 = [0.0f64; 4];
        let ap = |c: usize, i: usize| a[(j + c) * lda + i];
        for c in 0..4 { y[j + c] += tmp1[c] * ap(c, j + c); }
        for c in 0..3 {
            for i in j + c + 1..j + 4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        let fused_to = if m - (j + 1) >= 12 { (m & !3).max(j + 4) } else { j + 4 };
        if fused_to > j + 4 {
            let mut acc = [[0.0f64; 4]; 4];
            for i in j + 4..fused_to {
                let l = (i - (j + 4)) & 3;
                let mut yi = y[i];
                for c in 0..4 {
                    let v = ap(c, i);
                    yi = fma(tmp1[c], v, yi);
                    acc[c][l] = fma(x[i], v, acc[c][l]);
                }
                y[i] = yi;
            }
            for c in 0..4 { tmp2[c] += (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]); }
        }
        for i in fused_to..m {
            for c in 0..4 { y[i] += tmp1[c] * ap(c, i); tmp2[c] += ap(c, i) * x[i]; }
        }
        for c in 0..4 { y[j + c] += alpha * tmp2[c]; }
        j += 4;
    }
    for j in offset1..n {
        let temp1 = alpha * x[j];
        let mut temp2 = 0.0f64;
        y[j] += temp1 * a[j * lda + j];
        for i in j + 1..m { y[i] += temp1 * a[j * lda + i]; temp2 += a[j * lda + i] * x[i]; }
        y[j] += alpha * temp2;
    }
}
pub fn gemm_kernel(m: usize, n: usize, k: usize, alpha: f64, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize) {
    let (m4, l8) = (m & !3, k & !7);
    for j in 0..n {
        let bcol = &sb[j * k..(j + 1) * k];
        let last_odd = n & 1 == 1 && j == n - 1;
        for i in 0..m {
            let arow = &sa[i * k..(i + 1) * k];
            let total = if last_odd && i < m4 {
                let mut acc = [0.0f64; 4];
                for l in 0..l8 { acc[l & 3] = fma(arow[l], bcol[l], acc[l & 3]); }
                for l in l8..k { acc[0] = fma(arow[l], bcol[l], acc[0]); }
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            } else {
                let mut acc = 0.0f64;
                for l in 0..k { acc = fma(arow[l], bcol[l], acc); }
                acc
            };
            c[c0 + i + j * ldc] += alpha * total;
        }
    }
}

/// The released forms of v0334's routines were built twice and chose at run time, as the new
/// ones do; which of two NaNs comes out depends on the build. The released form built for AVX2
/// and FMA, where the processor has them (else the other).
#[allow(clippy::too_many_arguments)]
pub fn dgemm_hw(ta: u8, tb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn hw(ta: u8, tb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) { dgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }
        if fast_openblas::fma_path_in_use() { return unsafe { hw(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc) }; }
    }
    dgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
}

#[allow(clippy::too_many_arguments)]
pub fn dgemv_hw(trans: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if trans == b'N' {
        #[target_feature(enable = "avx2,fma")]
        unsafe fn hw(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], beta: f64, y: &mut [f64]) { dgemv039(b'N', m, n, alpha, a, lda, x, beta, y) }
        if fast_openblas::fma_path_in_use() { return unsafe { hw(m, n, alpha, a, lda, x, beta, y) }; }
    }
    dgemv039(trans, m, n, alpha, a, lda, x, beta, y)
}

