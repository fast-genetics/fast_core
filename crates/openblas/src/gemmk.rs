// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The sum that the `dgemm` kernel of OpenBLAS's Haswell build (kernel/x86_64/dgemm_kernel_4x8_haswell.S)
//! forms for every element of a block of the product, computed many elements at a time.
//!
//! What the kernel does to an element is fixed: `C[i, j] += alpha * total`, a product and a
//! sum, where `total` is the sum over the terms `l = 0, 1, ..., k - 1` of `A(i, l) B(l, j)` in
//! one accumulator with fused multiply-adds, starting from zero. One place differs: in the
//! last column of an odd number of columns, the rows in whole fours of the call use four
//! accumulators (term `l` of the first `8 (k / 8)` goes to accumulator `l mod 4`, the rest to
//! the first), added as `(0 + 1) + (2 + 3)`. `v0334::dgemm` and the level-3 routines of `v039`
//! describe the element this way, and before release 0.26.0 computed it so, one element after
//! the other.
//!
//! Here the operands are copied into panels (eight rows of `A`, six columns of `B`, the terms
//! one after the other), and the kernel computes an eight by six tile of elements at a time:
//! each element in its own lane of a register, with the same fused multiply-adds in the same
//! order from the same zero, so with the same bits. Which element is computed when, and where
//! the operands lie in memory, change nothing in an element. On x86-64 with AVX2 and FMA the
//! lanes are those of the processor's vector registers; elsewhere (and on the portable path)
//! they are arrays with `f64::mul_add`, which arm64 compiles to its fused instruction.
//!
//! One thing the lanes cannot follow: when two NaNs of different sign or payload meet in an
//! operation, x86-64 returns one of them by its place in the instruction, and the compiler
//! placed the operands of the released code as it chose (`+`, `*` and the two factors of a
//! fused multiply-add are commutative to it). Which elements are NaNs is the same in both
//! forms, so a tile whose result holds one is not written: [`gemm_acc`] returns it, and its
//! callers compute it with the released code (the released loops over the rows and columns
//! of the tile).
//! `tests/v039_fast.rs` holds all of this against the released forms on fresh random inputs.

/// Rows of a panel of `A`, columns of a panel of `B`.
const MR: usize = 8;
const NR: usize = 6;
/// Rows of `A` packed at a time (kept in the second-level cache), columns of `B` packed at a
/// time.
const MC: usize = 128;
const NC: usize = 1536;

/// A matrix by position: element `(i, l)` is `s[i * rs + l * cs]`.
#[derive(Clone, Copy)]
pub(crate) struct View<'a> { pub s: &'a [f64], pub rs: usize, pub cs: usize }

impl View<'_> {
    #[inline(always)]
    fn at(&self, i: usize, l: usize) -> f64 { self.s[i * self.rs + l * self.cs] }
}

/// `C[c0 + i + j ldc] += alpha * sum over l < k of a(i, l) b(j, l)` for `i < m`, `j < n`, every
/// element as the kernel forms it (see the module). `a` is `A` by (row, term), `b` is `B` by
/// (column, term). Returns the tiles left as they were because a result there is a NaN, as
/// (first row, rows, first column, columns).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_acc(m: usize, n: usize, k: usize, alpha: f64, a: View, b: View, c: &mut [f64], c0: usize, ldc: usize) -> Vec<Tile> {
    if m == 0 || n == 0 { return Vec::new(); }
    assert!(c.len() > c0 + (m - 1) + (n - 1) * ldc, "fast_openblas: the matrix C is too short");
    #[cfg(target_arch = "x86_64")]
    if crate::hw_fma() {
        // SAFETY: the processor has the features
        return unsafe { gemm_acc_avx2(m, n, k, alpha, a, b, c, c0, ldc) };
    }
    driver::<Portable>(m, n, k, alpha, a, b, c, c0, ldc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_acc_avx2(m: usize, n: usize, k: usize, alpha: f64, a: View, b: View, c: &mut [f64], c0: usize, ldc: usize) -> Vec<Tile> {
    driver::<Avx2>(m, n, k, alpha, a, b, c, c0, ldc)
}

/// A block of `C`: (first row, rows, first column, columns).
pub(crate) type Tile = (usize, usize, usize, usize);

/// The two forms of the kernel: a tile of up to `MR` by `NR` elements from a panel of each
/// operand, and up to `MR` elements of the last column of an odd number of columns.
trait Kern {
    /// # Safety
    /// `ap` holds `MR k` values, `bp` `NR k`; `c` can be written at `r + j ldc` for `r < mr`,
    /// `j < nr`.
    unsafe fn tile(k: usize, ap: *const f64, bp: *const f64, alpha: f64, c: *mut f64, ldc: usize, mr: usize, nr: usize) -> bool;
    /// The first `four` of the `mr` rows in four accumulators, the others in one.
    /// # Safety
    /// `ap` holds `MR k` values, `b` `k`; `c` can be written at `r` for `r < mr`.
    unsafe fn last(k: usize, ap: *const f64, b: *const f64, alpha: f64, c: *mut f64, mr: usize, four: usize) -> bool;
    // (both return whether a result is a NaN, and then write nothing)
}

fn ceil_div(a: usize, b: usize) -> usize { a.div_ceil(b) }

/// Rows `i0..i0 + mc` of `a` into panels of `MR` rows (zeros past the last row).
#[inline(always)]
fn pack(a: View, i0: usize, mc: usize, k: usize, w: usize, out: &mut [f64]) {
    let panels = ceil_div(mc, w);
    for p in 0..panels {
        let dst = &mut out[p * w * k..(p + 1) * w * k];
        let r0 = i0 + p * w;
        let rows = (mc - p * w).min(w);
        if a.rs == 1 && rows == w {
            for l in 0..k {
                let s = r0 + l * a.cs;
                dst[l * w..l * w + w].copy_from_slice(&a.s[s..s + w]);
            }
        } else {
            for r in 0..w {
                if r < rows {
                    let row = r0 + r;
                    if a.cs == 1 {
                        let src = &a.s[row * a.rs..row * a.rs + k];
                        for l in 0..k { dst[l * w + r] = src[l]; }
                    } else {
                        for l in 0..k { dst[l * w + r] = a.at(row, l); }
                    }
                } else {
                    for l in 0..k { dst[l * w + r] = 0.0; }
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn driver<K: Kern>(m: usize, n: usize, k: usize, alpha: f64, a: View, b: View, c: &mut [f64], c0: usize, ldc: usize) -> Vec<Tile> {
    let mut nan = Vec::new();
    let odd = n & 1 == 1;
    let nm = n - odd as usize;
    let m4 = m & !3;
    let cp = c.as_mut_ptr();
    // the panels, in buffers of this thread kept from call to call (taken out while in use)
    let mut bufs = SCRATCH.with(|s| s.take());
    let (ap, bp, blast) = &mut bufs;
    let fit = |v: &mut Vec<f64>, len: usize| { if v.len() < len { v.resize(len, 0.0); } };
    fit(bp, nm.min(NC).div_ceil(NR) * NR * k);
    fit(ap, m.min(MC).div_ceil(MR) * MR * k);
    blast.clear();
    if odd { blast.extend((0..k).map(|l| b.at(n - 1, l))); }
    let mut jc = 0;
    loop {
        let nc = (nm - jc).min(NC);
        if nc > 0 { pack(b, jc, nc, k, NR, bp); }
        let last_block = jc + nc >= nm;
        let mut ic = 0;
        while ic < m {
            let mc = (m - ic).min(MC);
            pack(a, ic, mc, k, MR, ap);
            for q in 0..ceil_div(nc, NR) {
                let nr = (nc - q * NR).min(NR);
                for p in 0..ceil_div(mc, MR) {
                    let mr = (mc - p * MR).min(MR);
                    // SAFETY: the panels hold MR k and NR k values; the tile is inside C (checked
                    // by the caller for the last element)
                    if unsafe { K::tile(k, ap.as_ptr().add(p * MR * k), bp.as_ptr().add(q * NR * k), alpha, cp.add(c0 + ic + p * MR + (jc + q * NR) * ldc), ldc, mr, nr) } {
                        nan.push((ic + p * MR, mr, jc + q * NR, nr));
                    }
                }
            }
            if odd && last_block {
                for p in 0..ceil_div(mc, MR) {
                    let i0 = ic + p * MR;
                    let mr = (mc - p * MR).min(MR);
                    let four = m4.saturating_sub(i0).min(mr);
                    // SAFETY: as above, in the last column
                    if unsafe { K::last(k, ap.as_ptr().add(p * MR * k), blast.as_ptr(), alpha, cp.add(c0 + i0 + (n - 1) * ldc), mr, four) } {
                        nan.push((i0, mr, n - 1, 1));
                    }
                }
            }
            ic += mc;
        }
        jc += nc;
        if jc >= nm { break; }
    }
    SCRATCH.with(|s| s.set(bufs));
    nan
}

type Buffers = (Vec<f64>, Vec<f64>, Vec<f64>);
thread_local! { static SCRATCH: std::cell::Cell<Buffers> = const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) }; }

/// Lanes as arrays, with `f64::mul_add`.
struct Portable;

impl Kern for Portable {
    #[inline(always)]
    unsafe fn tile(k: usize, ap: *const f64, bp: *const f64, alpha: f64, c: *mut f64, ldc: usize, mr: usize, nr: usize) -> bool {
        let ap = std::slice::from_raw_parts(ap, MR * k);
        let bp = std::slice::from_raw_parts(bp, NR * k);
        let mut acc = [[0.0f64; MR]; NR];
        for l in 0..k {
            let av: &[f64; MR] = ap[l * MR..l * MR + MR].try_into().unwrap();
            let bv: &[f64; NR] = bp[l * NR..l * NR + NR].try_into().unwrap();
            for j in 0..NR {
                for r in 0..MR { acc[j][r] = av[r].mul_add(bv[j], acc[j][r]); }
            }
        }
        let mut nan = false;
        for j in 0..nr {
            for r in 0..mr { acc[j][r] = *c.add(r + j * ldc) + alpha * acc[j][r]; nan |= acc[j][r].is_nan(); }
        }
        if nan { return true; }
        for j in 0..nr {
            for r in 0..mr { *c.add(r + j * ldc) = acc[j][r]; }
        }
        false
    }

    #[inline(always)]
    unsafe fn last(k: usize, ap: *const f64, b: *const f64, alpha: f64, c: *mut f64, mr: usize, four: usize) -> bool {
        let ap = std::slice::from_raw_parts(ap, MR * k);
        let b = std::slice::from_raw_parts(b, k);
        let l8 = k & !7;
        let mut out = [0.0f64; MR];
        if four > 0 {
            let mut acc = [[0.0f64; MR]; 4];
            for l in 0..l8 {
                let q = l & 3;
                for r in 0..MR { acc[q][r] = ap[l * MR + r].mul_add(b[l], acc[q][r]); }
            }
            for l in l8..k {
                for r in 0..MR { acc[0][r] = ap[l * MR + r].mul_add(b[l], acc[0][r]); }
            }
            for r in 0..four { out[r] = *c.add(r) + alpha * ((acc[0][r] + acc[1][r]) + (acc[2][r] + acc[3][r])); }
        }
        for r in four..mr {
            let mut acc = 0.0f64;
            for l in 0..k { acc = ap[l * MR + r].mul_add(b[l], acc); }
            out[r] = *c.add(r) + alpha * acc;
        }
        if out[..mr].iter().any(|v| v.is_nan()) { return true; }
        for (r, v) in out.iter().enumerate().take(mr) { *c.add(r) = *v; }
        false
    }
}

/// Lanes in the registers of AVX2, with its fused multiply-add.
#[cfg(target_arch = "x86_64")]
struct Avx2;

#[cfg(target_arch = "x86_64")]
impl Kern for Avx2 {
    #[inline(always)]
    unsafe fn tile(k: usize, ap: *const f64, bp: *const f64, alpha: f64, c: *mut f64, ldc: usize, mr: usize, nr: usize) -> bool {
        tile_avx2(k, ap, bp, alpha, c, ldc, mr, nr)
    }
    #[inline(always)]
    unsafe fn last(k: usize, ap: *const f64, b: *const f64, alpha: f64, c: *mut f64, mr: usize, four: usize) -> bool {
        last_avx2(k, ap, b, alpha, c, mr, four)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
/// Returns whether an element of the result is a NaN, and then writes nothing.
unsafe fn tile_avx2(k: usize, ap: *const f64, bp: *const f64, alpha: f64, c: *mut f64, ldc: usize, mr: usize, nr: usize) -> bool {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_pd();
    let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21) = (z, z, z, z, z, z);
    let (mut c30, mut c31, mut c40, mut c41, mut c50, mut c51) = (z, z, z, z, z, z);
    let (mut pa, mut pb) = (ap, bp);
    for _ in 0..k {
        let a0 = _mm256_loadu_pd(pa);
        let a1 = _mm256_loadu_pd(pa.add(4));
        let b0 = _mm256_broadcast_sd(&*pb);
        c00 = _mm256_fmadd_pd(a0, b0, c00); c01 = _mm256_fmadd_pd(a1, b0, c01);
        let b1 = _mm256_broadcast_sd(&*pb.add(1));
        c10 = _mm256_fmadd_pd(a0, b1, c10); c11 = _mm256_fmadd_pd(a1, b1, c11);
        let b2 = _mm256_broadcast_sd(&*pb.add(2));
        c20 = _mm256_fmadd_pd(a0, b2, c20); c21 = _mm256_fmadd_pd(a1, b2, c21);
        let b3 = _mm256_broadcast_sd(&*pb.add(3));
        c30 = _mm256_fmadd_pd(a0, b3, c30); c31 = _mm256_fmadd_pd(a1, b3, c31);
        let b4 = _mm256_broadcast_sd(&*pb.add(4));
        c40 = _mm256_fmadd_pd(a0, b4, c40); c41 = _mm256_fmadd_pd(a1, b4, c41);
        let b5 = _mm256_broadcast_sd(&*pb.add(5));
        c50 = _mm256_fmadd_pd(a0, b5, c50); c51 = _mm256_fmadd_pd(a1, b5, c51);
        pa = pa.add(MR);
        pb = pb.add(NR);
    }
    let acc = [[c00, c01], [c10, c11], [c20, c21], [c30, c31], [c40, c41], [c50, c51]];
    if mr == MR && nr == NR {
        let al = _mm256_set1_pd(alpha);
        let mut out = [[z; 2]; NR];
        let mut nan = z;
        for (j, col) in acc.iter().enumerate() {
            for (h, v) in col.iter().enumerate() {
                let o = _mm256_add_pd(_mm256_loadu_pd(c.add(j * ldc + 4 * h)), _mm256_mul_pd(al, *v));
                nan = _mm256_or_pd(nan, _mm256_cmp_pd::<_CMP_UNORD_Q>(o, o));
                out[j][h] = o;
            }
        }
        if _mm256_movemask_pd(nan) != 0 { return true; }
        for (j, col) in out.iter().enumerate() {
            for (h, v) in col.iter().enumerate() { _mm256_storeu_pd(c.add(j * ldc + 4 * h), *v); }
        }
        false
    } else {
        let mut t = [0.0f64; MR * NR];
        for (j, col) in acc.iter().enumerate() {
            for (h, v) in col.iter().enumerate() { _mm256_storeu_pd(t.as_mut_ptr().add(j * MR + 4 * h), *v); }
        }
        let mut nan = false;
        for j in 0..nr {
            for r in 0..mr { t[j * MR + r] = *c.add(r + j * ldc) + alpha * t[j * MR + r]; nan |= t[j * MR + r].is_nan(); }
        }
        if nan { return true; }
        for j in 0..nr {
            for r in 0..mr { *c.add(r + j * ldc) = t[j * MR + r]; }
        }
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
/// Returns whether an element of the result is a NaN, and then writes nothing.
unsafe fn last_avx2(k: usize, ap: *const f64, b: *const f64, alpha: f64, c: *mut f64, mr: usize, four: usize) -> bool {
    let mut out = [0.0f64; MR];
    use std::arch::x86_64::*;
    let l8 = k & !7;
    if four > 0 {
        let z = _mm256_setzero_pd();
        let mut acc = [[z; 2]; 4];
        let mut l = 0;
        while l < l8 {
            for (q, a) in acc.iter_mut().enumerate() {
                let bb = _mm256_broadcast_sd(&*b.add(l + q));
                let p = ap.add((l + q) * MR);
                a[0] = _mm256_fmadd_pd(_mm256_loadu_pd(p), bb, a[0]);
                a[1] = _mm256_fmadd_pd(_mm256_loadu_pd(p.add(4)), bb, a[1]);
            }
            l += 4;
        }
        for l in l8..k {
            let bb = _mm256_broadcast_sd(&*b.add(l));
            let p = ap.add(l * MR);
            acc[0][0] = _mm256_fmadd_pd(_mm256_loadu_pd(p), bb, acc[0][0]);
            acc[0][1] = _mm256_fmadd_pd(_mm256_loadu_pd(p.add(4)), bb, acc[0][1]);
        }
        let mut t = [0.0f64; MR];
        for h in 0..2 {
            let s = _mm256_add_pd(_mm256_add_pd(acc[0][h], acc[1][h]), _mm256_add_pd(acc[2][h], acc[3][h]));
            _mm256_storeu_pd(t.as_mut_ptr().add(4 * h), s);
        }
        for (r, v) in t.iter().enumerate().take(four) { out[r] = *c.add(r) + alpha * v; }
    }
    for r in four..mr {
        let mut acc = 0.0f64;
        for l in 0..k { acc = (*ap.add(l * MR + r)).mul_add(*b.add(l), acc); }
        out[r] = *c.add(r) + alpha * acc;
    }
    if out[..mr].iter().any(|v| v.is_nan()) { return true; }
    for (r, v) in out.iter().enumerate().take(mr) { *c.add(r) = *v; }
    false
}
