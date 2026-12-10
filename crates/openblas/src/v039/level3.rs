// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Further routines of OpenBLAS 0.3.9 with its Haswell kernels, in the order of the library.
//!
//! The triangular solve and product of level 3 with the triangle on either side, `dsyrk`,
//! `dsyr` and `dsyr2` on either triangle, `dtrsv`, and `dswap` and `idamax` of level 1. The
//! answer key is `tests/fixtures/v039_*.txt` of these routines, made by
//! `validation/openblas/gen_v039_level3.c` inside the pinned binary; `tests/v039_level3.rs`
//! compares every bit. `ddot`, `daxpy`, `dscal` and `dtrsm_left` of the parent module were
//! run against the same key with steps of any size and all eight forms, and give its bits.
//!
//! As everywhere in this version of the library, a part written as vector code with fused
//! multiply-adds is fused here (`mul_add`), and a part written in C is a product and then a
//! sum: the build of 0.3.9 does not contract C expressions.
use super::{dgemv_t, dscal, fma, gemm_kernel, sym_row_block, DTB_ENTRIES, GEMM_P, GEMM_Q, GEMM_R};
use crate::v0334::{daxpy_k, ddot, dgemv_n};

// ---------------------------------------------------------------------------------------------
// the kernels on packed blocks

/// `GEMM_KERNEL(m, n, len, alpha, ...)` on terms given by position: `C[i, j] += alpha * sum
/// over l of a(i, l) b(j, l)`, in the order and with the accumulators of
/// [`super::gemm_kernel`] (one fused accumulator per element; four in the last column of an
/// odd number of columns, for the rows in whole fours).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn gemm_terms(m: usize, n: usize, len: usize, alpha: f64, a: impl Fn(usize, usize) -> f64, b: impl Fn(usize, usize) -> f64, c: &mut [f64], c0: usize, ldc: usize) {
    let (m4, l8) = (m & !3, len & !7);
    for j in 0..n {
        let last_odd = n & 1 == 1 && j == n - 1;
        for i in 0..m {
            let total = if last_odd && i < m4 {
                let mut acc = [0.0f64; 4];
                for l in 0..l8 { acc[l & 3] = fma(a(i, l), b(j, l), acc[l & 3]); }
                for l in l8..len { acc[0] = fma(a(i, l), b(j, l), acc[0]); }
                (acc[0] + acc[1]) + (acc[2] + acc[3])
            } else {
                let mut acc = 0.0f64;
                for l in 0..len { acc = fma(a(i, l), b(j, l), acc); }
                acc
            };
            c[c0 + i + j * ldc] += alpha * total;
        }
    }
}

/// The groups of rows the level-3 kernels take: whole fours, then two, then one. `(first, rows)`.
fn row_groups(m: usize) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..m / 4).map(|g| (4 * g, 4)).collect();
    let mut r = m & !3;
    if m & 2 != 0 { v.push((r, 2)); r += 2; }
    if m & 1 != 0 { v.push((r, 1)); }
    v
}

/// The blocks of columns the level-3 kernels take: whole eights, then four, two, one.
fn col_blocks(n: usize) -> Vec<(usize, usize)> {
    let mut v: Vec<(usize, usize)> = (0..n / 8).map(|g| (8 * g, 8)).collect();
    let mut r = n & !7;
    for w in [4, 2, 1] { if n & w != 0 { v.push((r, w)); r += w; } }
    v
}

/// `TRSM_KERNEL_RN(m, n, n, -1, sa, sb, C, 0)` (kernel/x86_64/dtrsm_kernel_RN_haswell.c): solve
/// `X T = C` for an upper triangular `T` of order `n`, column by column from the left. `sa`
/// holds the `m` rows of `C` (`n` values each) and receives the solution as it is found; `tb`
/// holds the columns of `T` (`n` values each) with the reciprocals of the diagonal.
///
/// The columns go in blocks of eight, then four, two, one; the rows in fours, then two, one.
/// A block first loses the product of the columns already solved with their part of `T` (one
/// fused accumulator per element, four in a single column with four rows), and is then solved:
/// a column times the reciprocal of its diagonal element, and the later columns of the block
/// less it times their element of `T`. That last step is fused in a block of eight columns
/// with four rows (the vector code of this kernel) and a product and a difference elsewhere.
fn trsm_kernel_rn(m: usize, n: usize, sa: &mut [f64], tb: &[f64], c: &mut [f64], c0: usize, ldc: usize) {
    let k = n;
    let rows = row_groups(m);
    for (j0, w) in col_blocks(n) {
        let kk = j0;
        for &(i0, r) in &rows {
            if w == 8 && r == 4 {
                for i in i0..i0 + 4 {
                    let mut v = [0.0f64; 8];
                    for (jj, t) in v.iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        for l in 0..kk { acc = fma(sa[i * k + l], tb[(j0 + jj) * k + l], acc); }
                        *t = c[c0 + i + (j0 + jj) * ldc] - acc;
                    }
                    for jj in 0..8 {
                        v[jj] *= tb[(j0 + jj) * k + j0 + jj];
                        for k2 in jj + 1..8 { v[k2] = fma(-v[jj], tb[(j0 + k2) * k + j0 + jj], v[k2]); }
                    }
                    for jj in 0..8 { c[c0 + i + (j0 + jj) * ldc] = v[jj]; sa[i * k + j0 + jj] = v[jj]; }
                }
                continue;
            }
            if kk > 0 {
                let s = &*sa;
                gemm_terms(r, w, kk, -1.0, |i, l| s[(i0 + i) * k + l], |j, l| tb[(j0 + j) * k + l], c, c0 + i0 + j0 * ldc, ldc);
            }
            for jj in 0..w {
                let bb = tb[(j0 + jj) * k + j0 + jj];
                for i in i0..i0 + r {
                    let aa = c[c0 + i + (j0 + jj) * ldc] * bb;
                    c[c0 + i + (j0 + jj) * ldc] = aa;
                    sa[i * k + j0 + jj] = aa;
                    for k2 in jj + 1..w { c[c0 + i + (j0 + k2) * ldc] -= aa * tb[(j0 + k2) * k + j0 + jj]; }
                }
            }
        }
    }
}

/// `TRSM_KERNEL_RT(m, n, n, -1, sa, sb, C, 0)` (kernel/generic/trsm_kernel_RT.c): solve
/// `X T = C` for a lower triangular `T` of order `n`, column by column from the right. The
/// arguments are those of [`trsm_kernel_rn`].
///
/// The columns go from the right: first the single column of an odd count, then two, then
/// four (as the count has them), then the blocks of eight; the rows in fours, then two, one. A
/// block first loses the product of the columns to its right with their part of `T` (the
/// `gemm` kernel), and is then solved from its last column to its first: a column times the
/// reciprocal of its diagonal element, and the earlier columns of the block less it times
/// their element of `T`, a product and a difference.
fn trsm_kernel_rt(m: usize, n: usize, sa: &mut [f64], tb: &[f64], c: &mut [f64], c0: usize, ldc: usize) {
    let k = n;
    let rows = row_groups(m);
    let mut blocks = Vec::new();
    let mut end = n;
    for w in [1, 2, 4] { if n & w != 0 { end -= w; blocks.push((end, w)); } }
    while end > 0 { end -= 8; blocks.push((end, 8)); }
    for (j0, w) in blocks {
        let kk = j0 + w;
        for &(i0, r) in &rows {
            if k > kk {
                let s = &*sa;
                gemm_terms(r, w, k - kk, -1.0, |i, l| s[(i0 + i) * k + kk + l], |j, l| tb[(j0 + j) * k + kk + l], c, c0 + i0 + j0 * ldc, ldc);
            }
            for jj in (0..w).rev() {
                let bb = tb[(j0 + jj) * k + j0 + jj];
                for i in i0..i0 + r {
                    let aa = c[c0 + i + (j0 + jj) * ldc] * bb;
                    c[c0 + i + (j0 + jj) * ldc] = aa;
                    sa[i * k + j0 + jj] = aa;
                    for k2 in 0..jj { c[c0 + i + (j0 + k2) * ldc] -= aa * tb[(j0 + k2) * k + j0 + jj]; }
                }
            }
        }
    }
}

/// `TRMM_KERNEL(m, n, k, 1, sa, sb, C, 0)` for a triangular matrix on the left
/// (kernel/x86_64/dtrmm_kernel_4x8_haswell.c built with `LEFT`): `C = sa sb`, where `sa` holds
/// the `m` rows of a packed triangle (`k` values each, zeros outside the triangle) and `sb`
/// the `n` columns of the other factor. The columns go in blocks of eight, then four, two,
/// one; the rows in fours, then two, one. A group of `r` rows that starts at row `off` sums
/// over the terms `off..k` (`backwards`, an upper triangle) or `0..off + r` (a lower one). In
/// a block of eight columns the rows in whole fours use fused multiply-adds; everything else
/// is a product and a sum.
#[allow(clippy::too_many_arguments)]
fn trmm_kernel_left(m: usize, n: usize, k: usize, sa: &[f64], sb: &[f64], c: &mut [f64], c0: usize, ldc: usize, backwards: bool) {
    let rows = row_groups(m);
    for (j0, w) in col_blocks(n) {
        for &(off, r) in &rows {
            let (lo, hi) = if backwards { (off, k) } else { (0, off + r) };
            for j in j0..j0 + w {
                let bcol = &sb[j * k..(j + 1) * k];
                for i in off..off + r {
                    let arow = &sa[i * k..(i + 1) * k];
                    let mut acc = 0.0f64;
                    if w == 8 && r == 4 { for l in lo..hi { acc = fma(arow[l], bcol[l], acc); } } else { for l in lo..hi { acc += arow[l] * bcol[l]; } }
                    c[c0 + i + j * ldc] = acc;
                }
            }
        }
    }
}

/// `B` times `alpha`, as the level-3 drivers do it first: zeros for `alpha == 0`. Returns
/// whether anything is left to do.
fn scale_b(m: usize, n: usize, alpha: f64, b: &mut [f64], ldb: usize) -> bool {
    if alpha != 1.0 {
        for j in 0..n { for v in b[j * ldb..j * ldb + m].iter_mut() { if alpha == 0.0 { *v = 0.0 } else { *v *= alpha } } }
    }
    alpha != 0.0
}

// ---------------------------------------------------------------------------------------------
// trsm and trmm

/// `dtrsm('R', uplo, trans, diag, m, n, alpha, A, lda, B, ldb)`: solve `X op(A) = alpha B` in
/// place, for a triangular `A` of order `n` on the right (interface/trsm.c,
/// driver/level3/trsm_R.c, with the kernels kernel/x86_64/dtrsm_kernel_RN_haswell.c for an
/// upper `op(A)` and kernel/generic/trsm_kernel_RT.c for a lower one).
///
/// `B` is multiplied by `alpha` first (set to zero for `alpha == 0`, and nothing more is
/// done). The columns of `A` are taken in blocks of 256 that start at multiples of 256: from
/// the left when `op(A)` is upper (`A` upper without transposition, or lower with it), from
/// the right otherwise. A block's own columns of `B` are solved against its triangle (see
/// [the two kernels](self) for the order within a block; the reciprocals of the diagonal are
/// taken once and multiplied with), 512 rows at a time, and the columns not yet solved then
/// lose the product of the solved columns with their part of `A`, through the `gemm` kernel.
/// `uplo` is `b'U'` or `b'L'`, `trans` `b'N'` or `b'T'`, `diag` `b'U'` or `b'N'`. More than
/// 13,824 columns are not ported.
#[allow(clippy::too_many_arguments)]
pub fn dtrsm_right(uplo: u8, trans: u8, diag: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v039::level3::dtrsm_right: more than {GEMM_R} columns are not ported");
    if !scale_b(m, n, alpha, b, ldb) { return; }
    let (upper, tr, unit) = (uplo == b'U', trans != b'N', diag == b'U');
    // the element (l, j) of op(A)
    let op = |l: usize, j: usize| if tr { a[j + l * lda] } else { a[l + j * lda] };
    let forward = upper != tr;
    let starts: Vec<usize> = (0..n).step_by(GEMM_Q).collect();
    let order: Vec<usize> = if forward { starts } else { starts.into_iter().rev().collect() };
    for ls in order {
        let min_l = (n - ls).min(GEMM_Q);
        // the triangle of the block by columns, the diagonal inverted
        let mut tb = vec![0.0f64; min_l * min_l];
        for c in 0..min_l {
            for l in 0..min_l {
                tb[c * min_l + l] = if l == c { if unit { 1.0 } else { 1.0 / op(ls + l, ls + c) } } else if (l < c) == forward { op(ls + l, ls + c) } else { 0.0 };
            }
        }
        // the columns not yet solved
        let (g0, gn) = if forward { (ls + min_l, n - ls - min_l) } else { (0, ls) };
        let mut gb = vec![0.0f64; gn * min_l];
        for j in 0..gn { for l in 0..min_l { gb[j * min_l + l] = op(ls + l, g0 + j); } }
        let mut is = 0;
        while is < m {
            let min_i = (m - is).min(GEMM_P);
            let mut sa = vec![0.0f64; min_i * min_l];
            for i in 0..min_i { for l in 0..min_l { sa[i * min_l + l] = b[is + i + (ls + l) * ldb]; } }
            if forward { trsm_kernel_rn(min_i, min_l, &mut sa, &tb, b, is + ls * ldb, ldb); } else { trsm_kernel_rt(min_i, min_l, &mut sa, &tb, b, is + ls * ldb, ldb); }
            gemm_kernel(min_i, gn, min_l, -1.0, &sa, &gb, b, is + g0 * ldb, ldb);
            is += min_i;
        }
    }
}

/// `dtrmm('L', uplo, trans, diag, m, n, alpha, A, lda, B, ldb)`: `B = alpha op(A) B` with a
/// triangular `A` of order `m` on the left (interface/trsm.c, driver/level3/trmm_L.c, with
/// kernel/x86_64/dtrmm_kernel_4x8_haswell.c).
///
/// `B` is multiplied by `alpha` first (set to zero for `alpha == 0`, and nothing more is
/// done). The rows of `A` are taken in blocks of 256. When `op(A)` is upper (`A` upper
/// without transposition, or lower with it) the blocks start at multiples of 256 and go
/// downwards: the rows of `B` above a block first get the product of their part of `A` with
/// the block's rows of `B` added (the `gemm` kernel, the first 512 rows and then 512 at a
/// time), and the block's own rows are then replaced by the product with its triangle (see
/// [`trmm_kernel_left`](self) for the order of the terms). When `op(A)` is lower the blocks
/// are counted from the bottom and go upwards: a block's own rows are replaced first, and the
/// rows below it then get its part added, 512 at a time.
#[allow(clippy::too_many_arguments)]
pub fn dtrmm_left(uplo: u8, trans: u8, diag: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v039::level3::dtrmm_left: more than {GEMM_R} columns are not ported");
    if !scale_b(m, n, alpha, b, ldb) { return; }
    let (upper, tr, unit) = (uplo == b'U', trans != b'N', diag == b'U');
    // the element (i, l) of op(A)
    let op = |i: usize, l: usize| if tr { a[l + i * lda] } else { a[i + l * lda] };
    let up = upper != tr;
    // the blocks of rows, in the order they are taken: (first row, rows)
    let mut blocks = Vec::new();
    if up {
        let mut ls = 0;
        while ls < m { let w = (m - ls).min(GEMM_Q); blocks.push((ls, w)); ls += w; }
    } else {
        let mut ls = m;
        while ls > 0 { let w = ls.min(GEMM_Q); blocks.push((ls - w, w)); ls -= w; }
    }
    for (ls, min_l) in blocks {
        // the block's rows of B, by columns, as they are before the block is done
        let mut sb = vec![0.0f64; n * min_l];
        for j in 0..n { sb[j * min_l..(j + 1) * min_l].copy_from_slice(&b[ls + j * ldb..ls + min_l + j * ldb]); }
        // the triangle of the block by rows: zeros on the other side, ones on a unit diagonal
        let mut ta = vec![0.0f64; min_l * min_l];
        for i in 0..min_l {
            for l in 0..min_l {
                ta[i * min_l + l] = if l == i { if unit { 1.0 } else { op(ls + i, ls + l) } } else if (l > i) == up { op(ls + i, ls + l) } else { 0.0 };
            }
        }
        // the rows outside the block that it reaches
        let (r0, r1) = if up { (0, ls) } else { (ls + min_l, m) };
        let outside = |b: &mut [f64]| {
            let mut is = r0;
            while is < r1 {
                let min_i = (r1 - is).min(GEMM_P);
                let mut sa = vec![0.0f64; min_i * min_l];
                for i in 0..min_i { for l in 0..min_l { sa[i * min_l + l] = op(is + i, ls + l); } }
                gemm_kernel(min_i, n, min_l, 1.0, &sa, &sb, b, is, ldb);
                is += min_i;
            }
        };
        if up { outside(b); }
        trmm_kernel_left(min_l, n, min_l, &ta, &sb, b, ls, ldb, up);
        if !up { outside(b); }
    }
}

// ---------------------------------------------------------------------------------------------
// syrk

/// `dsyrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc)`: the triangle `uplo` of
/// `C = alpha A A' + beta C` (`trans == b'N'`, `A` of `n` rows and `k` columns) or of
/// `alpha A' A + beta C` (`b'T'`, `k` rows and `n` columns) (interface/syrk.c,
/// driver/level3/level3_syrk.c, syrk_kernel.c).
///
/// The triangle is scaled by `beta` first, column by column (set to +0 for `beta == 0`);
/// nothing more is done for `alpha == 0` or `k == 0`. Then, for each chunk of the inner
/// dimension (256 while at least 512 remain, a remainder above 256 halved), every element of
/// the triangle gets `alpha` times its sum over the chunk added: the sum in one fused
/// accumulator, then a product and a sum, as the `gemm` kernel does it. Which elements are
/// summed in the kernel's four accumulators (the rows in whole fours of a call, in the last
/// column of an odd number of columns) follows from how the driver cuts the triangle into
/// calls: rows in blocks of 512 (see `sym_row_block`), and on the diagonal squares of 32,
/// counted within each block of rows, which are formed from zero and then added. For the
/// lower triangle a call is a square on the diagonal, the rows of the block below it, or the
/// whole part to the left of a block of rows; for the upper triangle it is a square, the rows
/// of the block above it, the part to the right of a block of rows, and in the first block of
/// rows each strip of 32 columns on its own. More than 13,824 columns are not ported.
#[allow(clippy::too_many_arguments)]
pub fn dsyrk(uplo: u8, trans: u8, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if n == 0 { return; }
    assert!(n <= GEMM_R, "fast_openblas::v039::level3::dsyrk: an order above {GEMM_R} is not ported");
    let (upper, tr) = (uplo == b'U', trans != b'N');
    if beta != 1.0 {
        for j in 0..n {
            if upper { dscal(j + 1, beta, &mut c[j * ldc..j * ldc + j + 1], 1); } else { dscal(n - j, beta, &mut c[j * ldc + j..j * ldc + n], 1); }
        }
    }
    if k == 0 || alpha == 0.0 { return; }
    let mut ls = 0;
    while ls < k {
        let mut min_l = k - ls;
        if min_l >= 2 * GEMM_Q { min_l = GEMM_Q; } else if min_l > GEMM_Q { min_l = (min_l + 1) / 2; }
        // the chunk of A by rows of the product
        let mut p = vec![0.0f64; n * min_l];
        for i in 0..n { for l in 0..min_l { p[i * min_l + l] = if tr { a[ls + l + i * lda] } else { a[i + (ls + l) * lda] }; } }
        let at = |i: usize| &p[i * min_l..];
        // the square of order nn on the diagonal at d: formed from zero, then its triangle added
        let square = |c: &mut [f64], d: usize, nn: usize| {
            let mut sub = vec![0.0f64; nn * nn];
            gemm_kernel(nn, nn, min_l, alpha, at(d), at(d), &mut sub, 0, nn);
            for j in 0..nn {
                let (i0, i1) = if upper { (0, j + 1) } else { (j, nn) };
                for i in i0..i1 { c[d + i + (d + j) * ldc] += sub[i + j * nn]; }
            }
        };
        let mut is = 0;
        while is < n {
            let min_i = sym_row_block(n - is);
            if !upper {
                let mut lp = 0;
                while lp < min_i {
                    let nn = (min_i - lp).min(32);
                    square(c, is + lp, nn);
                    gemm_kernel(min_i - lp - nn, nn, min_l, alpha, at(is + lp + nn), at(is + lp), c, is + lp + nn + (is + lp) * ldc, ldc);
                    lp += nn;
                }
                gemm_kernel(min_i, is, min_l, alpha, at(is), &p, c, is, ldc);
            } else if is == 0 {
                // the first block of rows: the columns in strips of 32
                let mut jjs = 0;
                while jjs < n {
                    let nn = (n - jjs).min(32);
                    if jjs >= min_i {
                        gemm_kernel(min_i, nn, min_l, alpha, &p, at(jjs), c, jjs * ldc, ldc);
                    } else {
                        let sq = nn.min(min_i - jjs);
                        gemm_kernel(min_i, nn - sq, min_l, alpha, &p, at(jjs + sq), c, (jjs + sq) * ldc, ldc);
                        gemm_kernel(jjs, sq, min_l, alpha, &p, at(jjs), c, jjs * ldc, ldc);
                        square(c, jjs, sq);
                    }
                    jjs += nn;
                }
            } else {
                gemm_kernel(min_i, n - is - min_i, min_l, alpha, at(is), at(is + min_i), c, is + (is + min_i) * ldc, ldc);
                let mut lp = 0;
                while lp < min_i {
                    let nn = (min_i - lp).min(32);
                    gemm_kernel(lp, nn, min_l, alpha, at(is), at(is + lp), c, is + (is + lp) * ldc, ldc);
                    square(c, is + lp, nn);
                    lp += nn;
                }
            }
            is += min_i;
        }
        ls += min_l;
    }
}

// ---------------------------------------------------------------------------------------------
// level 2

/// The elements `0, inc, 2 inc, ...` of a vector, as the level-2 drivers copy them.
fn gather(n: usize, x: &[f64], inc: usize) -> Vec<f64> { (0..n).map(|i| x[i * inc]).collect() }

/// `dsyr(uplo, n, alpha, x, incx, A, lda)`: `A += alpha x x'` in the triangle `uplo`
/// (interface/syr.c, driver/level2/syr_k.c). Column `i` of the triangle (from the top to the
/// diagonal for `b'U'`, from the diagonal down for `b'L'`) gets `alpha x[i]` times the same
/// part of `x`, as the library's `axpy` kernel does it (fused for the first whole sixteen
/// elements, a product and a sum for the rest). A column whose `x[i]` is zero is left as it
/// is, and nothing is done for `alpha == 0`. The step `incx` is positive.
pub fn dsyr(uplo: u8, n: usize, alpha: f64, x: &[f64], incx: usize, a: &mut [f64], lda: usize) {
    if n == 0 || alpha == 0.0 { return; }
    let xs = gather(n, x, incx);
    for i in 0..n {
        if xs[i] == 0.0 { continue; }
        if uplo == b'U' { daxpy_k(i + 1, alpha * xs[i], &xs, 1, &mut a[i * lda..i * lda + i + 1], 1); } else { daxpy_k(n - i, alpha * xs[i], &xs[i..], 1, &mut a[i * lda + i..i * lda + n], 1); }
    }
}

/// `dsyr2(uplo, n, alpha, x, incx, y, incy, A, lda)`: `A += alpha x y' + alpha y x'` in the
/// triangle `uplo` (interface/syr2.c, driver/level2/syr2_k.c). Column `i` of the triangle gets
/// `alpha x[i]` times its part of `y` and then `alpha y[i]` times its part of `x`, each as the
/// library's `axpy` kernel does it; nothing is done for `alpha == 0`. With `b'L'` and both
/// steps 1 it is [`super::dsyr2_lower`]. The steps are positive.
#[allow(clippy::too_many_arguments)]
pub fn dsyr2(uplo: u8, n: usize, alpha: f64, x: &[f64], incx: usize, y: &[f64], incy: usize, a: &mut [f64], lda: usize) {
    if n == 0 || alpha == 0.0 { return; }
    let (xs, ys) = (gather(n, x, incx), gather(n, y, incy));
    for i in 0..n {
        let (r0, len) = if uplo == b'U' { (0, i + 1) } else { (i, n - i) };
        let col = &mut a[i * lda + r0..i * lda + r0 + len];
        daxpy_k(len, alpha * xs[i], &ys[r0..], 1, col, 1);
        daxpy_k(len, alpha * ys[i], &xs[r0..], 1, col, 1);
    }
}

/// `dtrsv(uplo, trans, diag, n, A, lda, x, incx)`: solve `op(A) x = b` in place, for a
/// triangular `A` (interface/trsv.c, driver/level2/trsv_L.c and trsv_U.c). In blocks of 64,
/// from the top when `op(A)` is lower and from the bottom when it is upper. Without
/// transposition a block is solved column by column (an element divided by its diagonal
/// element, then the rest of the block's part of `x` less it times the column, by the `axpy`
/// kernel), and the part of `x` not yet solved then loses the product with the block's
/// columns (the kernel of `dgemv` without transposition). With transposition the block's
/// part of `x` first loses the product with the part already solved (the kernel of `dgemv`
/// with transposition, which in this version is not the one of 0.3.34: see
/// [`super::dgemv`]), and each element then loses a `dot` with the block's solved elements
/// and is divided. With a step other than 1 the vector is copied, solved and copied back.
#[allow(clippy::too_many_arguments)]
pub fn dtrsv(uplo: u8, trans: u8, diag: u8, n: usize, a: &[f64], lda: usize, x: &mut [f64], incx: usize) {
    if n == 0 { return; }
    if incx != 1 {
        let mut xs = gather(n, x, incx);
        dtrsv(uplo, trans, diag, n, a, lda, &mut xs, 1);
        for i in 0..n { x[i * incx] = xs[i]; }
        return;
    }
    let (upper, tr, unit) = (uplo == b'U', trans != b'N', diag == b'U');
    if upper == tr {
        // lower without transposition, upper with it: from the top
        let mut is = 0;
        while is < n {
            let min_i = (n - is).min(DTB_ENTRIES);
            if tr && is > 0 {
                let (head, tail) = x.split_at_mut(is);
                dgemv_t(is, min_i, -1.0, &a[is * lda..], lda, head, tail);
            }
            for i in 0..min_i {
                let d = is + i;
                if tr && i > 0 { x[d] -= ddot(i, &a[is + d * lda..], 1, &x[is..], 1); }
                if !unit { x[d] /= a[d + d * lda]; }
                if !tr && i < min_i - 1 {
                    let len = min_i - i - 1;
                    let (head, tail) = x.split_at_mut(d + 1);
                    daxpy_k(len, -head[d], &a[d + 1 + d * lda..], 1, &mut tail[..len], 1);
                }
            }
            if !tr && n - is > min_i {
                let (head, tail) = x.split_at_mut(is + min_i);
                dgemv_n(n - is - min_i, min_i, -1.0, &a[is + min_i + is * lda..], lda, &head[is..], tail);
            }
            is += DTB_ENTRIES;
        }
    } else {
        // upper without transposition, lower with it: from the bottom
        let mut is = n;
        while is > 0 {
            let min_i = is.min(DTB_ENTRIES);
            if tr && n > is {
                let (head, tail) = x.split_at_mut(is);
                dgemv_t(n - is, min_i, -1.0, &a[is + (is - min_i) * lda..], lda, tail, &mut head[is - min_i..]);
            }
            for i in 0..min_i {
                let d = is - i - 1;
                if tr && i > 0 { x[d] -= ddot(i, &a[d + 1 + d * lda..], 1, &x[d + 1..], 1); }
                if !unit { x[d] /= a[d + d * lda]; }
                if !tr && i < min_i - 1 {
                    let len = min_i - i - 1;
                    let (head, tail) = x.split_at_mut(d);
                    daxpy_k(len, -tail[0], &a[d - len + d * lda..], 1, &mut head[d - len..], 1);
                }
            }
            if !tr && is > min_i {
                let (head, tail) = x.split_at_mut(is - min_i);
                dgemv_n(is - min_i, min_i, -1.0, &a[(is - min_i) * lda..], lda, &tail[..min_i], head);
            }
            is = is.saturating_sub(DTB_ENTRIES);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// level 1

/// `dswap(n, x, incx, y, incy)`: the elements of the two vectors exchanged
/// (kernel/x86_64/swap_sse2.S; no arithmetic). The steps are positive.
pub fn dswap(n: usize, x: &mut [f64], incx: usize, y: &mut [f64], incy: usize) {
    for i in 0..n { std::mem::swap(&mut x[i * incx], &mut y[i * incy]); }
}

/// `idamax(n, x, incx)`: the place, counted from 1, of the first element of largest absolute
/// value; 0 for `n == 0` or `incx == 0` (interface/imax.c, kernel/x86_64/iamax_sse2.S). The
/// kernel first takes the largest absolute value and then looks for the first element equal
/// to it, so that zeros of either sign are equal and of several equal largest values the
/// first is named.
///
/// A NaN among the elements is refused (a panic): the library then gives an answer that
/// depends on where the array lies in memory. Its vector code compares elements pairwise in
/// lanes that follow from the address modulo 16, a NaN makes a lane forget what it has seen,
/// and the place returned is that of whatever the lanes are left with, or `n` when that is
/// the NaN itself. That has no value that follows from the arguments.
pub fn idamax(n: usize, x: &[f64], incx: usize) -> usize {
    if n == 0 || incx == 0 { return 0; }
    let mut best = 0;
    for i in 0..n {
        let v = x[i * incx].abs();
        assert!(!v.is_nan(), "fast_openblas::v039::level3::idamax: a NaN at element {}: the library's answer then depends on the alignment of the array", i + 1);
        if v > x[best * incx].abs() { best = i; }
    }
    best + 1
}
