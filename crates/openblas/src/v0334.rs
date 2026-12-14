// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! OpenBLAS 0.3.34 with the kernels of its Haswell and Zen cores (the two give the same
//! bits), one thread: the routines that R, Armadillo and SuperLU call when they are linked to
//! it, each in its order of operations.
//!
//! What decides the bits of a routine is which parts of it are written as vector assembly
//! with fused multiply-adds and which are C compiled without them (the library's build does
//! not contract a product and a sum), in which order the partial sums are folded, and how a
//! routine cuts its work into blocks. Each function below says what it follows. The answer
//! key is `tests/fixtures/v0334_*.txt`, made by `validation/openblas/make_key_v0334.sh` from
//! the library itself.
//!
//! With more than one thread OpenBLAS splits long vectors and large products between the
//! threads and adds the parts, which gives other last bits; these functions are the result
//! of one thread (`OPENBLAS_NUM_THREADS=1`), and of any number of threads for the small
//! problems the library does not split (vectors of at most 10,000 elements for `dot`).
use fast_base::f80::F80;

pub mod arma156;
pub mod lapack;

pub use crate::v0330::sdot_haswell as sdot;

#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

/// `ddot(n, x, incx, y, incy)` (kernel/x86_64/ddot.c with ddot_microk_haswell-2.c).
///
/// With both steps 1: the first `n & -16` elements in four accumulators of four doubles with
/// fused multiply-adds, folded (upper half onto lower half, 0+1, 2+3, their sum, the two
/// lanes); the rest added one product after the other. With another step: two accumulators,
/// `temp1 += m1 + m3` and `temp2 += m2 + m4` over groups of four products.
pub fn ddot(n: usize, x: &[f64], incx: usize, y: &[f64], incy: usize) -> f64 {
    if n == 0 { return 0.0; }
    if incx == 1 && incy == 1 {
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::hw_fma() {
            // SAFETY: the processor has the features; the slices hold n elements
            return unsafe { ddot_unit_avx2(&x[..n], &y[..n]) };
        }
        let n1 = n & !15;
        let mut dot = 0.0f64;
        if n1 > 0 {
            let mut acc = [[0.0f64; 4]; 4];
            let mut i = 0;
            while i < n1 {
                for (a, lanes) in acc.iter_mut().enumerate() {
                    let o = i + 4 * a;
                    for (l, v) in lanes.iter_mut().enumerate() { *v = fma(x[o + l], y[o + l], *v); }
                }
                i += 16;
            }
            let mut t = [[0.0f64; 2]; 4];
            for a in 0..4 { for l in 0..2 { t[a][l] = acc[a][l] + acc[a][l + 2]; } }
            let w0 = (t[0][0] + t[1][0]) + (t[2][0] + t[3][0]);
            let w1 = (t[0][1] + t[1][1]) + (t[2][1] + t[3][1]);
            dot = w0 + w1;
        }
        for i in n1..n { dot += y[i] * x[i]; }
        return dot;
    }
    let (mut t1, mut t2) = (0.0f64, 0.0f64);
    let n1 = n & !3;
    let (mut ix, mut iy, mut i) = (0, 0, 0);
    while i < n1 {
        let m1 = y[iy] * x[ix];
        let m2 = y[iy + incy] * x[ix + incx];
        let m3 = y[iy + 2 * incy] * x[ix + 2 * incx];
        let m4 = y[iy + 3 * incy] * x[ix + 3 * incx];
        ix += 4 * incx; iy += 4 * incy;
        t1 += m1 + m3;
        t2 += m2 + m4;
        i += 4;
    }
    while i < n { t1 += y[iy] * x[ix]; ix += incx; iy += incy; i += 1; }
    t1 + t2
}

/// The unit-step [`ddot`] with the four accumulators as four registers: the same operations
/// in the same order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ddot_unit_avx2(x: &[f64], y: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = x.len();
    let n1 = n & !15;
    let (px, py) = (x.as_ptr(), y.as_ptr());
    let z = _mm256_setzero_pd();
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let mut i = 0;
    while i < n1 {
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(px.add(i)), _mm256_loadu_pd(py.add(i)), a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(px.add(i + 4)), _mm256_loadu_pd(py.add(i + 4)), a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(px.add(i + 8)), _mm256_loadu_pd(py.add(i + 8)), a2);
        a3 = _mm256_fmadd_pd(_mm256_loadu_pd(px.add(i + 12)), _mm256_loadu_pd(py.add(i + 12)), a3);
        i += 16;
    }
    // the upper half of each onto its lower half, then (0 + 1) + (2 + 3), then the two lanes
    let t0 = _mm_add_pd(_mm256_castpd256_pd128(a0), _mm256_extractf128_pd(a0, 1));
    let t1 = _mm_add_pd(_mm256_castpd256_pd128(a1), _mm256_extractf128_pd(a1, 1));
    let t2 = _mm_add_pd(_mm256_castpd256_pd128(a2), _mm256_extractf128_pd(a2, 1));
    let t3 = _mm_add_pd(_mm256_castpd256_pd128(a3), _mm256_extractf128_pd(a3, 1));
    let w = _mm_add_pd(_mm_add_pd(t0, t1), _mm_add_pd(t2, t3));
    let mut dot = _mm_cvtsd_f64(w) + _mm_cvtsd_f64(_mm_unpackhi_pd(w, w));
    for i in n1..n { dot += y[i] * x[i]; }
    dot
}

/// The unit-step kernel of [`daxpy`], four elements to a register: the same operations.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn daxpy_unit_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let n1 = n & !15;
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let al = _mm256_set1_pd(alpha);
    let mut i = 0;
    while i < n1 {
        _mm256_storeu_pd(py.add(i), _mm256_fmadd_pd(al, _mm256_loadu_pd(px.add(i)), _mm256_loadu_pd(py.add(i))));
        i += 4;
    }
    for i in n1..n { y[i] += alpha * x[i]; }
}

/// `daxpy(n, alpha, x, incx, y, incy)`: `y += alpha * x` (kernel/x86_64/daxpy.c with
/// daxpy_microk_haswell-2.c). With both steps 1 the first `n & -16` elements with a fused
/// multiply-add, the rest with a product and a sum; with another step always the latter.
/// The interface returns at once for `alpha == 0`.
pub fn daxpy(n: usize, alpha: f64, x: &[f64], incx: usize, y: &mut [f64], incy: usize) {
    if n == 0 || alpha == 0.0 { return; }
    daxpy_k(n, alpha, x, incx, y, incy)
}

/// The kernel behind [`daxpy`], as the other routines of the library call it: also for
/// `alpha == 0`.
pub(crate) fn daxpy_k(n: usize, alpha: f64, x: &[f64], incx: usize, y: &mut [f64], incy: usize) {
    if n == 0 { return; }
    if incx == 1 && incy == 1 {
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::hw_fma() {
            // SAFETY: the processor has the features; the slices hold n elements
            unsafe { daxpy_unit_avx2(alpha, &x[..n], &mut y[..n]) };
            return;
        }
        let n1 = n & !15;
        for i in 0..n1 { y[i] = fma(alpha, x[i], y[i]); }
        for i in n1..n { y[i] += alpha * x[i]; }
        return;
    }
    let (mut ix, mut iy) = (0, 0);
    for _ in 0..n { y[iy] += alpha * x[ix]; ix += incx; iy += incy; }
}

/// `dscal(n, alpha, x, incx)`: every element times `alpha` (also for `alpha == 0`, so that a
/// NaN stays one); nothing is done for `alpha == 1`.
pub fn dscal(n: usize, alpha: f64, x: &mut [f64], incx: usize) {
    if n == 0 || incx == 0 || alpha == 1.0 { return; }
    let mut ix = 0;
    for _ in 0..n { x[ix] *= alpha; ix += incx; }
}

/// `dnrm2(n, x, incx)` (kernel/x86_64/nrm2.S): the squares are summed on the x87 unit, in
/// 80-bit arithmetic, in four accumulators (element i goes to accumulator i mod 4 while whole
/// groups of eight last, the last `n mod 8` elements go to the first); the four are added as
/// ((a2 + a0) + a1) + a3, and the square root is taken in 80 bits and rounded to double.
/// There is no scaling: the squares do not overflow in 80 bits.
///
/// On x86-64 this runs on the x87 unit itself, with the kernel's instructions and the control
/// word set to 0x037f (64-bit precision, to nearest, as Linux starts a process) for the loop
/// and restored after it (since 0.23.0); elsewhere, and inside [`crate::with_portable_path`],
/// the same arithmetic in integers (`F80`). The operations are exact IEEE ones (`fld`, `fmul`,
/// `fadd`, `fsqrt`, the store to double), so the two give the same bits.
pub fn dnrm2(n: usize, x: &[f64], incx: usize) -> f64 {
    if n == 0 || incx == 0 { return 0.0; }
    #[cfg(target_arch = "x86_64")]
    if crate::hw_x87() { return dnrm2_x87(n, x, incx); }
    dnrm2_f80(n, x, incx)
}

/// [`dnrm2`] in integer arithmetic (`n > 0`, `incx > 0`).
fn dnrm2_f80(n: usize, x: &[f64], incx: usize) -> f64 {
    let mut acc = [F80::from_f64(0.0); 4];
    let sq = |v: f64| { let e = F80::from_f64(v); e.mul_x87(e) };
    let n8 = n & !7;
    let mut ix = 0;
    for i in 0..n8 { acc[i & 3] = acc[i & 3].add(sq(x[ix])); ix += incx; }
    for _ in n8..n { acc[0] = acc[0].add(sq(x[ix])); ix += incx; }
    let s = acc[2].add(acc[0]).add(acc[1]);
    acc[3].add(s).sqrt().to_f64()
}

/// [`dnrm2`] on the x87 unit (`n > 0`, `incx > 0`): the loops of kernel/x86_64/nrm2.S, the
/// four accumulators on the register stack, one loop for every step (the kernel's loops for a
/// step of 1 and for another differ in their addressing only).
#[cfg(target_arch = "x86_64")]
fn dnrm2_x87(n: usize, x: &[f64], incx: usize) -> f64 {
    use std::arch::asm;
    assert!((n - 1).checked_mul(incx).is_some_and(|last| last < x.len()), "dnrm2: x holds fewer than 1 + (n - 1) * incx elements");
    let mut out = 0.0f64;
    let (mut saved, cw) = (0u16, 0x037fu16);
    // SAFETY: reads the n doubles x[k * incx] (checked above) and writes out; the register
    // stack is empty again at the end, and the control word is restored.
    unsafe {
        asm!(
            "fnstcw word ptr [{sv}]",
            "fldcw word ptr [{cw}]",
            "fldz",
            "fldz",
            "fldz",
            "fldz",
            "test {g}, {g}",
            "jz 3f",
            "2:",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "faddp st(7), st(0)",
            "faddp st(5), st(0)",
            "faddp st(3), st(0)",
            "faddp st(1), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "faddp st(7), st(0)",
            "faddp st(5), st(0)",
            "faddp st(3), st(0)",
            "faddp st(1), st(0)",
            "dec {g}",
            "jnz 2b",
            "3:",
            "test {t}, {t}",
            "jz 5f",
            "4:",
            "fld qword ptr [{p}]", "add {p}, {s}", "fmul st(0), st(0)",
            "faddp st(1), st(0)",
            "dec {t}",
            "jnz 4b",
            "5:",
            "faddp st(2), st(0)",
            "faddp st(1), st(0)",
            "faddp st(1), st(0)",
            "fsqrt",
            "fstp qword ptr [{o}]",
            "fldcw word ptr [{sv}]",
            p = inout(reg) x.as_ptr() => _,
            s = in(reg) incx * 8,
            g = inout(reg) n >> 3 => _,
            t = inout(reg) n & 7 => _,
            o = in(reg) &mut out as *mut f64,
            sv = in(reg) &mut saved as *mut u16,
            cw = in(reg) &cw as *const u16,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack),
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------
// gemv

/// The row blocks of the gemv kernels: at most `nbmax` rows each (a multiple of four), over
/// the first `m & -4` rows, as (first row, rows).
#[inline(always)]
pub(crate) fn row_blocks(m: usize, nbmax: usize) -> RowBlocks {
    let m3 = m & 3;
    RowBlocks { m1: (m & !3) as isize, m2: (m & (nbmax - 1)) - m3, nb: nbmax, nbmax, r0: 0, done: false }
}

pub(crate) struct RowBlocks { m1: isize, m2: usize, nb: usize, nbmax: usize, r0: usize, done: bool }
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

macro_rules! gemv_impl {
    ($t:ty, $gemv:ident, $gemv_n:ident, $gemv_t:ident, $tail_n:ident, $tail_t:ident, $fused:expr) => {
        /// The last `m & 3` rows of `y += alpha * A x`: a sum over the columns for each row, with
        /// a product and a sum per term, in pairs of terms when the matrix has exactly these rows.
        #[inline(always)]
        fn $tail_n(m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], y: &mut [$t]) {
            let m3 = m & 3;
            if m3 == 0 { return; }
            let r0 = m - m3;
            let at = |r: usize, j: usize| a[r0 + r + j * lda];
            for r in 0..m3 {
                let mut temp: $t = 0.0;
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

        /// The last `m & 3` rows of `y += alpha * A' x`.
        #[inline(always)]
        fn $tail_t(m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], y: &mut [$t]) {
            let m3 = m & 3;
            if m3 == 0 { return; }
            let r0 = m - m3;
            let xt = [x[r0] * alpha, if m3 > 1 { x[r0 + 1] * alpha } else { 0.0 }, if m3 > 2 { x[r0 + 2] * alpha } else { 0.0 }];
            for j in 0..n {
                let c = &a[r0 + j * lda..];
                if $fused {
                    // this file of the library is compiled with contraction: the first product of
                    // a sum is fused with the sum, the second is not, the third is fused again
                    // with three rows the compiler's vector code fuses the first two products the
                    // other way round in some places: in the whole groups of four columns except a
                    // last odd group (when the matrix has more than these three rows), and in the
                    // first two of two or three columns left over
                    let groups = n >> 2;
                    let swapped = if j < (n & !3) { lda != 3 && !(groups & 1 == 1 && (j >> 2) == groups - 1) } else { n & 3 >= 2 && j - (n & !3) < 2 };
                    match m3 {
                        3 if swapped => y[j] += c[2].mul_add(xt[2], c[1].mul_add(xt[1], c[0] * xt[0])),
                        3 => y[j] += c[2].mul_add(xt[2], c[0].mul_add(xt[0], c[1] * xt[1])),
                        2 => y[j] += c[0].mul_add(xt[0], c[1] * xt[1]),
                        _ => y[j] = c[0].mul_add(xt[0], y[j]),
                    }
                } else {
                    match m3 {
                        3 => y[j] += c[0] * xt[0] + c[1] * xt[1] + c[2] * xt[2],
                        2 => y[j] += c[0] * xt[0] + c[1] * xt[1],
                        _ => y[j] += c[0] * xt[0],
                    }
                }
            }
        }

        /// `gemv(trans, m, n, alpha, A, lda, x, 1, beta, y, 1)` through the interface: `y` is
        /// scaled by `beta` first (set to zero for `beta == 0`), nothing more is done for
        /// `alpha == 0`. `trans` is `b'N'` or `b'T'`.
        pub fn $gemv(trans: u8, m: usize, n: usize, alpha: $t, a: &[$t], lda: usize, x: &[$t], beta: $t, y: &mut [$t]) {
            if m == 0 || n == 0 { return; }
            let leny = if trans == b'N' { m } else { n };
            if beta != 1.0 {
                if beta == 0.0 { for v in y[..leny].iter_mut() { *v = 0.0; } } else { for v in y[..leny].iter_mut() { *v *= beta; } }
            }
            if alpha == 0.0 { return; }
            if trans == b'N' { $gemv_n(m, n, alpha, a, lda, x, y) } else { $gemv_t(m, n, alpha, a, lda, x, y) }
        }
    };
}

gemv_impl!(f64, dgemv, dgemv_n, dgemv_t, dtail_n, dtail_t, true);
gemv_impl!(f32, sgemv, sgemv_n, sgemv_t, stail_n, stail_t, false);

dispatch! {
    /// `y += alpha * A x` (kernel/x86_64/dgemv_n_4.c with dgemv_n_microk_haswell-4.c). Rows in
    /// fours: the columns four at a time, `y += alpha * ((a0 x0 + a2 x2) + (a1 x1 + a3 x3))` with
    /// the second product of each bracket and the last step fused; then two columns
    /// (`y += alpha * (a0 x0 + a1 x1)`, the last step fused), then one (`y += a * (x alpha)`).
    pub(crate) fn dgemv_n = dgemv_n_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemv_n_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    // Each row's sum is a chain over the groups of columns in their order; the rows are
    // independent, so the groups are taken one after the other over a chunk of rows (whose
    // part of `y` stays in the cache), each over all rows of the chunk, which the compiler
    // turns into vector code. Every row sees the same operations in the same order. Which of
    // two NaNs comes out of an operation depends on how the compiler placed its operands:
    // where a NaN comes out, the rows are computed again by the released code.
    let mb = m & !3;
    let n4 = n & !3;
    let mut r0 = 0;
    let mut save = [0.0f64; 512];
    while r0 < mb {
        let r1 = (r0 + 512).min(mb);
        let len = r1 - r0;
        let yc = &mut y[r0..r1];
        save[..len].copy_from_slice(yc);
        let col = |j: usize| &a[r0 + j * lda..r0 + j * lda + len];
        let mut j = 0;
        while j < n4 {
            let (a0, a1, a2, a3) = (col(j), col(j + 1), col(j + 2), col(j + 3));
            let (x0, x1, x2, x3) = (x[j], x[j + 1], x[j + 2], x[j + 3]);
            for i in 0..len {
                let t4 = fma(a2[i], x2, a0[i] * x0);
                let t5 = fma(a3[i], x3, a1[i] * x1);
                yc[i] = fma(alpha, t5 + t4, yc[i]);
            }
            j += 4;
        }
        if n & 2 != 0 {
            let (a0, a1, x0, x1) = (col(j), col(j + 1), x[j], x[j + 1]);
            for i in 0..len { yc[i] = fma(alpha, a1[i] * x1 + a0[i] * x0, yc[i]); }
            j += 2;
        }
        if n & 1 != 0 {
            let (a0, xa) = (col(j), x[j] * alpha);
            for i in 0..len { yc[i] += a0[i] * xa; }
        }
        if yc.iter().any(|v| v.is_nan()) {
            yc.copy_from_slice(&save[..len]);
            dgemv_n_rows_released(r0, r1, n, alpha, a, lda, x, y);
        }
        r0 = r1;
    }
    dtail_n(m, n, alpha, a, lda, x, y);
}

/// Rows `r0..r1` of [`dgemv_n`] as the released code computed them: each row's chain over
/// the columns, one row after the other.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemv_n_rows_released(r0: usize, r1: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
    let n4 = n & !3;
    for i in r0..r1 {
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
}

dispatch! {
    /// `y += alpha * A' x` (kernel/x86_64/dgemv_t_4.c with dgemv_t_microk_haswell-4.c). The rows
    /// in blocks of at most 2048; within a block each column's dot product with `x` in four
    /// accumulators by row modulo four (fused for the columns taken four at a time, a product and
    /// a sum for the last one to three columns, where two columns use two accumulators), folded
    /// as (0 + 2) + (1 + 3), times `alpha`, added to `y` (fused for those last columns: the C
    /// code of this file is compiled with contraction, see also the last rows).
    fn dgemv_t = dgemv_t_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemv_t_impl(m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], y: &mut [f64]) {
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
                y[jj] = fma(acc[0] + acc[1], alpha, y[jj]);
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f64; 4];
            for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
            y[j] = fma((acc[0] + acc[2]) + (acc[1] + acc[3]), alpha, y[j]);
        }
    }
    dtail_t(m, n, alpha, a, lda, x, y);
}

dispatch! {
    /// `y += alpha * A x` in single precision (kernel/x86_64/sgemv_n_4.c with
    /// sgemv_n_microk_haswell-4.c). The rows in blocks of at most 4096. The first `nb & 12` rows
    /// of a block take the columns of a group in two fused chains (even and odd columns) and
    /// then `y + (chains) * alpha` with a product and a sum; the other rows take one fused chain
    /// over the group and a fused `y += alpha * chain`. Groups of eight columns, then four, then
    /// two (`(y + a0 (x0 alpha)) + a1 (x1 alpha)`), then one.
    fn sgemv_n = sgemv_n_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sgemv_n_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    let n8 = n & !7;
    for (r0, nb) in row_blocks(m, 4096) {
        let head = nb & 12;
        for ii in 0..nb {
            let i = r0 + ii;
            let at = |j: usize| a[i + j * lda];
            let mut yi = y[i];
            let mut j = 0;
            let group = |j: usize, w: usize, yi: f32| -> f32 {
                if ii < head {
                    let (mut t4, mut t5) = (0.0f32, 0.0f32);
                    let mut k = 0;
                    while k < w { t4 = at(j + k).mul_add(x[j + k], t4); t5 = at(j + k + 1).mul_add(x[j + k + 1], t5); k += 2; }
                    yi + (t5 + t4) * alpha
                } else {
                    let mut acc = 0.0f32;
                    for k in 0..w { acc = at(j + k).mul_add(x[j + k], acc); }
                    alpha.mul_add(acc, yi)
                }
            };
            while j < n8 { yi = group(j, 8, yi); j += 8; }
            if n & 4 != 0 { yi = group(j, 4, yi); j += 4; }
            if n & 2 != 0 { yi = (yi + at(j) * (x[j] * alpha)) + at(j + 1) * (x[j + 1] * alpha); j += 2; }
            if n & 1 != 0 { yi += at(j) * (x[j] * alpha); }
            y[i] = yi;
        }
    }
    stail_n(m, n, alpha, a, lda, x, y);
}

dispatch! {
    /// `y += alpha * A' x` in single precision (kernel/x86_64/sgemv_t_4.c with
    /// sgemv_t_microk_haswell-4.c). The rows in blocks of at most 4096; a block's first `nb & 4`
    /// rows go to the first four of a column's accumulators, the rows after them to eight
    /// accumulators in turn (fused, for the columns taken four at a time; the last one to three
    /// columns use four accumulators with a product and a sum, the very last column two sets of
    /// four in turn).
    fn sgemv_t = sgemv_t_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sgemv_t_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 4096) {
        let q = nb & 4;
        for j in 0..n4 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let mut acc = [0.0f32; 8];
            for i in 0..q { acc[i] = c[i].mul_add(x[r0 + i], acc[i]); }
            for i in q..nb { let l = (i - q) & 7; acc[l] = c[i].mul_add(x[r0 + i], acc[l]); }
            let h = [acc[0] + acc[4], acc[1] + acc[5], acc[2] + acc[6], acc[3] + acc[7]];
            y[j] += ((h[0] + h[1]) + (h[2] + h[3])) * alpha;
        }
        let mut j = n4;
        if n & 2 != 0 {
            for jj in j..j + 2 {
                let c = &a[r0 + jj * lda..r0 + jj * lda + nb];
                let mut acc = [0.0f32; 4];
                for i in 0..nb { acc[i & 3] += c[i] * x[r0 + i]; }
                y[jj] += ((acc[0] + acc[1]) + (acc[2] + acc[3])) * alpha;
            }
            j += 2;
        }
        if n & 1 != 0 {
            let c = &a[r0 + j * lda..r0 + j * lda + nb];
            let (mut p, mut s) = ([0.0f32; 4], [0.0f32; 4]);
            for i in 0..q { p[i] += c[i] * x[r0 + i]; }
            for i in q..nb {
                let k = i - q;
                if (k >> 2) & 1 == 0 { p[k & 3] += c[i] * x[r0 + i]; } else { s[k & 3] += c[i] * x[r0 + i]; }
            }
            let h = [p[0] + s[0], p[1] + s[1], p[2] + s[2], p[3] + s[3]];
            y[j] += ((h[0] + h[1]) + (h[2] + h[3])) * alpha;
        }
    }
    stail_t(m, n, alpha, a, lda, x, y);
}

// ---------------------------------------------------------------------------------------------
// gemm

/// The chunks into which the level-3 driver (driver/level3/level3.c) cuts the inner dimension
/// `k`, as (first, length): `q` at a time while at least `2 q` remain; a remainder between `q`
/// and `2 q` is halved (rounded up to a multiple of `unroll`).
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

/// The row blocks of the level-3 driver: `p` rows at a time while at least `2 p` remain; a
/// remainder between `p` and `2 p` is halved (rounded up to a multiple of `unroll`).
fn row_chunks(m: usize, p: usize, unroll: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut is = 0;
    while is < m {
        let mut min_i = m - is;
        if min_i >= 2 * p { min_i = p; } else if min_i > p { min_i = ((min_i / 2 + unroll - 1) / unroll) * unroll; }
        v.push((is, min_i));
        is += min_i;
    }
    v
}

fn beta_step<T: Copy + PartialEq + std::ops::MulAssign + From<f32>>(m: usize, n: usize, beta: T, c: &mut [T], ldc: usize) {
    if beta == T::from(1.0) { return; }
    for j in 0..n {
        let col = &mut c[j * ldc..j * ldc + m];
        if beta == T::from(0.0) { for v in col.iter_mut() { *v = T::from(0.0); } } else { for v in col.iter_mut() { *v *= beta; } }
    }
}

dispatch! {
    /// `dgemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)`:
    /// `C = alpha op(A) op(B) + beta C`, with one thread (interface/gemm.c, driver/level3/level3.c
    /// and kernel/x86_64/dgemm_kernel_4x8_haswell.S). `C` is scaled by `beta` first (set to zero
    /// for `beta == 0`). Then, for each chunk of the inner dimension in turn, every element of
    /// the product is summed over the chunk in one accumulator with fused multiply-adds,
    /// multiplied by `alpha` and added to `C` (a product and a sum). One place differs: in the
    /// last column of an odd number of columns, the rows in whole fours use four accumulators
    /// (term l of the first `8 * (chunk / 8)` terms goes to accumulator l mod 4, the rest to the
    /// first), added as (0 + 1) + (2 + 3). `transa` and `transb` are `b'N'` or `b'T'`.
    pub fn dgemm = dgemm_impl(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemm_impl(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, beta: f64, c: &mut [f64], ldc: usize) {
    if m == 0 || n == 0 { return; }
    beta_step(m, n, beta, c, ldc);
    if k == 0 || alpha == 0.0 { return; }
    use crate::gemmk::{gemm_acc, View};
    let (ta, tb) = (transa != b'N', transb != b'N');
    // A by (row, term) and B by (column, term), from the first term of a chunk on
    let (ars, acs) = if ta { (lda, 1) } else { (1, lda) };
    let (brs, bcs) = if tb { (1, ldb) } else { (ldb, 1) };
    for (ls, min_l) in k_chunks(k, 256, 4) {
        if m * n * min_l <= 128 {
            // too small for panels to pay: the released loops (the same operations)
            dgemm_chunk_released(ta, tb, m, n, ls, min_l, alpha, a, lda, b, ldb, c, ldc, 0..m, 0..n);
            continue;
        }
        let av = View { s: &a[ls * acs..], rs: ars, cs: acs };
        let bv = View { s: &b[ls * bcs..], rs: brs, cs: bcs };
        // tiles with a NaN in their result: the released loops over them (see crate::gemmk)
        for (i0, mr, j0, nr) in gemm_acc(m, n, min_l, alpha, av, bv, c, 0, ldc) {
            dgemm_chunk_released(ta, tb, m, n, ls, min_l, alpha, a, lda, b, ldb, c, ldc, i0..i0 + mr, j0..j0 + nr);
        }
    }
}

/// The elements `rows` x `cols` of one chunk of [`dgemm`], as the released code (0.23.0 and
/// before) computed every element: its loops, restricted to the block.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dgemm_chunk_released(ta: bool, tb: bool, m: usize, n: usize, ls: usize, min_l: usize, alpha: f64, a: &[f64], lda: usize, b: &[f64], ldb: usize, c: &mut [f64], ldc: usize, rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) {
    let m4 = m & !3;
    let mut bcol = vec![0.0f64; min_l];
    let mut arow = vec![0.0f64; min_l];
    let l8 = min_l & !7;
    for j in cols {
        for l in 0..min_l { bcol[l] = if tb { b[j + (ls + l) * ldb] } else { b[ls + l + j * ldb] }; }
        let last_odd = n & 1 == 1 && j == n - 1;
        for i in rows.clone() {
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

dispatch! {
    /// `sgemm(...)`: as [`dgemm`] in single precision (kernel/x86_64/sgemm_kernel_8x4_haswell_2.c),
    /// where the last step is fused (`C = alpha * sum + C` in one operation) and the places with
    /// more than one accumulator are others. The kernel takes the columns it is given twelve at a
    /// time, then eight, four, two, one, and the rows eight at a time, then four, two, one. Two
    /// accumulators (even and odd terms of the first `8 * (chunk / 8)`, the rest to the first)
    /// are used for a group of eight rows in a block of four columns, and in a block of twelve
    /// columns with at least sixteen rows for the first group of eight rows in the left six
    /// columns and for the last group of eight rows in the left six (an even number of groups)
    /// or the right six (an odd number). The driver hands the first block of rows its columns
    /// in pieces of twelve and then of four, later blocks of rows all columns at once, so the
    /// place of a block of four columns depends on the block of rows.
    pub fn sgemm = sgemm_impl(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sgemm_impl(transa: u8, transb: u8, m: usize, n: usize, k: usize, alpha: f32, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    if m == 0 || n == 0 { return; }
    beta_step(m, n, beta, c, ldc);
    if k == 0 || alpha == 0.0 { return; }
    let (ta, tb) = (transa != b'N', transb != b'N');
    // the kind of column block each column is in: 12 (with its place in the block), 8, 4, 2 or 1
    let tile = |n0: usize, nn: usize, kinds: &mut Vec<(u8, u8)>| {
        let _ = n0;
        let mut r = nn;
        while r > 11 { for q in 0..12 { kinds.push((12, q)); } r -= 12; }
        while r > 7 { for q in 0..8 { kinds.push((8, q)); } r -= 8; }
        while r > 3 { for q in 0..4 { kinds.push((4, q)); } r -= 4; }
        while r > 1 { for q in 0..2 { kinds.push((2, q)); } r -= 2; }
        if r > 0 { kinds.push((1, 0)); }
    };
    let mut first_kinds = Vec::with_capacity(n);
    {
        let mut j = 0;
        while j < n {
            let mut min_jj = n - j;
            if min_jj >= 12 { min_jj = 12; } else if min_jj > 4 { min_jj = 4; }
            tile(j, min_jj, &mut first_kinds);
            j += min_jj;
        }
    }
    let mut later_kinds = Vec::with_capacity(n);
    tile(0, n, &mut later_kinds);
    let rows = row_chunks(m, 320, 8);
    for (ls, min_l) in k_chunks(k, 320, 8) {
        let mut bcol = vec![0.0f32; min_l];
        let mut arow = vec![0.0f32; min_l];
        let l8 = min_l & !7;
        for (bi, &(is, min_i)) in rows.iter().enumerate() {
            let kinds = if bi == 0 { &first_kinds } else { &later_kinds };
            let m8 = min_i / 8;
            for j in 0..n {
                for l in 0..min_l { bcol[l] = if tb { b[j + (ls + l) * ldb] } else { b[ls + l + j * ldb] }; }
                let (kind, place) = kinds[j];
                for ii in 0..min_i {
                    let i = is + ii;
                    let g = ii / 8;
                    let two = g < m8 && match kind {
                        4 => true,
                        12 if m8 >= 2 => if place < 6 { g == 0 || (m8 % 2 == 0 && g == m8 - 1) } else { m8 % 2 == 1 && g == m8 - 1 },
                        _ => false,
                    };
                    for l in 0..min_l { arow[l] = if ta { a[ls + l + i * lda] } else { a[i + (ls + l) * lda] }; }
                    let total = if two {
                        let (mut p, mut q) = (0.0f32, 0.0f32);
                        let mut l = 0;
                        while l < l8 { p = arow[l].mul_add(bcol[l], p); q = arow[l + 1].mul_add(bcol[l + 1], q); l += 2; }
                        for l in l8..min_l { p = arow[l].mul_add(bcol[l], p); }
                        p + q
                    } else {
                        let mut acc = 0.0f32;
                        for l in 0..min_l { acc = arow[l].mul_add(bcol[l], acc); }
                        acc
                    };
                    c[i + j * ldc] = alpha.mul_add(total, c[i + j * ldc]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// trsv

/// The block size of the level-2 triangular routines (`DTB_ENTRIES`).
const DTB: usize = 64;

/// `dtrsv(uplo, trans, diag, n, A, lda, x, 1)`: solve `op(A) x = b` in place, for a triangular
/// `A` (driver/level2/trsv_L.c and trsv_U.c). In blocks of 64: within a block column by
/// column with [`daxpy`]'s kernel (no transpose) or [`ddot`] (transpose), and the rest of the
/// matrix through the kernels of [`dgemv`] with `alpha = -1`. `uplo` is `b'U'` or `b'L'`,
/// `trans` `b'N'` or `b'T'`, `diag` `b'U'` (unit) or `b'N'`.
pub fn dtrsv(uplo: u8, trans: u8, diag: u8, n: usize, a: &[f64], lda: usize, x: &mut [f64]) {
    if n == 0 { return; }
    let unit = diag == b'U';
    let (upper, tr) = (uplo == b'U', trans != b'N');
    match (tr, upper) {
        (false, false) => {
            let mut is = 0;
            while is < n {
                let min_i = (n - is).min(DTB);
                for i in 0..min_i {
                    let d = is + i;
                    if !unit { x[d] /= a[d + d * lda]; }
                    if i < min_i - 1 {
                        let len = min_i - i - 1;
                        let (head, tail) = x.split_at_mut(d + 1);
                        daxpy_k(len, -head[d], &a[d + 1 + d * lda..d + 1 + d * lda + len], 1, &mut tail[..len], 1);
                    }
                }
                if n - is > min_i {
                    let (head, tail) = x.split_at_mut(is + min_i);
                    dgemv_n(n - is - min_i, min_i, -1.0, &a[is + min_i + is * lda..], lda, &head[is..], tail);
                }
                is += DTB;
            }
        }
        (false, true) => {
            let mut is = n;
            while is > 0 {
                let min_i = is.min(DTB);
                for i in 0..min_i {
                    let d = is - i - 1;
                    if !unit { x[d] /= a[d + d * lda]; }
                    if i < min_i - 1 {
                        let len = min_i - i - 1;
                        let (head, tail) = x.split_at_mut(d);
                        daxpy_k(len, -tail[0], &a[d - len + d * lda..d + d * lda], 1, &mut head[d - len..], 1);
                    }
                }
                if is > min_i {
                    let (head, tail) = x.split_at_mut(is - min_i);
                    dgemv_n(is - min_i, min_i, -1.0, &a[(is - min_i) * lda..], lda, &tail[..min_i], head);
                }
                is = is.saturating_sub(DTB);
            }
        }
        (true, true) => {
            let mut is = 0;
            while is < n {
                let min_i = (n - is).min(DTB);
                if is > 0 {
                    let (head, tail) = x.split_at_mut(is);
                    dgemv_t(is, min_i, -1.0, &a[is * lda..], lda, head, tail);
                }
                for i in 0..min_i {
                    let d = is + i;
                    if i > 0 { x[d] -= ddot(i, &a[is + d * lda..is + d * lda + i], 1, &x[is..is + i], 1); }
                    if !unit { x[d] /= a[d + d * lda]; }
                }
                is += DTB;
            }
        }
        (true, false) => {
            let mut is = n;
            while is > 0 {
                let min_i = is.min(DTB);
                if n > is {
                    let (head, tail) = x.split_at_mut(is);
                    dgemv_t(n - is, min_i, -1.0, &a[is + (is - min_i) * lda..], lda, tail, &mut head[is - min_i..]);
                }
                for i in 0..min_i {
                    let d = is - i - 1;
                    if i > 0 { x[d] -= ddot(i, &a[d + 1 + d * lda..d + 1 + d * lda + i], 1, &x[d + 1..d + 1 + i], 1); }
                    if !unit { x[d] /= a[d + d * lda]; }
                }
                is = is.saturating_sub(DTB);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// trsm

/// One accumulated product of the gemm kernel for `C -= A X` inside the triangular routines:
/// the terms in the order given, fused; with `four` (a group of four rows in a single column)
/// in four accumulators, as [`dgemm`] describes.
#[inline(always)]
fn chain_d(len: usize, four: bool, mut term: impl FnMut(usize) -> (f64, f64)) -> f64 {
    if four {
        let l8 = len & !7;
        let mut acc = [0.0f64; 4];
        for l in 0..l8 { let (p, q) = term(l); acc[l & 3] = fma(p, q, acc[l & 3]); }
        for l in l8..len { let (p, q) = term(l); acc[0] = fma(p, q, acc[0]); }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    } else {
        let mut acc = 0.0f64;
        for l in 0..len { let (p, q) = term(l); acc = fma(p, q, acc); }
        acc
    }
}

dispatch! {
    /// `dtrsm('L', uplo, trans, diag, m, n, alpha, A, lda, B, ldb)`: solve `op(A) X = alpha B` in
    /// place, for a triangular `A`, with one thread (driver/level3/trsm_L.c with the generic
    /// kernels kernel/generic/trsm_kernel_LT.c and trsm_kernel_LN.c and the gemm kernel).
    ///
    /// `B` is scaled by `alpha` first. The triangle is taken in diagonal blocks of 256 (from the
    /// top for a forward solve, from the bottom for a backward one). Within a block the rows go
    /// in groups of four (then two, then one; a backward solve takes the odd rows at the bottom
    /// first): a group first receives the product with the rows of the block already solved, one
    /// fused accumulator per element as in [`dgemm`] (with its four accumulators for a group of
    /// four rows in the last of an odd number of columns), and is then solved row by row, each
    /// value times the reciprocal of the diagonal element and the rows of the group after it
    /// updated with a product and a difference. After a block the rest of `B` receives the
    /// product with the block's solved rows, again as [`dgemm`] with `alpha = -1`.
    pub fn dtrsm_left = dtrsm_left_impl(uplo: u8, trans: u8, diag: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn dtrsm_left_impl(uplo: u8, trans: u8, diag: u8, m: usize, n: usize, alpha: f64, a: &[f64], lda: usize, b: &mut [f64], ldb: usize) {
    if m == 0 || n == 0 { return; }
    if alpha != 1.0 {
        beta_step(m, n, alpha, b, ldb);
        if alpha == 0.0 { return; }
    }
    let unit = diag == b'U';
    let tr = trans != b'N';
    // the element (i, l) of op(A)
    let at = |i: usize, l: usize| if tr { a[l + i * lda] } else { a[i + l * lda] };
    // forward when op(A) is lower triangular
    let forward = (uplo == b'L') != tr;
    const Q: usize = 256;
    const P: usize = 512;
    let last_odd = |j: usize| n & 1 == 1 && j == n - 1;
    // the groups of rows of a block of `len` rows, in the order the kernel takes them: (first row, rows)
    let groups = |len: usize| -> Vec<(usize, usize)> {
        let mut v = Vec::new();
        if forward {
            let mut r = 0;
            while r + 4 <= len { v.push((r, 4)); r += 4; }
            if len & 2 != 0 { v.push((r, 2)); r += 2; }
            if len & 1 != 0 { v.push((r, 1)); }
        } else {
            if len & 1 != 0 { v.push((len - 1, 1)); }
            if len & 2 != 0 { v.push(((len & !1) - 2, 2)); }
            let mut r = len & !3;
            while r >= 4 { r -= 4; v.push((r, 4)); }
        }
        v
    };
    let mut done = 0;
    while done < m {
        let min_l = (m - done).min(Q);
        let ls = if forward { done } else { m - done - min_l };
        let inv: Vec<f64> = (0..min_l).map(|d| if unit { 1.0 } else { 1.0 / at(ls + d, ls + d) }).collect();
        let gs = groups(min_l);
        for j in 0..n {
            let col = &mut b[j * ldb..j * ldb + m];
            for &(g0, r) in &gs {
                // the rows of the block already solved: before the group (forward) or after it
                let (from, len) = if forward { (0, g0) } else { (g0 + r, min_l - g0 - r) };
                if len > 0 {
                    for i in g0..g0 + r {
                        let acc = chain_d(len, r == 4 && last_odd(j), |l| (at(ls + i, ls + from + l), col[ls + from + l]));
                        col[ls + i] += -1.0 * acc;
                    }
                }
                if forward {
                    for i in g0..g0 + r {
                        let bb = col[ls + i] * inv[i];
                        col[ls + i] = bb;
                        for k in i + 1..g0 + r { col[ls + k] -= bb * at(ls + k, ls + i); }
                    }
                } else {
                    for i in (g0..g0 + r).rev() {
                        let bb = col[ls + i] * inv[i];
                        col[ls + i] = bb;
                        for k in g0..i { col[ls + k] -= bb * at(ls + k, ls + i); }
                    }
                }
            }
        }
        // the rows not yet solved receive the product with this block
        let (r_from, r_to) = if forward { (ls + min_l, m) } else { (0, ls) };
        let mut is = r_from;
        while is < r_to {
            let min_i = (r_to - is).min(P);
            let i4 = min_i & !3;
            for j in 0..n {
                let col = &mut b[j * ldb..j * ldb + m];
                for ii in 0..min_i {
                    let i = is + ii;
                    let acc = chain_d(min_l, ii < i4 && last_odd(j), |l| (at(i, ls + l), col[ls + l]));
                    col[i] += -1.0 * acc;
                }
            }
            is += min_i;
        }
        done += min_l;
    }
}

// ---------------------------------------------------------------------------------------------
// getrf, getrs, gesv

/// `idamax` as the factorisation uses it: the place of the first element of largest absolute
/// value (0-based).
fn idamax(x: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() { if v.abs() > x[best].abs() { best = i; } }
    best
}

/// Rows `k1..k2` (0-based, `k2` exclusive) of the columns `c0..c1` swapped with their pivot rows.
fn laswp(a: &mut [f64], lda: usize, c0: usize, c1: usize, k1: usize, k2: usize, ipiv: &[i32]) {
    for c in c0..c1 {
        let col = &mut a[c * lda..];
        for i in k1..k2 {
            let p = ipiv[i] as usize - 1;
            if p != i { col.swap(i, p); }
        }
    }
}

/// lapack/getf2/getf2_k.c on the columns `c0..c1` of the rows from `c0`: column by column,
/// the part above the diagonal by dot products along the rows (the strided form of [`ddot`]),
/// the part below by the kernel of [`dgemv`], the pivot the first largest element, and the
/// column below it times the reciprocal of the pivot.
fn dgetf2(a: &mut [f64], lda: usize, m: usize, c0: usize, c1: usize, ipiv: &mut [i32]) -> usize {
    let (mm, nn) = (m - c0, c1 - c0);
    let base = c0 * (lda + 1);
    let mut info = 0;
    let mut x = Vec::new();
    for j in 0..nn {
        let len = j.min(mm);
        let bcol = base + j * lda;
        for i in 0..len {
            let ip = ipiv[i + c0] as usize - 1 - c0;
            if ip != i { a.swap(bcol + i, bcol + ip); }
        }
        for i in 1..len {
            // the row i of the columns before j, against the column j above the row i
            let (left, right) = a.split_at(bcol);
            let d = ddot(i, &left[base + i..], lda, &right[..i], 1);
            a[bcol + i] -= d;
        }
        if j < mm {
            if j > 0 {
                let (left, right) = a.split_at_mut(bcol);
                x.clear();
                x.extend_from_slice(&right[..j]);
                dgemv_n(mm - j, j, -1.0, &left[base + j..], lda, &x, &mut right[j..mm]);
            }
            let jp = j + idamax(&a[bcol + j..bcol + mm]);
            ipiv[j + c0] = (jp + 1 + c0) as i32;
            let mut t = a[bcol + jp];
            if t != 0.0 {
                if t.abs() >= f64::MIN_POSITIVE {
                    t = 1.0 / t;
                    if jp != j { for c in 0..=j { a.swap(base + j + c * lda, base + jp + c * lda); } }
                    for v in a[bcol + j + 1..bcol + mm].iter_mut() { *v *= t; }
                }
            } else if info == 0 {
                info = j + 1;
            }
        }
    }
    info
}

dispatch! {
    /// The step of [`dgetrf`] after a block of `jb` columns from `d0` is factorised: the columns
    /// `t0..c1` solved against the block's unit lower triangle and the rows below updated.
    fn getrf_update = getrf_update_impl(a: &mut [f64], lda: usize, m: usize, d0: usize, jb: usize, t0: usize, c1: usize)
}

#[inline(always)]
fn getrf_update_impl(a: &mut [f64], lda: usize, m: usize, d0: usize, jb: usize, t0: usize, c1: usize) {
    let trailing = c1 - t0;
    let last_odd = |c: usize| trailing & 1 == 1 && c == c1 - 1;
    // L11 X = A12: rows of the block in fours, then two, then one
    let mut groups = Vec::new();
    let mut r = 0;
    while r + 4 <= jb { groups.push((r, 4)); r += 4; }
    if jb & 2 != 0 { groups.push((r, 2)); r += 2; }
    if jb & 1 != 0 { groups.push((r, 1)); }
    for c in t0..c1 {
        let (left, right) = a.split_at_mut(c * lda);
        let col = &mut right[..m];
        let l = |i: usize, k: usize| left[d0 + i + (d0 + k) * lda];
        for &(g0, gr) in &groups {
            if g0 > 0 {
                for i in g0..g0 + gr {
                    let acc = chain_d(g0, gr == 4 && last_odd(c), |k| (l(i, k), col[d0 + k]));
                    col[d0 + i] += -1.0 * acc;
                }
            }
            for i in g0..g0 + gr {
                let bb = col[d0 + i] * 1.0;
                col[d0 + i] = bb;
                for k in i + 1..g0 + gr { col[d0 + k] -= bb * l(k, i); }
            }
        }
        // the rows below the block: A22 -= L21 U12, in chunks of 512 rows
        let mut is = d0 + jb;
        while is < m {
            let imin = (m - is).min(512);
            let i4 = imin & !3;
            for ii in 0..imin {
                let i = is + ii;
                let acc = chain_d(jb, ii < i4 && last_odd(c), |k| (left[i + (d0 + k) * lda], col[d0 + k]));
                col[i] += -1.0 * acc;
            }
            is += imin;
        }
    }
}

fn dgetrf_range(a: &mut [f64], lda: usize, m: usize, c0: usize, c1: usize, ipiv: &mut [i32]) -> usize {
    let (mm, nn) = (m - c0, c1 - c0);
    if mm == 0 || nn == 0 { return 0; }
    let mn = mm.min(nn);
    let mut blocking = ((mn / 2 + 7) / 8) * 8;
    if blocking > 256 { blocking = 256; }
    if blocking <= 16 { return dgetf2(a, lda, m, c0, c1, ipiv); }
    let mut info = 0;
    let mut j = 0;
    while j < mn {
        let jb = (mn - j).min(blocking);
        let iinfo = dgetrf_range(a, lda, m, c0 + j, c0 + j + jb, ipiv);
        if iinfo != 0 && info == 0 { info = iinfo + j; }
        if j + jb < nn {
            let (d0, t0) = (c0 + j, c0 + j + jb);          // the diagonal block starts at row and column d0; trailing columns from t0
            laswp(a, lda, t0, c1, d0, d0 + jb, ipiv);
            getrf_update(a, lda, m, d0, jb, t0, c1);
        }
        j += blocking;
    }
    let mut j = 0;
    while j < mn {
        let jb = (mn - j).min(blocking);
        laswp(a, lda, c0 + j, c0 + j + jb, c0 + j + jb, c0 + mn, ipiv);
        j += jb;
    }
    info
}

/// `dgetrf(m, n, A, lda, ipiv, info)` with one thread (lapack/getrf/getrf_single.c): the
/// recursive factorisation `A = P L U` of OpenBLAS, which is not LAPACK's. A matrix whose
/// smaller side is at most 33 is factorised column by column (`getf2`); a larger one in blocks of half
/// its size (rounded up to a multiple of eight, at most 256), each factorised by the same
/// routine, the columns to its right solved against it as in [`dtrsm_left`] and the rest
/// updated as in [`dgemm`]. `ipiv` holds the pivot rows, counted from 1. Returns `info`.
pub fn dgetrf(m: usize, n: usize, a: &mut [f64], lda: usize, ipiv: &mut [i32]) -> usize {
    dgetrf_range(a, lda, m, 0, n, ipiv)
}

/// `dgetrs('N', n, nrhs, A, lda, ipiv, B, ldb)` after [`dgetrf`] (lapack/getrs/getrs_single.c):
/// the rows of `B` swapped, then the two triangular solves, with [`dtrsv`] for one right-hand
/// side and [`dtrsm_left`] for more.
pub fn dgetrs(n: usize, nrhs: usize, a: &[f64], lda: usize, ipiv: &[i32], b: &mut [f64], ldb: usize) {
    if n == 0 || nrhs == 0 { return; }
    laswp(b, ldb, 0, nrhs, 0, n, ipiv);
    if nrhs == 1 {
        dtrsv(b'L', b'N', b'U', n, a, lda, &mut b[..n]);
        dtrsv(b'U', b'N', b'N', n, a, lda, &mut b[..n]);
    } else {
        dtrsm_left(b'L', b'N', b'U', n, nrhs, 1.0, a, lda, b, ldb);
        dtrsm_left(b'U', b'N', b'N', n, nrhs, 1.0, a, lda, b, ldb);
    }
}

/// `dgesv(n, nrhs, A, lda, ipiv, B, ldb, info)` with one thread: [`dgetrf`], and if the matrix
/// is not singular [`dgetrs`]. Returns `info`.
pub fn dgesv(n: usize, nrhs: usize, a: &mut [f64], lda: usize, ipiv: &mut [i32], b: &mut [f64], ldb: usize) -> usize {
    if n == 0 { return 0; }
    let info = dgetrf(n, n, a, lda, ipiv);
    if info == 0 && nrhs > 0 { dgetrs(n, nrhs, a, lda, ipiv, b, ldb); }
    info
}

// ---------------------------------------------------------------------------------------------
// single precision: the inverse of a small symmetric positive definite matrix

/// `sdot` with steps other than one (kernel/x86_64/sdot.c): pairs of products added in
/// float, the pairs summed in double.
fn sdot_strided(n: usize, x: &[f32], incx: usize, y: &[f32], incy: usize) -> f32 {
    let mut dot = 0.0f64;
    let n1 = n & !1;
    let (mut ix, mut iy, mut i) = (0, 0, 0);
    while i < n1 {
        dot += (y[iy] * x[ix] + y[iy + incy] * x[ix + incx]) as f64;
        ix += 2 * incx; iy += 2 * incy; i += 2;
    }
    while i < n { dot += (y[iy] * x[ix]) as f64; ix += incx; iy += incy; i += 1; }
    dot as f32
}

dispatch! {
    /// The kernel of `saxpy` for unit steps, also for `alpha == 0`.
    fn saxpy_k = saxpy_k_impl(n: usize, alpha: f32, x: &[f32], y: &mut [f32])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn saxpy_k_impl(n: usize, alpha: f32, x: &[f32], y: &mut [f32]) {
    let n1 = n & !31;
    for i in 0..n1 { y[i] = alpha.mul_add(x[i], y[i]); }
    for i in n1..n { y[i] += alpha * x[i]; }
}

dispatch! {
    /// The kernel of `sgemv('N')` when `x` is not contiguous (kernel/x86_64/sgemv_n_4.c): the
    /// columns go four at a time and then one at a time, where a contiguous `x` takes eight, four,
    /// two and one.
    fn sgemv_n_xstride = sgemv_n_xstride_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32])
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn sgemv_n_xstride_impl(m: usize, n: usize, alpha: f32, a: &[f32], lda: usize, x: &[f32], y: &mut [f32]) {
    if m == 0 || n == 0 { return; }
    let n4 = n & !3;
    for (r0, nb) in row_blocks(m, 4096) {
        let head = nb & 12;
        for ii in 0..nb {
            let i = r0 + ii;
            let at = |j: usize| a[i + j * lda];
            let mut yi = y[i];
            let mut j = 0;
            while j < n4 {
                if ii < head {
                    let t4 = at(j + 2).mul_add(x[j + 2], at(j).mul_add(x[j], 0.0));
                    let t5 = at(j + 3).mul_add(x[j + 3], at(j + 1).mul_add(x[j + 1], 0.0));
                    yi += (t5 + t4) * alpha;
                } else {
                    let mut acc = 0.0f32;
                    for k in 0..4 { acc = at(j + k).mul_add(x[j + k], acc); }
                    yi = alpha.mul_add(acc, yi);
                }
                j += 4;
            }
            while j < n { yi += at(j) * (x[j] * alpha); j += 1; }
            y[i] = yi;
        }
    }
    let m3 = m & 3;
    let r0 = m - m3;
    for r in 0..m3 {
        let mut temp = 0.0f32;
        for j in 0..n { temp += a[r0 + r + j * lda] * x[j]; }
        y[r0 + r] += alpha * temp;
    }
}

/// `spotrf('L', n, A, n)` for `n <= 32`, where OpenBLAS factorises column by column
/// (lapack/potf2/potf2_L.c). Returns `info` (the order of the minor that is not positive, or 0).
pub fn spotrf_lower_small(n: usize, a: &mut [f32], lda: usize) -> usize {
    assert!(n <= 32, "spotrf_lower_small is the unblocked factorisation, for n <= 32");
    let mut xrow = vec![0.0f32; n];
    for j in 0..n {
        let d = if lda == 1 || j == 0 { 0.0 } else { sdot_strided(j, &a[j..], lda, &a[j..], lda) };
        let ajj = a[j + j * lda] - d;
        if ajj <= 0.0 || ajj.is_nan() { a[j + j * lda] = ajj; return j + 1; }
        let ajj = ajj.sqrt();
        a[j + j * lda] = ajj;
        let i = n - j - 1;
        if i > 0 {
            if j > 0 {
                for k in 0..j { xrow[k] = a[j + k * lda]; }
                let (left, right) = a.split_at_mut(j * lda);
                sgemv_n_xstride(i, j, -1.0, &left[j + 1..], lda, &xrow[..j], &mut right[j + 1..j + 1 + i]);
            }
            let s = 1.0f32 / ajj;
            for v in a[j + 1 + j * lda..n + j * lda].iter_mut() { *v *= s; }
        }
    }
    0
}

/// `spotri('L', n, A, n)` after [`spotrf_lower_small`], for `n <= 32`: the inverse of the
/// triangle column by column (lapack/trti2/trti2_L.c with driver/level2/trmv_L.c), then the
/// product of the inverse with its transpose (lapack/lauu2/lauu2_L.c). The lower triangle
/// holds the result.
pub fn spotri_lower_small(n: usize, a: &mut [f32], lda: usize) -> usize {
    assert!(n <= 32, "spotri_lower_small is for n <= 32");
    // strti2
    let mut x = vec![0.0f32; n];
    for j in (0..n).rev() {
        if a[j + j * lda] == 0.0 { return j + 1; }
        let ajj = 1.0f32 / a[j + j * lda];
        a[j + j * lda] = ajj;
        let m = n - j - 1;
        if m > 0 {
            // x := L22 x, from the bottom (strmv, lower, no transpose, non-unit)
            x[..m].copy_from_slice(&a[j + 1 + j * lda..n + j * lda]);
            for i in 0..m {
                let d = m - 1 - i;
                let col = &a[(j + 1 + d) * lda + j + 1..];
                if i > 0 {
                    let xd = x[d];
                    let (_, tail) = x.split_at_mut(d + 1);
                    saxpy_k(i, xd, &col[d + 1..d + 1 + i], &mut tail[..i]);
                }
                x[d] *= col[d];
            }
            for (v, s) in a[j + 1 + j * lda..n + j * lda].iter_mut().zip(&x[..m]) { *v = *s * -ajj; }
        }
    }
    // slauu2
    let mut yrow = vec![0.0f32; n];
    for i in 0..n {
        let aii = a[i + i * lda];
        for k in 0..=i { a[i + k * lda] *= aii; }
        if i < n - 1 {
            let m = n - i - 1;
            let col: Vec<f32> = a[i + 1 + i * lda..n + i * lda].to_vec();
            let d = sdot(&col, &col);
            a[i + i * lda] += d;
            if i > 0 {
                for k in 0..i { yrow[k] = a[i + k * lda]; }
                sgemv_t(m, i, 1.0, &a[i + 1..], lda, &col, &mut yrow[..i]);
                for k in 0..i { a[i + k * lda] = yrow[k]; }
            }
        }
    }
    0
}
