// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! `gsl_eigen_symm` of GSL 2.6: the eigenvalues of a real symmetric matrix, not sorted
//! (eigen/symm.c, eigen/qrstep.c, linalg/symmtd.c, linalg/householder.c), over OpenBLAS 0.3.9
//! as the binary calls it through GSL's row-major `gsl_blas_*`.
//!
//! The matrix is first brought to tridiagonal form by Householder reflections, then the
//! implicit QR step with Wilkinson's shift is run on the unreduced blocks from the bottom up
//! until every off-diagonal element is 0.
//!
//! Three things of the path are not in the shared crates yet and are written here, each
//! from its source and held by the answer key of this module:
//!
//! * `cblas_dsymv(CblasRowMajor, CblasLower, ...)` with a strided `x`: OpenBLAS takes it as
//!   the upper triangle in column order and, the step of `x` not being 1, runs the plain
//!   loop at the head of kernel/x86_64/dsymv_U.c ([`dsymv_upper_strided`]).
//! * `cblas_dsyr2(CblasRowMajor, CblasLower, ...)`: driver/level2/syr2_k.c for the upper
//!   triangle, two `axpy` kernels a column ([`dsyr2_upper`]).
//! * `hypot` of glibc 2.31 ([`hypot`]), which fast_libm does not hold (glibc 2.39's is
//!   another algorithm).
//!
//! The answer key is tests/fixtures/v26_eigen_symm.txt and v26_libm_hypot.txt, made by
//! validation/gsl/gen_eigen.c.
use fast_openblas::v039::{daxpy, ddot, dnrm2, dscal};

const DBL_EPSILON: f64 = 2.2204460492503131e-16;
const DBL_MIN: f64 = 2.2250738585072014e-308;

#[inline(always)]
fn fabs(x: f64) -> f64 { x.abs() }
#[inline(always)]
fn high(x: f64) -> i32 { (x.to_bits() >> 32) as u32 as i32 }
#[inline(always)]
fn low(x: f64) -> u32 { x.to_bits() as u32 }
#[inline(always)]
fn with_high(x: f64, h: i32) -> f64 { f64::from_bits(((h as u32 as u64) << 32) | (x.to_bits() & 0xffff_ffff)) }

/// `hypot(x, y)` of glibc 2.31 on x86-64 (`__ieee754_hypot` of
/// sysdeps/ieee754/dbl-64/e_hypot.c; the wrapper around it changes no value): the larger of
/// the two split at its high word, the sum of squares put together so that the square root
/// is within an ulp, with both scaled by 2^600 or 2^1022 when one is huge or tiny.
pub fn hypot(x: f64, y: f64) -> f64 {
    let mut ha = high(x) & 0x7fff_ffff;
    let mut hb = high(y) & 0x7fff_ffff;
    let (mut a, mut b);
    if hb > ha { a = y; b = x; std::mem::swap(&mut ha, &mut hb); } else { a = x; b = y; }
    a = with_high(a, ha);
    b = with_high(b, hb);
    if ha - hb > 0x3c0_0000 { return a + b; }
    let mut k: i32 = 0;
    if ha > 0x5f30_0000 {
        if ha >= 0x7ff0_0000 {
            let mut w = a + b;
            let signaling = |v: f64| v.is_nan() && v.to_bits() & 0x0008_0000_0000_0000 == 0;
            if signaling(a) || signaling(b) { return w; }
            if ((ha & 0xf_ffff) as u32 | low(a)) == 0 { w = a; }
            if ((hb ^ 0x7ff0_0000) as u32 | low(b)) == 0 { w = b; }
            return w;
        }
        ha -= 0x2580_0000;
        hb -= 0x2580_0000;
        k += 600;
        a = with_high(a, ha);
        b = with_high(b, hb);
    }
    if hb < 0x23d0_0000 {
        if hb <= 0x000f_ffff {
            if (hb as u32 | low(b)) == 0 { return a; }
            let t1 = with_high(0.0, 0x7fd0_0000);
            b *= t1;
            a *= t1;
            k -= 1022;
            ha = high(a);
            hb = high(b);
            if hb > ha { std::mem::swap(&mut a, &mut b); std::mem::swap(&mut ha, &mut hb); }
        } else {
            ha += 0x2580_0000;
            hb += 0x2580_0000;
            k -= 600;
            a = with_high(a, ha);
            b = with_high(b, hb);
        }
    }
    let mut w = a - b;
    if w > b {
        let t1 = with_high(0.0, ha);
        let t2 = a - t1;
        w = (t1 * t1 - (b * (-b) - t2 * (a + t1))).sqrt();
    } else {
        a = a + a;
        let y1 = with_high(0.0, hb);
        let y2 = b - y1;
        let t1 = with_high(0.0, ha + 0x0010_0000);
        let t2 = a - t1;
        w = (t1 * y1 - (w * (-w) - (t1 * y2 + t2 * b))).sqrt();
    }
    if k != 0 {
        let t1 = with_high(1.0, high(1.0) + (k << 20));
        w *= t1;
    }
    w
}

/// OpenBLAS's `axpy` kernel for unit steps (kernel/x86_64/daxpy.c with
/// daxpy_microk_haswell-2.c), as the level-2 drivers call it, also for `alpha == 0`: the first
/// `n & -16` elements with a fused multiply-add, the rest with a product and a sum.
fn axpy_kernel(n: usize, alpha: f64, x: &[f64], y: &mut [f64]) {
    let n1 = n & !15;
    for i in 0..n1 { y[i] = alpha.mul_add(x[i], y[i]); }
    for i in n1..n { y[i] += alpha * x[i]; }
}

/// `cblas_dsymv(CblasRowMajor, CblasLower, n, alpha, A, lda, x, incx, 0.0, y, 1)` with
/// `incx != 1` and `alpha != 0`: `y = alpha A x` from the lower triangle of the row-major `A`
/// (interface/symv.c and the head of kernel/x86_64/dsymv_U.c). `y` is set to +0 first. Then
/// row `j` of the triangle, left of the diagonal, adds `alpha x[j]` times itself to `y` and
/// gathers its product with `x`, and `y[j]` gets `(alpha x[j]) A[j][j] + alpha` times that sum.
pub fn dsymv_upper_strided(n: usize, alpha: f64, a: &[f64], lda: usize, x: &[f64], incx: usize, y: &mut [f64]) {
    dscal(n, 0.0, y, 1);
    for j in 0..n {
        let temp1 = alpha * x[j * incx];
        let mut temp2 = 0.0;
        for i in 0..j {
            y[i] += temp1 * a[j * lda + i];
            temp2 += a[j * lda + i] * x[i * incx];
        }
        y[j] += temp1 * a[j * lda + j] + alpha * temp2;
    }
}

/// `cblas_dsyr2(CblasRowMajor, CblasLower, n, alpha, x, 1, y, 1, A, lda)` with `alpha != 0`:
/// `A += alpha x y' + alpha y x'` in the lower triangle of the row-major `A`
/// (interface/syr2.c, driver/level2/syr2_k.c for the upper triangle in column order): row `i`
/// up to its diagonal gets `alpha x[i]` times `y` and then `alpha y[i]` times `x`, each by
/// the `axpy` kernel. (A strided `x` is copied to a buffer by the library first; the caller
/// does that here.)
pub fn dsyr2_upper(n: usize, alpha: f64, x: &[f64], y: &[f64], a: &mut [f64], lda: usize) {
    for i in 0..n {
        let row = &mut a[i * lda..i * lda + i + 1];
        axpy_kernel(i + 1, alpha * x[i], y, row);
        axpy_kernel(i + 1, alpha * y[i], x, row);
    }
}

/// `gsl_linalg_householder_transform` (linalg/householder.c) on the vector of `n` elements
/// at `a[0], a[stride], ...`: it becomes the Householder vector (its first element the new
/// leading value) and the coefficient tau is returned.
fn householder_transform(a: &mut [f64], stride: usize, n: usize) -> f64 {
    if n == 1 { return 0.0; }
    let xnorm = dnrm2(n - 1, &a[stride..], stride);
    if xnorm == 0.0 { return 0.0; }
    let alpha = a[0];
    // - GSL_SIGN(alpha) * hypot(alpha, xnorm)
    let beta = (if alpha >= 0.0 { -1.0 } else { 1.0 }) * hypot(alpha, xnorm);
    let tau = (beta - alpha) / beta;
    let s = alpha - beta;
    if fabs(s) > DBL_MIN {
        dscal(n - 1, 1.0 / s, &mut a[stride..], stride);
    } else {
        dscal(n - 1, DBL_EPSILON / s, &mut a[stride..], stride);
        dscal(n - 1, 1.0 / DBL_EPSILON, &mut a[stride..], stride);
    }
    a[0] = beta;
    tau
}

/// `gsl_linalg_symmtd_decomp` (linalg/symmtd.c) with `tau` of `n - 1` elements, which is also
/// the work vector of each step, as `gsl_eigen_symm` calls it.
fn symmtd_decomp(a: &mut [f64], n: usize, tau: &mut [f64]) {
    let mut xbuf = vec![0.0f64; n];
    for i in 0..n - 2 {
        let m = n - i - 1;
        let v0 = (i + 1) * n + i;
        let tau_i = householder_transform(&mut a[v0..], n, m);
        if tau_i != 0.0 {
            let m0 = (i + 1) * n + (i + 1);
            let ei = a[v0];
            a[v0] = 1.0;
            let x = &mut tau[i..i + m];
            // x = tau * A * v (the vector is the column left of the submatrix)
            dsymv_upper_strided(m, tau_i, &a[m0..], n, &a[v0..], n, x);
            // w = x - (1/2) tau * (x' * v) * v
            let xv = ddot(m, x, 1, &a[v0..], n);
            let alpha = -0.5 * tau_i * xv;
            daxpy(m, alpha, &a[v0..], n, x, 1);
            // A = A - v w' - w v'
            for (k, slot) in xbuf[..m].iter_mut().enumerate() { *slot = a[v0 + k * n]; }
            dsyr2_upper(m, -1.0, &xbuf[..m], x, &mut a[m0..], n);
            a[v0] = ei;
        }
        tau[i] = tau_i;
    }
}

/// `chop_small_elements` (eigen/qrstep.c): an off-diagonal element that is negligible beside
/// its two diagonal neighbours becomes 0.
fn chop_small_elements(n: usize, d: &[f64], sd: &mut [f64]) {
    let mut d_i = d[0];
    for i in 0..n - 1 {
        let sd_i = sd[i];
        let d_ip1 = d[i + 1];
        if fabs(sd_i) < DBL_EPSILON * (fabs(d_i) + fabs(d_ip1)) { sd[i] = 0.0; }
        d_i = d_ip1;
    }
}

/// `create_givens` (eigen/qrstep.c): the rotation (c, s) that takes (a, b) to (r, 0).
#[inline(always)]
fn create_givens(a: f64, b: f64) -> (f64, f64) {
    if b == 0.0 {
        (1.0, 0.0)
    } else if fabs(b) > fabs(a) {
        let t = -a / b;
        let s1 = 1.0 / (1.0 + t * t).sqrt();
        (s1 * t, s1)
    } else {
        let t = -b / a;
        let c1 = 1.0 / (1.0 + t * t).sqrt();
        (c1, c1 * t)
    }
}

/// `trailing_eigenvalue` (eigen/qrstep.c): the eigenvalue of the last 2 x 2 block that is
/// nearer to its last element (Wilkinson's shift).
#[inline(always)]
fn trailing_eigenvalue(n: usize, d: &[f64], sd: &[f64]) -> f64 {
    let ta = d[n - 2];
    let tb = d[n - 1];
    let tab = sd[n - 2];
    let dt = (ta - tb) / 2.0;
    if dt > 0.0 {
        tb - tab * (tab / (dt + hypot(dt, tab)))
    } else if dt == 0.0 {
        tb - fabs(tab)
    } else {
        tb + tab * (tab / ((-dt) + hypot(dt, tab)))
    }
}

/// `qrstep` (eigen/qrstep.c) without the rotations kept: one implicit QR step on the
/// unreduced tridiagonal block of `n` diagonal elements `d` and off-diagonal elements `sd`.
fn qrstep(n: usize, d: &mut [f64], sd: &mut [f64]) {
    let mut mu = trailing_eigenvalue(n, d, sd);
    if DBL_EPSILON * fabs(mu) > (fabs(d[0]) + fabs(sd[0])) { mu = 0.0; }
    let mut x = d[0] - mu;
    let mut z = sd[0];
    let mut ak;
    let mut bk = 0.0;
    let mut zk = 0.0;
    let mut ap = d[0];
    let mut bp = sd[0];
    let mut aq = d[1];
    if n == 2 {
        let (c, s) = create_givens(x, z);
        let ap1 = c * (c * ap - s * bp) + s * (s * aq - c * bp);
        let bp1 = c * (s * ap + c * bp) - s * (s * bp + c * aq);
        let aq1 = s * (s * ap + c * bp) + c * (s * bp + c * aq);
        d[0] = ap1;
        sd[0] = bp1;
        d[1] = aq1;
        return;
    }
    let mut bq = sd[1];
    for k in 0..n - 1 {
        let (c, s) = create_givens(x, z);
        let bk1 = c * bk - s * zk;
        let ap1 = c * (c * ap - s * bp) + s * (s * aq - c * bp);
        let bp1 = c * (s * ap + c * bp) - s * (s * bp + c * aq);
        let zp1 = -s * bq;
        let aq1 = s * (s * ap + c * bp) + c * (s * bp + c * aq);
        let bq1 = c * bq;
        ak = ap1;
        bk = bp1;
        zk = zp1;
        ap = aq1;
        bp = bq1;
        if k + 2 < n { aq = d[k + 2]; }
        if k + 3 < n { bq = sd[k + 2]; }
        d[k] = ak;
        if k > 0 { sd[k - 1] = bk1; }
        if k + 2 < n { sd[k + 1] = bp; }
        x = bk;
        z = zk;
    }
    // k = n - 1
    d[n - 1] = ap;
    sd[n - 2] = bk;
}

/// `gsl_eigen_symm(A, eval, w)` (eigen/symm.c): the eigenvalues of the symmetric `n` x `n`
/// matrix `a` (row after row, `n * n` elements), in the order the reduction leaves them,
/// which is not sorted.
///
/// Only the diagonal and the lower triangle (`a[i * n + j]` with `j <= i`) are read. `a` is
/// destroyed as in the library: afterwards its lower triangle holds the tridiagonal form and
/// the Householder vectors. A matrix of one element gives that element. The library always
/// returns success here; an element that is not finite gives NaN eigenvalues, not an error.
pub fn eigen_symm(a: &mut [f64], n: usize) -> Vec<f64> {
    assert!(a.len() >= n * n, "eigen_symm: the matrix has fewer than n * n elements");
    if n == 0 { return Vec::new(); }
    if n == 1 { return vec![a[0]]; }
    let mut d = vec![0.0f64; n];
    let mut sd = vec![0.0f64; n];
    symmtd_decomp(a, n, &mut sd[..n - 1]);
    // gsl_linalg_symmtd_unpack_T
    for k in 0..n { d[k] = a[k * n + k]; }
    for k in 0..n - 1 { sd[k] = a[(k + 1) * n + k]; }
    chop_small_elements(n, &d, &mut sd);
    let mut b = n - 1;
    while b > 0 {
        if sd[b - 1] == 0.0 || sd[b - 1].is_nan() {
            b -= 1;
            continue;
        }
        let mut lo = b - 1;
        while lo > 0 {
            if sd[lo - 1] == 0.0 { break; }
            lo -= 1;
        }
        let n_block = b - lo + 1;
        qrstep(n_block, &mut d[lo..], &mut sd[lo..]);
        chop_small_elements(n_block, &d[lo..], &mut sd[lo..]);
    }
    d
}
