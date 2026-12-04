// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Eigen 3.3.9 with SSE2 and no FMA (`Eigen/src/Core/Redux.h`, `Visitor.h`,
//! `arch/SSE/MathFunctions.h`, `arch/SSE/PacketMath.h`). A packet is two doubles.
//!
//! Which function an expression of the original needs:
//!
//! | Eigen | here |
//! |---|---|
//! | `v.sum()`, `a.dot(b)`, `v.prod()`, `v.maxCoeff()` of contiguous vectors (`VectorXd`, `ArrayXd`, a column) | [`sum`], [`dot`], [`prod`], [`max_coeff`] |
//! | the same of a row of a column-major matrix, of a diagonal, or of any expression without packet access | [`sum_seq`], [`dot_seq`], [`prod_seq`], [`max_coeff_seq`] |
//! | `v.maxCoeff(&index)` (a visitor: one coefficient at a time) | [`max_coeff_index`] |
//! | `dst = x.array().exp()` into a contiguous array | [`exp_assign`] |
//! | `x.array().exp().sum()` | [`exp_sum`] |

/// `_mm_min_pd(a, b)` per lane: the second operand unless the first is smaller (so a NaN in
/// either place gives the second).
#[inline(always)] fn pmin(a: f64, b: f64) -> f64 { if a < b { a } else { b } }
/// `_mm_max_pd(a, b)` per lane.
#[inline(always)] fn pmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
/// `std::max(a, b)`.
#[inline(always)] fn std_max(a: f64, b: f64) -> f64 { if a < b { b } else { a } }

/// The reduction of a contiguous vector whose coefficient `i` is `at(i)`: two running packets
/// over the first `size / 2 * 2` coefficients, then the remaining one
/// (`redux_impl<Func, Derived, LinearVectorizedTraversal, NoUnrolling>`). `pk` combines two
/// lanes as the packet operation does, `sc` two scalars as the functor does, and `fold` the
/// two lanes of the last packet (`predux`).
#[inline(always)]
fn redux(size: usize, at: impl Fn(usize) -> f64, pk: impl Fn(f64, f64) -> f64, fold: impl Fn(f64, f64) -> f64, sc: impl Fn(f64, f64) -> f64) -> f64 {
    assert!(size > 0, "you are using an empty matrix");
    let aligned2 = size / 4 * 4;
    let aligned = size / 2 * 2;
    if aligned == 0 { return at(0); }
    let mut p0 = [at(0), at(1)];
    if aligned > 2 {
        let mut p1 = [at(2), at(3)];
        let mut i = 4;
        while i < aligned2 {
            p0 = [pk(p0[0], at(i)), pk(p0[1], at(i + 1))];
            p1 = [pk(p1[0], at(i + 2)), pk(p1[1], at(i + 3))];
            i += 4;
        }
        p0 = [pk(p0[0], p1[0]), pk(p0[1], p1[1])];
        if aligned > aligned2 { p0 = [pk(p0[0], at(aligned2)), pk(p0[1], at(aligned2 + 1))]; }
    }
    let mut res = fold(p0[0], p0[1]);
    for i in aligned..size { res = sc(res, at(i)); }
    res
}
/// The reduction of an expression without packet access: one coefficient after the other
/// (`redux_impl<Func, Derived, DefaultTraversal, NoUnrolling>`).
#[inline(always)]
fn redux_seq(size: usize, at: impl Fn(usize) -> f64, sc: impl Fn(f64, f64) -> f64) -> f64 {
    assert!(size > 0, "you are using an empty matrix");
    let mut res = at(0);
    for i in 1..size { res = sc(res, at(i)); }
    res
}

/// `v.sum()` of a contiguous vector. An empty vector gives 0, as Eigen's `sum()` does.
pub fn sum(v: &[f64]) -> f64 { if v.is_empty() { 0.0 } else { redux(v.len(), |i| v[i], |a, b| a + b, |a, b| a + b, |a, b| a + b) } }
/// `a.dot(b)` of two contiguous vectors.
pub fn dot(a: &[f64], b: &[f64]) -> f64 { assert_eq!(a.len(), b.len()); if a.is_empty() { 0.0 } else { redux(a.len(), |i| a[i] * b[i], |x, y| x + y, |x, y| x + y, |x, y| x + y) } }
/// `v.prod()` of a contiguous vector. An empty vector gives 1.
pub fn prod(v: &[f64]) -> f64 { if v.is_empty() { 1.0 } else { redux(v.len(), |i| v[i], |a, b| a * b, |a, b| a * b, |a, b| a * b) } }
/// `v.maxCoeff()` of a contiguous vector (not empty).
pub fn max_coeff(v: &[f64]) -> f64 { redux(v.len(), |i| v[i], pmax, pmax, std_max) }
/// `x.array().exp().sum()` of a contiguous vector: Eigen's packet `exp` for the pairs, the C
/// library's for a last single coefficient.
pub fn exp_sum(v: &[f64]) -> f64 {
    if v.is_empty() { return 0.0; }
    let aligned = v.len() / 2 * 2;
    redux(v.len(), |i| if i < aligned { pexp(v[i]) } else { fast_libm::exp(v[i]) }, |a, b| a + b, |a, b| a + b, |a, b| a + b)
}

pub fn sum_seq(n: usize, at: impl Fn(usize) -> f64) -> f64 { if n == 0 { 0.0 } else { redux_seq(n, at, |a, b| a + b) } }
pub fn dot_seq(n: usize, a: impl Fn(usize) -> f64, b: impl Fn(usize) -> f64) -> f64 { if n == 0 { 0.0 } else { redux_seq(n, |i| a(i) * b(i), |x, y| x + y) } }
pub fn prod_seq(n: usize, at: impl Fn(usize) -> f64) -> f64 { if n == 0 { 1.0 } else { redux_seq(n, at, |a, b| a * b) } }
pub fn max_coeff_seq(n: usize, at: impl Fn(usize) -> f64) -> f64 { redux_seq(n, at, std_max) }

/// `v.maxCoeff(&index)`: the value and the place of the first largest coefficient. A NaN in
/// the first place stays (nothing compares greater than it); a NaN elsewhere is passed over.
pub fn max_coeff_index(v: &[f64]) -> (f64, usize) {
    assert!(!v.is_empty(), "you are using an empty matrix");
    let (mut res, mut at) = (v[0], 0);
    for (i, &x) in v.iter().enumerate().skip(1) { if x > res { res = x; at = i; } }
    (res, at)
}

/// `dst = x.array().exp()` for contiguous `dst`: packets for the first `n / 2 * 2`
/// coefficients, the C library's `exp` for a last one.
pub fn exp_assign(x: &[f64], dst: &mut [f64]) {
    assert_eq!(x.len(), dst.len());
    let aligned = x.len() / 2 * 2;
    for i in 0..aligned { dst[i] = pexp(x[i]); }
    if aligned < x.len() { dst[aligned] = fast_libm::exp(x[aligned]); }
}

/// One lane of `pexp<Packet2d>` (the exponential of Cephes, as Eigen's SSE code computes it).
pub fn pexp(x0: f64) -> f64 {
    const EXP_HI: f64 = 709.437;
    const EXP_LO: f64 = -709.436139303;
    const LOG2EF: f64 = 1.4426950408889634073599;
    const P0: f64 = 1.26177193074810590878e-4;
    const P1: f64 = 3.02994407707441961300e-2;
    const P2: f64 = 9.99999999999999999910e-1;
    const Q0: f64 = 3.00198505138664455042e-6;
    const Q1: f64 = 2.52448340349684104192e-3;
    const Q2: f64 = 2.27265548208155028766e-1;
    const Q3: f64 = 2.00000000000000000009e0;
    const C1: f64 = 0.693145751953125;
    const C2: f64 = 1.42860682030941723212e-6;
    let mut x = pmax(pmin(x0, EXP_HI), EXP_LO);
    let fx = LOG2EF * x + 0.5;
    // _mm_cvttpd_epi32, back to double, and one less where that is above: the floor
    let t = (fx as i32) as f64;
    let fx = t - if t > fx { 1.0 } else { 0.0 };
    let tmp = fx * C1;
    let z = fx * C2;
    x -= tmp;
    x -= z;
    let x2 = x * x;
    let mut px = P0;
    px = px * x2 + P1;
    px = px * x2 + P2;
    px *= x;
    let mut qx = Q0;
    qx = qx * x2 + Q1;
    qx = qx * x2 + Q2;
    qx = qx * x2 + Q3;
    x = px / (qx - px);
    x = 2.0 * x + 1.0;
    // 2^n from its bits; n is in -1023..=1024, so the two ends are 0 and infinity
    let n = fx as i32;
    let pow = f64::from_bits((((n + 1023) as u32 as u64) << 20) << 32);
    pmax(x * pow, x0)
}

// ---------------------------------------------------------------------------------------------
// Dense matrices: products, the Cholesky factorisation, triangular solves
// (`Eigen/src/Core/ProductEvaluators.h`, `products/GeneralMatrixMatrix.h`,
// `products/GeneralBlockPanelKernel.h`, `products/GeneralMatrixVector.h`,
// `products/TriangularSolverMatrix.h`, `Cholesky/LLT.h`).
//
// Eigen aligns the memory of a matrix to 16 bytes, and several kernels treat the coefficients
// before and after an aligned boundary differently from those between, so the address of a
// coefficient matters: here it is its index in the matrix's storage, even or odd.

/// A matrix of doubles, one column after the other (`MatrixXd`).
#[derive(Clone, Debug, PartialEq)]
pub struct Mat { pub r: usize, pub c: usize, pub d: Vec<f64> }
impl Mat {
    pub fn new(r: usize, c: usize, d: Vec<f64>) -> Mat { assert_eq!(d.len(), r * c); Mat { r, c, d } }
    pub fn zeros(r: usize, c: usize) -> Mat { Mat { r, c, d: vec![0.0; r * c] } }
    pub fn identity(n: usize) -> Mat { let mut m = Mat::zeros(n, n); for i in 0..n { m.d[i * n + i] = 1.0; } m }
    #[inline(always)] pub fn at(&self, i: usize, j: usize) -> f64 { self.d[j * self.r + i] }
    #[inline(always)] pub fn set(&mut self, i: usize, j: usize, v: f64) { self.d[j * self.r + i] = v; }
    pub fn col(&self, j: usize) -> &[f64] { &self.d[j * self.r..(j + 1) * self.r] }
}

/// A matrix in a slice of the caller, one column after the other, with `r` rows.
struct MatRef<'a> { r: usize, d: &'a [f64] }
impl MatRef<'_> {
    #[inline(always)] fn at(&self, i: usize, j: usize) -> f64 { self.d[j * self.r + i] }
    #[inline(always)] fn col(&self, j: usize) -> &[f64] { &self.d[j * self.r..(j + 1) * self.r] }
}
struct MatMut<'a> { r: usize, d: &'a mut [f64] }
impl MatMut<'_> {
    #[inline(always)] fn at(&self, i: usize, j: usize) -> f64 { self.d[j * self.r + i] }
    #[inline(always)] fn set(&mut self, i: usize, j: usize, v: f64) { self.d[j * self.r + i] = v; }
}

/// `first_default_aligned(pointer, size)`: how many doubles come before the first 16-byte
/// boundary, for a pointer whose index in an aligned buffer has the parity given.
#[inline(always)] fn first_aligned(parity: usize, size: usize) -> usize { (parity & 1).min(size) }

/// `A * B` of two plain matrices (`MatrixXd`), as Eigen evaluates the product: coefficient by
/// coefficient when `B.rows() + A.rows() + B.cols() < 20`, by the blocked kernel otherwise.
pub fn mat_mul(a: &Mat, b: &Mat) -> Mat { scaled_mat_mul(1.0, a, b, false) }
/// `(s * A) * B`, where Eigen takes the factor out of the product.
pub fn scaled_mat_mul(s: f64, a: &Mat, b: &Mat, scaled: bool) -> Mat {
    assert_eq!(a.c, b.r);
    let mut c = Mat::zeros(a.r, b.c);
    scaled_mat_mul_into(s, &a.d, a.r, a.c, &b.d, b.c, scaled, &mut c.d);
    c
}
/// [`scaled_mat_mul`] into a buffer of the caller: `a` has `n` rows and `k` columns, `b` has
/// `k` rows and `m` columns, both one column after the other, and `c` takes the `n * m`
/// coefficients of the product. The same operations, so the same bits; nothing is allocated.
#[allow(clippy::too_many_arguments)]
pub fn scaled_mat_mul_into(s: f64, a: &[f64], n: usize, k: usize, b: &[f64], m: usize, scaled: bool, c: &mut [f64]) {
    assert!(a.len() == n * k && b.len() == k * m && c.len() == n * m);
    let a = MatRef { r: n, d: a };
    let b = MatRef { r: k, d: b };
    let mut c = MatMut { r: n, d: c };
    for x in c.d.iter_mut() { *x = 0.0; }
    if k + n + m < 20 && k > 0 {
        // `dst = A.lazyProduct(B)`, assigned by slices: in each column the coefficients from the
        // first aligned one are computed as packets, which start from zero; the others as the
        // sum of a row times a column, which starts from the first product
        let step = (2 - n % 2) & 1;
        let mut start = 0usize;
        for j in 0..m {
            let end = start + ((n - start) & !1);
            for i in 0..n {
                let v = if i >= start && i < end {
                    let mut res = 0.0;
                    for t in 0..k { res = a.at(i, t) * b.at(t, j) + res; }
                    res
                } else if k == 0 { 0.0 } else {
                    let mut res = a.at(i, 0) * b.at(0, j);
                    for t in 1..k { res += a.at(i, t) * b.at(t, j); }
                    res
                };
                c.set(i, j, if scaled { s * v } else { v });
            }
            start = ((start + step) % 2).min(n);
        }
    } else if n > 0 && k > 0 && m > 0 {
        // the blocked kernel: each coefficient is a sum over the inner index from zero, then
        // `sum * alpha + 0`
        let alpha = if scaled { s } else { 1.0 };
        for j in 0..m { for i in 0..n {
            let mut acc = 0.0;
            for t in 0..k { acc = a.at(i, t) * b.at(t, j) + acc; }
            c.set(i, j, acc * alpha + 0.0);
        } }
    }
}
/// [`mat_mul`] into a buffer of the caller (see [`scaled_mat_mul_into`]).
pub fn mat_mul_into(a: &[f64], n: usize, k: usize, b: &[f64], m: usize, c: &mut [f64]) { scaled_mat_mul_into(1.0, a, n, k, b, m, false, c) }
/// `A.transpose() * B` of two plain matrices.
pub fn tmat_mul(a: &Mat, b: &Mat) -> Mat {
    assert_eq!(a.r, b.r);
    let mut c = Mat::zeros(a.c, b.c);
    tmat_mul_into(&a.d, a.r, a.c, &b.d, b.c, &mut c.d);
    c
}
/// [`tmat_mul`] into a buffer of the caller: `a` has `k` rows and `n` columns, `b` has `k`
/// rows and `m` columns, and `c` takes the `n * m` coefficients.
pub fn tmat_mul_into(a: &[f64], k: usize, n: usize, b: &[f64], m: usize, c: &mut [f64]) {
    assert!(a.len() == k * n && b.len() == k * m && c.len() == n * m);
    let a = MatRef { r: k, d: a };
    let b = MatRef { r: k, d: b };
    let mut c = MatMut { r: n, d: c };
    for x in c.d.iter_mut() { *x = 0.0; }
    if k + n + m < 20 && k > 0 {
        // no packets for the product itself; each coefficient is `row.dot(column)` of two
        // contiguous vectors, which is reduced in packets
        for j in 0..m { for i in 0..n { c.set(i, j, dot(a.col(i), b.col(j))); } }
    } else if n > 0 && k > 0 && m > 0 {
        for j in 0..m { for i in 0..n {
            let mut acc = 0.0;
            for t in 0..k { acc = a.at(t, i) * b.at(t, j) + acc; }
            c.set(i, j, acc + 0.0);
        } }
    }
}
/// `(z * S) * z.transpose()` for a row `z` of a matrix with several rows and a plain matrix `S`:
/// the row times the matrix by the row-major matrix-vector kernel, then a sum of products.
pub fn row_quad(z: &[f64], s: &Mat) -> f64 {
    assert!(s.r == z.len() && s.c == z.len());
    row_quad_of(z, &s.d)
}
/// [`row_quad`] for a matrix in a slice of the caller (`n * n` doubles, one column after the
/// other).
pub fn row_quad_of(z: &[f64], s: &[f64]) -> f64 {
    let n = z.len();
    assert!(s.len() == n * n);
    let s = MatRef { r: n, d: s };
    let aligned = n & !1;
    let mut q = 0.0;
    for j in 0..n {
        let col = s.col(j);
        let mut tmp = 0.0;
        if aligned > 0 {
            let (mut p0, mut p1) = (0.0, 0.0);
            let mut t = 0;
            while t < aligned { p0 = col[t] * z[t] + p0; p1 = col[t + 1] * z[t + 1] + p1; t += 2; }
            tmp += p0 + p1;
        }
        for t in aligned..n { tmp += col[t] * z[t]; }
        let v = 0.0 + 1.0 * tmp;
        q = if j == 0 { v * z[0] } else { q + v * z[j] };
    }
    q
}

/// `general_matrix_vector_product<..., ColMajor, ...>::run`: `res += alpha * A * x` for a
/// column-major block `A` (`rows` by `cols`, coefficient `(i, j)` given by `lhs`), whose first
/// coefficient has storage index parity `lhs_parity` and whose columns are `stride` apart, and
/// a result whose first coefficient has parity `res_parity`.
#[allow(clippy::too_many_arguments)]
fn gemv_col(rows: usize, cols: usize, lhs: impl Fn(usize, usize) -> f64, lhs_parity: usize, stride: usize, rhs: impl Fn(usize) -> f64, res: &mut [f64], res_parity: usize, alpha: f64) {
    let size = rows;
    let mut aligned_start = first_aligned(res_parity, size);
    let mut aligned_size = aligned_start + ((size - aligned_start) & !1);
    let step = (2 - stride % 2) & 1;
    let lhs_off = first_aligned(lhs_parity, size);
    let mut skip = 0usize;
    if lhs_off == size {
        aligned_size = 0; aligned_start = 0;
    } else {
        while skip < 2 && aligned_start != (lhs_off + step * skip) % 2 { skip += 1; }
        if skip == 2 { skip = 0; } else { skip = skip.min(cols); }
    }
    let bound = (cols - skip) / 4 * 4 + skip;
    let mut i = skip;
    while i < bound {
        let t = [alpha * rhs(i), alpha * rhs(i + 1), alpha * rhs(i + 2), alpha * rhs(i + 3)];
        for j in 0..size {
            if j >= aligned_start && j < aligned_size {
                res[j] += (lhs(j, i) * t[0] + lhs(j, i + 1) * t[1]) + (lhs(j, i + 2) * t[2] + lhs(j, i + 3) * t[3]);
            } else {
                for (c, tc) in t.iter().enumerate() { res[j] = lhs(j, i + c) * tc + res[j]; }
            }
        }
        i += 4;
    }
    let one = |k: usize, res: &mut [f64]| { let t = alpha * rhs(k); for j in 0..size { res[j] += lhs(j, k) * t; } };
    for k in bound..cols { one(k, res); }
    for k in 0..skip { one(k, res); }
}

/// `llt_inplace<double, Lower>::unblocked` on the square block of `size` rows whose first
/// coefficient is at `(r0, c0)` of the matrix `m` (whose storage is aligned). Returns the
/// column at which the factorisation stopped, if it did.
fn llt_unblocked(m: &mut Mat, r0: usize, c0: usize, size: usize) -> Option<usize> {
    let n = m.r;
    let mut scratch = vec![0.0; size * size];
    llt_unblocked_in(&mut m.d, n, r0, c0, size, &mut scratch)
}
/// The same on a matrix of `n` rows in a slice; `scratch` holds `size * size` doubles.
fn llt_unblocked_in(d: &mut [f64], n: usize, r0: usize, c0: usize, size: usize, scratch: &mut [f64]) -> Option<usize> {
    let mut m = MatMut { r: n, d };
    for k in 0..size {
        let rs = size - k - 1;
        let mut x = m.at(r0 + k, c0 + k);
        if k > 0 { x -= dot_seq(k, |t| m.at(r0 + k, c0 + t), |t| m.at(r0 + k, c0 + t)); }
        if x <= 0.0 { return Some(k); }
        x = x.sqrt();
        m.set(r0 + k, c0 + k, x);
        if k > 0 && rs > 0 {
            // A21 -= A20 * A10.adjoint()
            let (row, a20) = scratch.split_at_mut(k);
            for t in 0..k { row[t] = m.at(r0 + k, c0 + t); }
            for t in 0..k { for i in 0..rs { a20[t * rs + i] = m.at(r0 + k + 1 + i, c0 + t); } }
            let (row, a20) = (&*row, &*a20);
            let start = (c0 + k) * n + r0 + k + 1;
            let lhs_parity = (c0 * n + r0 + k + 1) & 1;
            let res = &mut m.d[start..start + rs];
            gemv_col(rs, k, |i, t| a20[t * rs + i], lhs_parity, n, |t| row[t], res, start & 1, -1.0);
        }
        if rs > 0 { for i in 0..rs { let v = m.at(r0 + k + 1 + i, c0 + k) / x; m.set(r0 + k + 1 + i, c0 + k, v); } }
    }
    None
}
/// `A11.adjoint().triangularView<Upper>().solveInPlace<OnTheRight>(A21)` of the blocked
/// factorisation: every row of A21 (below the block of `bs` rows at `(k, k)`) is solved against
/// the transpose of the block's lower triangle, in panels of four columns. The columns before
/// a panel enter as one product summed from zero; inside a panel one column after the other.
fn solve_right_block(m: &mut Mat, k: usize, bs: usize) {
    let n = m.r;
    let u = |a: usize, b: usize, m: &Mat| m.at(k + b, k + a);
    for i in k + bs..n {
        let mut j2 = 0;
        while j2 < bs {
            let pw = (bs - j2).min(4);
            if j2 > 0 {
                for jj in 0..pw {
                    let j = j2 + jj;
                    let mut acc = 0.0;
                    for t in 0..j2 { acc = m.at(i, k + t) * u(t, j, m) + acc; }
                    let v = acc * -1.0 + m.at(i, k + j);
                    m.set(i, k + j, v);
                }
            }
            for kk in 0..pw {
                let j = j2 + kk;
                let mut r = m.at(i, k + j);
                for k3 in 0..kk { r -= m.at(i, k + j2 + k3) * u(j2 + k3, j, m); }
                r *= 1.0 / u(j, j, m);
                m.set(i, k + j, r);
            }
            j2 += 4;
        }
    }
}
/// `A22.selfadjointView<Lower>().rankUpdate(A21, -1)`: minus `A21 * A21.transpose()` on the
/// lower triangle below and right of the block. Each coefficient is a sum over the columns of
/// A21 from zero; in the blocks of four on the diagonal it passes through a buffer.
fn rank_update_block(m: &mut Mat, k: usize, bs: usize) {
    let n = m.r;
    let s0 = k + bs;
    for j in 0..n - s0 { for i in j..n - s0 {
        let mut acc = 0.0;
        for t in 0..bs { acc = m.at(s0 + i, k + t) * m.at(s0 + j, k + t) + acc; }
        let old = m.at(s0 + i, s0 + j);
        let v = if i / 4 == j / 4 { old + (acc * -1.0 + 0.0) } else { acc * -1.0 + old };
        m.set(s0 + i, s0 + j, v);
    } }
}
/// `LLT<MatrixXd>(a)`: the matrix after the factorisation in place (its lower triangle is L;
/// where the factorisation stopped, what was there at that point) and whether it succeeded.
/// Below 32 rows Eigen factorises without blocks, from 32 in blocks of 8 or more columns.
/// `Err` above 500 rows, where Eigen's blocking by cache size would split the sums.
pub fn llt(a: &Mat) -> Result<(Mat, bool), String> {
    assert_eq!(a.r, a.c);
    let n = a.r;
    if n > 500 { return Err(format!("the Cholesky factorisation of a matrix of {n} rows is not ported (500 rows at most)")); }
    let mut m = a.clone();
    if n < 32 {
        let stopped = llt_unblocked(&mut m, 0, 0, n);
        return Ok((m, stopped.is_none()));
    }
    let block = ((n / 8) / 16 * 16).clamp(8, 128);
    let mut k = 0;
    while k < n {
        let bs = block.min(n - k);
        if llt_unblocked(&mut m, k, k, bs).is_some() { return Ok((m, false)); }
        if n - k - bs > 0 { solve_right_block(&mut m, k, bs); rank_update_block(&mut m, k, bs); }
        k += block;
    }
    Ok((m, true))
}
/// [`llt`] in place, for a matrix of fewer than 32 rows in a slice of the caller (`n * n`
/// doubles, one column after the other); `scratch` holds `n * n` doubles. Returns whether the
/// factorisation succeeded. The same operations as [`llt`], so the same bits; nothing is
/// allocated.
pub fn llt_in_place(a: &mut [f64], n: usize, scratch: &mut [f64]) -> bool {
    assert!(n < 32 && a.len() == n * n && scratch.len() >= n * n);
    llt_unblocked_in(a, n, 0, 0, n, scratch).is_none()
}
/// The largest triangular matrix `solve_lower` takes. Eigen splits the solve into blocks whose
/// number of rows comes from the size of the processor's first-level cache: 120 rows with
/// 32 KB, 184 with 48 KB. Up to 120 rows every x86-64 processor gives the same bits; above,
/// the original's own last digits depend on the machine it runs on.
pub const SOLVE_MAX: usize = 120;
/// `tri.triangularView<Lower>().solve(B)` for plain matrices: the solver with a matrix on the
/// right (`triangular_solve_matrix<..., OnTheLeft, Lower, ...>`), panels of four rows. `Err`
/// for more than [`SOLVE_MAX`] rows.
pub fn solve_lower(tri: &Mat, b: &Mat) -> Result<Mat, String> {
    let n = tri.r;
    assert!(tri.c == n && b.r == n);
    if n > SOLVE_MAX { return Err(format!("a triangular solve with {n} rows: above {SOLVE_MAX} rows the results of Eigen depend on the cache size of the processor, and are not reproduced")); }
    Ok(solve_lower_one_block(tri, b))
}
/// The solve as one block, whatever the size: what Eigen computes when its block holds every row.
pub fn solve_lower_one_block(tri: &Mat, b: &Mat) -> Mat {
    let n = tri.r;
    assert!(tri.c == n && b.r == n);
    let mut x = b.clone();
    solve_lower_core(&tri.d, n, &mut x.d, b.c);
    x
}
/// [`solve_lower`] in place: `x` holds the right-hand sides (`n` rows, `cols` columns, one
/// column after the other) and is overwritten with the solution; `tri` holds the `n * n`
/// coefficients of the triangular matrix. For at most [`SOLVE_MAX`] rows. The same operations,
/// so the same bits; nothing is allocated.
pub fn solve_lower_in_place(tri: &[f64], n: usize, x: &mut [f64], cols: usize) {
    assert!(n <= SOLVE_MAX && tri.len() == n * n && x.len() == n * cols);
    solve_lower_core(tri, n, x, cols);
}
fn solve_lower_core(tri: &[f64], n: usize, x: &mut [f64], cols: usize) {
    let tri = MatRef { r: n, d: tri };
    let mut x = MatMut { r: n, d: x };
    let mut k1 = 0;
    while k1 < n {
        let pw = (n - k1).min(4);
        for k in 0..pw {
            let i = k1 + k;
            let rs = pw - k - 1;
            let a = 1.0 / tri.at(i, i);
            for j in 0..cols {
                let bb = x.at(i, j) * a;
                x.set(i, j, bb);
                for i3 in 0..rs { let v = x.at(i + 1 + i3, j) - bb * tri.at(i + 1 + i3, i); x.set(i + 1 + i3, j, v); }
            }
        }
        // the rows below the panel: minus the product with the panel, summed from zero
        for t in k1 + pw..n { for j in 0..cols {
            let mut acc = 0.0;
            for k in 0..pw { acc = tri.at(t, k1 + k) * x.at(k1 + k, j) + acc; }
            let v = acc * -1.0 + x.at(t, j);
            x.set(t, j, v);
        } }
        k1 += 4;
    }
}
