// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Reductions and element-wise expressions of dense vectors (`VectorXd`, `ArrayXd`) in the order
//! of Eigen 3.4.0's SSE2 code: two packets of two doubles over the vector, then the tail
//! (`redux_impl<..., LinearVectorizedTraversal, NoUnrolling>`, [`super::sparse::redux`]), or one
//! coefficient after the other for an expression without packet access
//! (`DefaultTraversal`, the `_seq` functions).
//!
//! Eigen 3.3.90 (PWCoCo 1.1.1) gives the same bits for everything here except [`min_coeff`] and
//! [`max_coeff`] when the vector holds a NaN or zeros of both signs; its forms are in
//! [`crate::v3390`].
use super::sparse::{redux, redux_sum};

/// `a.sum()`. An empty vector gives 0.
pub fn sum(a: &[f64]) -> f64 {
    redux_sum(a.len(), |i| a[i])
}

/// `a.dot(b)`: the sum of `a[i] * b[i]`.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    redux_sum(a.len(), |i| a[i] * b[i])
}

/// `a.squaredNorm()`: the sum of `a[i] * a[i]`.
pub fn squared_norm(a: &[f64]) -> f64 {
    redux_sum(a.len(), |i| a[i] * a[i])
}

/// `a.cwiseProduct(b).dot(c)`: the sum of `(a[i] * b[i]) * c[i]` (PWCoCo's
/// `Z_Bi.cwiseProduct(D_N).dot(b)`).
pub fn cwise_dot(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    assert!(a.len() == b.len() && a.len() == c.len());
    redux_sum(a.len(), |i| (a[i] * b[i]) * c[i])
}

/// `a.minCoeff()` (not empty). Packets: `pmin(acc, x)` = `_mm_min_pd(x, acc)`; the two lanes are
/// combined by `std::min(lane0, lane1)` (3.4.0's generic `predux_min<PropagateFast>`); the tail
/// by `std::min(res, x)`.
pub fn min_coeff(a: &[f64]) -> f64 {
    assert!(!a.is_empty());
    redux(a.len(), |i| a[i], |acc, x| if x < acc { x } else { acc }, |a0, a1| if a1 < a0 { a1 } else { a0 })
}

/// `a.maxCoeff()` (not empty), as [`min_coeff`] with `>`: lanes by `std::max(lane0, lane1)`.
pub fn max_coeff(a: &[f64]) -> f64 {
    assert!(!a.is_empty());
    redux(a.len(), |i| a[i], |acc, x| if x > acc { x } else { acc }, |a0, a1| if a0 < a1 { a1 } else { a0 })
}

/// `maxCoeff()` of an expression without packet access (one holding the `diagonal()` of a sparse
/// matrix, say): `res = at(0)`, then `res = std::max(res, at(i))`. `n` > 0.
pub fn max_coeff_seq(n: usize, at: impl Fn(usize) -> f64) -> f64 {
    assert!(n > 0);
    let mut r = at(0);
    for i in 1..n {
        let x = at(i);
        if r < x {
            r = x;
        }
    }
    r
}

/// `minCoeff()` of an expression without packet access: `res = std::min(res, at(i))`. `n` > 0.
pub fn min_coeff_seq(n: usize, at: impl Fn(usize) -> f64) -> f64 {
    assert!(n > 0);
    let mut r = at(0);
    for i in 1..n {
        let x = at(i);
        if x < r {
            r = x;
        }
    }
    r
}

/// The collinearity statistic of PWCoCo and GCTA-COJO,
/// `(1 - VectorXd::Constant(n, 1).array() / (diag_b.array() * B_i.diagonal().array())).maxCoeff()`:
/// the coefficient is `1 - 1 / (diag_b[i] * diag_inv[i])`, and the maximum is taken one coefficient
/// at a time (the sparse diagonal has no packet access).
pub fn collinearity_max(diag_b: &[f64], diag_inv: &[f64]) -> f64 {
    assert_eq!(diag_b.len(), diag_inv.len());
    max_coeff_seq(diag_b.len(), |i| 1.0 - 1.0 / (diag_b[i] * diag_inv[i]))
}

/// `2.0 * f.array() * (1.0 - f.array())`, element by element: `(2 * f) * (1 - f)`.
pub fn msx(f: &[f64]) -> Vec<f64> {
    f.iter().map(|&x| (2.0 * x) * (1.0 - x)).collect()
}
