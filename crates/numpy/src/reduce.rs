// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! NumPy's order of addition. `numpy.sum` over a one-dimensional array, and over the last
//! axis of a C-ordered array, is the pairwise summation of
//! `numpy/_core/src/umath/loops_utils.h.src` (`DOUBLE_pairwise_sum`): blocks of at most 128
//! numbers added with eight running sums, the blocks combined as a binary tree. A sum over
//! another axis is taken element by element in the order of that axis, starting from the
//! first element (`sum_rows`). Which of the two NumPy takes depends on the memory layout of
//! the array, not on the call; each function here says for which layout it stands.

/// `numpy.sum(a)` of a one-dimensional float64 array (any stride), of the last axis of a
/// C-ordered array, and of all elements of a contiguous array taken in memory order.
pub fn pairwise_sum(a: &[f64]) -> f64 { pairwise_by(a.len(), &|i| a[i]) }

/// The same over `n` values given by index: for a strided view, or values computed on the way.
/// The reduction starts from 0, to which the pairwise sum is added (so a sum of -0 only is 0).
pub fn pairwise_by(n: usize, at: &dyn Fn(usize) -> f64) -> f64 { 0.0 + pw(0, n, at) }

fn pw(start: usize, n: usize, at: &dyn Fn(usize) -> f64) -> f64 {
    if n < 8 {
        // starts with -0 so that a sum of -0 only stays -0
        let mut res = -0.0f64;
        for i in 0..n { res += at(start + i); }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        for (k, rk) in r.iter_mut().enumerate() { *rk = at(start + k); }
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, rk) in r.iter_mut().enumerate() { *rk += at(start + i + k); }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n { res += at(start + i); i += 1; }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pw(start, n2, at) + pw(start + n2, n - n2, at)
    }
}

/// `numpy.sum(a, axis=0)` of a C-ordered array of `rows` rows and `cols` columns (row-major
/// in `a`): each column is added row after row, starting from the first row; an array of one
/// column is added pairwise.
pub fn sum_rows(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(a.len(), rows * cols);
    if rows == 0 { return vec![0.0; cols]; }
    // a single column is one contiguous run of numbers, which NumPy adds pairwise
    if cols == 1 { return vec![pairwise_sum(a)]; }
    let mut out = a[..cols].to_vec();
    for i in 1..rows { for j in 0..cols { out[j] += a[i * cols + j]; } }
    out
}

/// `numpy.sum(a, axis=1)` of a C-ordered array: every row by pairwise summation.
pub fn sum_cols(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(a.len(), rows * cols);
    (0..rows).map(|i| pairwise_sum(&a[i * cols..(i + 1) * cols])).collect()
}

/// `numpy.mean(a)` of a one-dimensional array: the pairwise sum divided by the count.
pub fn mean(a: &[f64]) -> f64 { pairwise_sum(a) / a.len() as f64 }

/// `numpy.var(a, ddof)` of a one-dimensional array (`numpy/_core/_methods.py`, `_var`): the
/// mean, the squared deviations from it, their pairwise sum, divided by `n - ddof`.
pub fn var(a: &[f64], ddof: usize) -> f64 {
    let n = a.len();
    let m = pairwise_sum(a) / n as f64;
    let s = pairwise_by(n, &|i| { let d = a[i] - m; d * d });
    let div = n as f64 - ddof as f64;
    s / if div > 0.0 { div } else { 0.0 }
}

/// `numpy.std(a, ddof)`.
pub fn std(a: &[f64], ddof: usize) -> f64 { var(a, ddof).sqrt() }

/// `numpy.dot(a, b)` of two vectors on the reference BLAS (`ddot`): one running sum from 0.
/// Every element of a matrix product on the reference BLAS (`dgemm`, `dgemv`, `dsyrk`) is this
/// sum over the index that is summed, in increasing order.
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for (x, y) in a.iter().zip(b) { s += x * y; }
    s
}
