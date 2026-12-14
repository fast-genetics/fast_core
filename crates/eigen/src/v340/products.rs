// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Products of the sparse matrices of [`super::sparse`] with sparse and dense vectors, in Eigen
//! 3.4.0's order (`SparseCore/ConservativeSparseSparseProduct.h`, `SparseDenseProduct.h`,
//! `SparseDiagonalProduct.h`, `SparseDot.h`; the same files in 3.3.90). Each sum starts from +0,
//! as Eigen's destination does (`setZero()` or `Scalar res(0)`), and an entry stored with the
//! value 0 takes part in it. These are the expressions of GCTA-COJO's and PWCoCo's joint and
//! conditional estimates.
use super::sparse::ColMat;

/// A sparse vector: the rows (ascending) and values of its stored entries, explicit zeros included
/// (a column of a `SparseMatrix`).
#[derive(Clone, Copy, Debug)]
pub struct SparseVec<'a> {
    pub rows: &'a [usize],
    pub vals: &'a [f64],
}

impl ColMat {
    /// `m.diagonal()`: `coeff(i, i)`, 0 where nothing is stored.
    pub fn diagonal(&self) -> Vec<f64> {
        (0..self.n).map(|i| self.coeff(i, i)).collect()
    }
}

/// `z.transpose() * m` assigned to a dense vector (PWCoCo's `Z.col(j).transpose() * B_i`): for
/// each column c of `m`, over its stored entries (k, y) in the order of their rows, where `z` has
/// an entry z_k, `res[c] += z_k * y` (`sparse_sparse_to_dense_product_impl`).
pub fn sparse_row_times(z: SparseVec, m: &ColMat) -> Vec<f64> {
    let mut at = vec![usize::MAX; m.n];
    for (p, &r) in z.rows.iter().enumerate() {
        at[r] = p;
    }
    let mut res = vec![0.0f64; m.n];
    for (c, out) in res.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for q in m.colptr[c]..m.colptr[c + 1] {
            let p = at[m.row[q]];
            if p != usize::MAX {
                acc += z.vals[p] * m.val[q];
            }
        }
        *out = acc;
    }
    res
}

/// `z.dot(d)` of a sparse vector and a dense one (`SparseMatrixBase::dot(MatrixBase)`):
/// `res = 0`, then `res += z_k * d[k]` over the stored entries in order.
pub fn sparse_dot(z: SparseVec, d: &[f64]) -> f64 {
    let mut r = 0.0f64;
    for (&k, &v) in z.rows.iter().zip(z.vals) {
        r += v * d[k];
    }
    r
}

/// `m * diag.asDiagonal() * b` (PWCoCo's `B_N_i * D_N.asDiagonal() * b`): `res` = 0, then column
/// by column j, with `b_j = 1.0 * b[j]`, `res[i] += (m(i, j) * diag[j]) * b_j` over the stored
/// entries of the column (`sparse_time_dense_product_impl<..., ColMajor>` over
/// `sparse_diagonal_product_evaluator`).
pub fn times_diagonal_times(m: &ColMat, diag: &[f64], b: &[f64]) -> Vec<f64> {
    assert!(diag.len() == m.n && b.len() == m.n);
    let mut res = vec![0.0f64; m.n];
    for j in 0..m.n {
        let bj = 1.0 * b[j];
        for q in m.colptr[j]..m.colptr[j + 1] {
            res[m.row[q]] += (m.val[q] * diag[j]) * bj;
        }
    }
    res
}
