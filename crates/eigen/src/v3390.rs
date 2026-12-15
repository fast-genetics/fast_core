// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Eigen 3.3.90, the development version that PWCoCo 1.1.1 bundles, as its README builds it:
//! `-std=c++17 -fopenmp`, no `-O`, no `-DNDEBUG` (assertions on), no `-march` (SSE2 packets, no
//! fused multiply-add).
//!
//! The files of Eigen behind PWCoCo's expressions (`Amd.h`, `SimplicialCholesky*.h`,
//! `SparseSelfAdjointView.h`, `TriangularSolver.h`, `SparseView.h`, the sparse products and
//! `SparseDot.h`, `Redux.h`, `Dot.h`) do the same operations in 3.3.90 and in 3.4.0, and the keys
//! of both versions (`tests/v3390_fixture.tsv`, `tests/v340_fixture.tsv`, the same inputs) agree
//! on every bit but two things: the sign of a NaN that an addition makes from two NaNs (which
//! follows the order of the operands in the instruction the compiler chose, -O0 here and -O3
//! there; the tests do not compare it) and `minCoeff()` / `maxCoeff()` of a dense vector, whose
//! last two lanes 3.3.90 combines with `_mm_min_sd` / `_mm_max_sd` (`lane0 < lane1 ? lane0 :
//! lane1`) and 3.4.0 with `std::min` (`lane1 < lane0 ? lane1 : lane0`): different only with a NaN
//! or zeros of both signs. Those two are here; everything else is [`crate::v340`]'s, re-exported.
pub use crate::v340::dense::{collinearity_max, cwise_dot, dot, max_coeff_seq, min_coeff_seq, msx, squared_norm, sum};
pub use crate::v340::kernels;
pub use crate::v340::products::{sparse_dot, sparse_row_times, times_diagonal_times, SparseVec};
pub use crate::v340::sparse::{amd_order, redux, redux_sum, ColMat, Ldlt, LowerMat};

/// `a.minCoeff()` of a dense vector (not empty): packets `_mm_min_pd(x, acc)`, the last two lanes
/// by `_mm_min_sd(lane0, lane1)`, the tail by `std::min(res, x)`. On `vectorD()` it is
/// [`Ldlt::diag_min`].
pub fn min_coeff(a: &[f64]) -> f64 {
    assert!(!a.is_empty());
    redux(a.len(), |i| a[i], |acc, x| if x < acc { x } else { acc }, |a0, a1| if a0 < a1 { a0 } else { a1 })
}

/// `a.maxCoeff()` of a dense vector (not empty), with `_mm_max_sd(lane0, lane1)`. On `vectorD()`
/// it is [`Ldlt::diag_max`].
pub fn max_coeff(a: &[f64]) -> f64 {
    assert!(!a.is_empty());
    redux(a.len(), |i| a[i], |acc, x| if x > acc { x } else { acc }, |a0, a1| if a0 > a1 { a0 } else { a1 })
}
