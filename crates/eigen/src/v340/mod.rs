// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Eigen 3.4.0 compiled for x86-64 with SSE2 and no fused multiply-add, as GCTA 1.95.4's release
//! build is (`-O3 -DNDEBUG`, no `-march`): what GCTA-COJO computes with it.
//!
//! * [`sparse`] and [`kernels`] are cojo_fast's `src/sparse.rs` and `src/kernels.rs` (commit
//!   `0bdd019`), moved here unchanged so that cojo_fast can take them from this crate with the
//!   same bits: `SimplicialLDLT<SparseMatrix<double, ColMajor, long long>>` with AMD ordering
//!   ([`sparse::Ldlt`]: `compute`, `diag` = `vectorD()`, `p` = `permutationP().indices()`,
//!   `inverse` = `solve(identity)` stored as Eigen's `sparseView()` stores it), Eigen's SSE2
//!   reduction ([`sparse::redux`], [`sparse::redux_sum`]), and the dot product and squared norm of
//!   centred genotypes packed two bits to a sample ([`kernels`]; an AVX2 path on x86-64 chosen at
//!   run time, a portable one elsewhere, the same bits).
//! * [`dense`] and [`products`] are new: the reductions of dense vectors, and the sparse products
//!   of the joint and conditional estimates.
//!
//! [`sparse::Ldlt::diag_min`] and [`sparse::Ldlt::diag_max`] (cojo_fast's) combine the two lanes
//! of the last packet as `_mm_min_sd` / `_mm_max_sd` do, which is Eigen 3.3.90's
//! `predux_min`/`predux_max`; Eigen 3.4.0 combines them with `std::min`/`std::max`. The two agree
//! unless `vectorD()` holds a NaN (2 of the 375 factorisations of the key, where they are compared
//! with [`crate::v3390`]'s); GCTA never factorises such a matrix. [`dense::min_coeff`] and
//! [`dense::max_coeff`] are 3.4.0's in every case.
//!
//! Every function here gives the same bits with Eigen 3.3.90 (PWCoCo 1.1.1's), shown by the keys
//! of both versions, except the minimum and the maximum of a vector with a NaN or zeros of both
//! signs: [`crate::v3390`] has those and takes everything else from here.
pub mod dense;
pub mod kernels;
pub mod products;
pub mod sparse;
