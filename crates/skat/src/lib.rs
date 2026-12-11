// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The p-values of the R package SKAT from a score vector and its covariance matrix, as the
//! package computes them inside R: one module per version of the package and of what it runs
//! on. [`v225`] is SKAT 2.2.5 under R 4.5.2 linked to OpenBLAS 0.3.34 (Haswell kernels, one
//! thread) on glibc 2.31.
// The loops are written as the C and R originals write them.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::neg_cmp_op_on_partial_ord)]
pub mod v225;
