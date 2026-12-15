// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Dense kernels of Eigen, operation for operation, so that code ported from C++ that uses
//! Eigen gives the bits the original gives.
//!
//! The order of the floating-point operations of an Eigen expression is decided at compile
//! time by the instruction set and by the shape of the expression (a contiguous vector is
//! reduced in packets, a row of a column-major matrix one coefficient at a time). Each module
//! is named after the version and the build it follows:
//!
//! * [`v339`]: Eigen 3.3.9 compiled for x86-64 with SSE2 only (packets of two doubles, no
//!   fused multiply-add), which is what R's default compiler flags give RcppEigen 0.3.3.9.4.
//!
//! * [`v340`]: Eigen 3.4.0 with SSE2 only, as GCTA 1.95.4's release build has it: the sparse
//!   `SimplicialLDLT` with its AMD ordering, `solve(identity)`, the packed-genotype kernels (moved
//!   from cojo_fast), the reductions of dense vectors and the sparse products of COJO.
//! * [`v3390`]: Eigen 3.3.90 as PWCoCo 1.1.1 bundles and builds it (no optimisation, SSE2): the
//!   same as `v340` but for `minCoeff`/`maxCoeff` with a NaN or zeros of both signs.
//!
//! The packets are written out as pairs of doubles, so every platform gives the same bits. The
//! one use of vector instructions, in `v340::kernels` and the inverse of `v340::sparse::Ldlt`, is
//! an AVX2 path chosen at run time on x86-64 beside a portable one, with the same bits.
pub mod v339;
pub mod v340;
pub mod v3390;
