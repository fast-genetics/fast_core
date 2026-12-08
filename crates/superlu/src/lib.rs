// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! SuperLU's sparse direct solver, operation for operation, so that code ported from C++
//! that solves a sparse system through it (Armadillo's `spsolve()`) gives the bits the
//! original gives.
//!
//! The result of a sparse LU solve rests on integer decisions as much as on arithmetic: the
//! column order (COLAMD), the postorder of the elimination tree, the supernodes and the
//! pivot rows decide which numbers meet in which order, and the dense blocks go through the
//! BLAS the library is linked to. Each module is named after the version it follows:
//!
//! * [`v701`]: SuperLU 7.0.1 (32-bit indices, built with `USE_VENDOR_BLAS`, no fused
//!   multiply-adds in its own loops) over OpenBLAS 0.3.34 with the Haswell kernels on one
//!   thread (`fast_openblas::v0334`).
pub mod v701;
