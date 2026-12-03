// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! numpy's routines as numpy 2.4.3 computes them on the pinned platform (Linux x86-64, the
//! reference BLAS and LAPACK 3.11.0), reproduced operation for operation.
pub mod linalg;
