// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What NumPy 2.4.3 computes on the way to a result, bit for bit: the order in which it adds
//! (`reduce`), the statistics built on that (`stats`), and the text it gives to numbers and
//! arrays (`text`). The pinned original is NumPy 2.4.3 from conda-forge on Linux x86-64 with
//! the reference BLAS and LAPACK 3.11.0, with its AVX-512 code paths switched off
//! (`NPY_DISABLE_CPU_FEATURES`), so that `exp`, `log` and `pow` are the C library's.
pub mod reduce;
pub mod stats;
pub mod text;
