// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! R's `solve()` of a sparse symmetric matrix, as the package Matrix computes it through
//! CHOLMOD, with every bit: the fill-reducing ordering, the simplicial `L D L'`
//! factorisation and the two triangular solves.
//!
//! * [`v520`]: CHOLMOD 5.2.0 with AMD 3.3.1 (SuiteSparse 7.6.0, as Matrix 1.7-6 bundles
//!   them): `cholmod_analyze` with its default strategy, `cholmod_factorize` of a simplicial
//!   `L D L'`, `cholmod_solve` and `cholmod_spsolve` of the system `A x = b`.
//! * [`matrix176`]: what Matrix 1.7-6 does around them under R 4.5.2: `readMM`, the
//!   conversion of triplets to a `dsCMatrix`, `solve(<dsCMatrix>, b, sparse = TRUE)`, and the
//!   product of a dense row with the sparse solution.
//!
//! Another version of either goes beside these under its own name.
pub mod matrix176;
pub mod v520;
