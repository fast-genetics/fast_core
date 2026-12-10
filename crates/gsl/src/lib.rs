// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Routines of the GNU Scientific Library, in its order of operations, so that a result that
//! rests on them can be reproduced with every bit, on every platform. One module per version
//! of the library; another version goes beside it under its own name.
pub mod v26;
