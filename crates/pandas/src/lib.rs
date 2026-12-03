// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! What pandas 2.3.3 does with tables on the way to a result: reading text tables with the
//! types and numbers `read_csv` gives them and writing them as `to_csv` does (`io`), its
//! statistics (`stats`), and the text of frames and series as they are printed (`display`).
//! The pinned original is pandas 2.3.3 with NumPy 2.4.3 on Python 3.13, without bottleneck
//! and numexpr.
pub mod display;
pub mod io;
pub mod stats;
