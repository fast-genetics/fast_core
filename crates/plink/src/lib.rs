// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! A PLINK 1 binary fileset (`.bed`, `.bim`, `.fam`) as PLINK 1.9 loads it, with what the
//! loader needs of PLINK's code: its reading of numbers and its wrapping of log messages.
//!
//! * `panel`: the fileset (`Panel::open`, and `Panel::open_with` for the fast path).
//! * `numfmt`: PLINK's reading and writing of numbers (`scan_double`, `dtoa_g`, ...).
//! * `wrap`: PLINK's log lines.
//! * `par`: work on several threads whose results come back in the order of the work.
//!
//! Taken from mr_fast (`crates/plink`, commit 15666e7) without a change to any computation.
//! What is refused with a message that starts with "mr_fast: not ported": a panel with a
//! variant on X, Y, XY or MT, with a `#CHROM` header line in its `.bim` file, or whose
//! `.bed` file is not variant-major (`Panel::not_ported`).
pub mod numfmt;
pub mod panel;
pub mod par;
pub mod wrap;

pub use panel::{Panel, Run, Stop};
