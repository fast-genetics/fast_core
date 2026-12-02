// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Windows of a bgzip-compressed, tabix-indexed table, without htslib: the lines that
//! `tabix table C:start-end` prints (point records, a `.tbi` index). A table may name a
//! chromosome with or without "chr"; a query finds it either way. A truncated table, an index
//! of another table and a damaged block are errors, never a shorter window.
//!
//! Taken from susie_fast (`src/tabix.rs`, `src/pread.rs`, commit 824f2cb), with `query_with`
//! and `first_line` of cojo_fast (commit c4f188b).
pub mod pread;
mod tabix;

pub use pread::ReadAt;
pub use tabix::{first_line, Tbi};
