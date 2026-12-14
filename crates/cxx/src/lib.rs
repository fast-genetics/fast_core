// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE and THIRD_PARTY.md.
//! Numbers as text and text as numbers, as a C++ program gives them on Linux x86-64 with glibc
//! 2.39 and libstdc++ (g++ 13, the libstdc++ of GCC 14.2: Ubuntu 24.04), and as fmt 7.0.3 writes
//! them. Every function has its answer key from such a program (`tests/*_fixture.tsv`, made by
//! `validation/cxx/make_key.sh` in the image of PWCoCo 1.1.1, with its flags).
//!
//! * [`fmtg`]: cojo_fast's `src/fmtg.rs` (commit `0bdd019`), moved unchanged: C's `%.Ng` and so
//!   `ostream << double` ([`fmtg::fmt_g`], [`fmtg::write_g`]), and its `atof`, `atoi` and
//!   `has_number_prefix`, which differ from glibc's on a few kinds of text (see the module).
//! * [`ostream`]: `std::ostream << double` at a given precision (6 by default).
//! * [`glibc`]: `strtod` with `errno`, `strtol`, `atof`, `atoi`.
//! * [`libstdcxx`]: `std::stod`, `std::stoi` with their exceptions, and `istringstream >>`
//!   into `double`, `int`, `unsigned short`, `std::string`.
//! * [`fmt703`]: fmt 7.0.3's `{}`, `{:.Nf}`, `{:.Ne}`.
pub mod fmt703;
pub mod fmtg;
pub mod glibc;
pub mod libstdcxx;

/// `std::ostream << x` with the stream's default flags and the given precision (`precision(p)`;
/// 6 unless set): C's `%.<p>g`, `nan`, `-nan`, `inf`, `-inf`.
pub fn ostream(x: f64, precision: usize) -> String { fmtg::fmt_g(x, precision) }
