// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Boost.Math as the R package BH holds it, one module per version: [`v190`] is Boost 1.90
//! (BH 1.90.0-1) compiled as R compiles a package on x86-64 with glibc 2.31, with Boost's
//! default policy (an error is an exception, returned here as `Err` with its message).
//!
//! Boost is distributed under the Boost Software License 1.0, which allows this port.
pub mod v190;
