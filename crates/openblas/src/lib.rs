// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Routines of OpenBLAS in the order of operations of its x86-64 kernels, so that a result
//! that rests on them can be reproduced with every bit, on every platform.
//!
//! OpenBLAS picks its kernels from the processor it runs on, and the kernels sum in different
//! orders: the same call gives other last bits on a Haswell-class processor (AVX2 and FMA:
//! Intel Haswell to Coffee Lake, AMD Zen to Zen 3) than on one with AVX-512. A routine here is
//! therefore named by the kernel it follows. `OPENBLAS_CORETYPE=Haswell` makes OpenBLAS itself
//! use that kernel on any processor that has AVX2.
pub mod v0330;
pub mod v0334;
pub mod v039;
