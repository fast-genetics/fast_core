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
thread_local! { static PORTABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

/// Whether the routines with fused multiply-adds take their copy built for AVX2 and FMA: on
/// x86-64 when the processor has both (looked up at run time), unless the thread is inside
/// [`with_portable_path`]. Elsewhere `f64::mul_add` is what there is: one instruction on
/// arm64, the C library's `fma` on a processor without the instruction. Both paths give the
/// same bits.
#[inline]
pub(crate) fn hw_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    { std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && !PORTABLE.with(|p| p.get()) }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Whether the routines that the library computes on the x87 unit ([`v0334::dnrm2`]) run on
/// it: on x86-64, unless the thread is inside [`with_portable_path`]. Elsewhere, and there,
/// the same arithmetic in integers (`fast_base::f80::F80`), with the same bits.
#[inline]
pub(crate) fn hw_x87() -> bool {
    #[cfg(target_arch = "x86_64")]
    { !PORTABLE.with(|p| p.get()) }
    #[cfg(not(target_arch = "x86_64"))]
    { false }
}

/// Runs `f` with the portable path of every routine on this thread: what a processor without
/// AVX2 and FMA runs, and the arithmetic of the x87 unit in integers. For the tests, which
/// hold both paths against the keys, and for measurements.
#[doc(hidden)]
pub fn with_portable_path<R>(f: impl FnOnce() -> R) -> R {
    let old = PORTABLE.with(|p| p.replace(true));
    let r = f();
    PORTABLE.with(|p| p.set(old));
    r
}

/// Whether this thread now takes the copies built for AVX2 and FMA.
#[doc(hidden)]
pub fn fma_path_in_use() -> bool { hw_fma() }

/// Whether this thread now runs the x87 routines on the x87 unit.
#[doc(hidden)]
pub fn x87_path_in_use() -> bool { hw_x87() }

/// A public routine that is `$imp` built twice: once for AVX2 and FMA, where a fused
/// multiply-add is one instruction, and once for every processor. The choice is made at run
/// time; the operations and their order are the same, so are the bits.
macro_rules! dispatch {
    ($(#[$m:meta])* $v:vis fn $name:ident = $imp:ident ( $($a:ident : $t:ty),* $(,)? ) $(-> $r:ty)?) => {
        $(#[$m])*
        #[allow(clippy::too_many_arguments)]
        $v fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[allow(clippy::too_many_arguments)]
                #[target_feature(enable = "avx2,fma")]
                unsafe fn hw($($a: $t),*) $(-> $r)? { $imp($($a),*) }
                // SAFETY: the processor has the features
                if crate::hw_fma() { return unsafe { hw($($a),*) }; }
            }
            $imp($($a),*)
        }
    };
}
pub(crate) use dispatch;

mod gemmk;
pub mod v0330;
pub mod v0334;
pub mod v039;
