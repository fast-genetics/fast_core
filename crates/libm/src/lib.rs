// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! The maths functions that R's results rest on, as glibc 2.39 computes them on x86-64 with
//! FMA (the variants glibc chooses on a processor with FMA and AVX2, and the code it runs on
//! Linux arm64), written in Rust so that every platform gives the same bits: `exp`, `log`,
//! `log2`, `log10`, `pow`, `log1p`, `expm1`, `sin`, `cos`, `acos`, and `lgamma` of non-negative
//! arguments.
//!
//! Each follows glibc's C source operation for operation. Where GCC fused a product into an
//! addition when it built the FMA variant (glibc is compiled with -ffp-contract=fast), the
//! port calls `fma`, and nowhere else; the places were read from the disassembly of Ubuntu
//! 24.04's libm.so.6 (GCC fuses a product only into additions and subtractions of the same
//! basic block that are its only uses). `f64::mul_add` is a single rounding on every platform.
//! Where glibc returns a NaN that came from an operation, the port returns the NaN that x86-64
//! gives (`invalid`, `nan2`), so a NaN argument keeps its payload and R's NA stays NA.
//!
//! The answer key is glibc itself (`tests/libm_fixture.tsv`, made by `validation/libm/gen.c`);
//! `examples/against_system.rs` compares with the machine's glibc on any number of inputs.
//!
//! Error reporting (errno, floating-point exceptions) is not reproduced: only the values.
mod acos;
mod asin_tables;
mod exp;
mod expm1;
mod lgamma;
mod log;
mod log10;
mod log1p;
mod log2;
mod pow;
mod sin;
mod sin_tables;
mod tables;
pub mod v231;
mod atan;
mod tan;
mod tan_tables;
mod atan_tables;

/// Whether the processor has FMA; the answer is cached by std.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn hw_fma() -> bool { std::is_x86_feature_detected!("fma") }

/// A public function: on x86-64 a copy built with the FMA instruction, taken when the processor
/// has it, beside the portable one, where `f64::mul_add` calls the C library's `fma`. Both give
/// the same bits (a fused multiply-add is rounded once either way); only the speed differs.
macro_rules! public {
    ($(#[$m:meta])* $name:ident = $path:path; ($($a:ident),*)) => {
        $(#[$m])*
        #[inline]
        pub fn $name($($a: f64),*) -> f64 {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "fma")]
                unsafe fn with_fma($($a: f64),*) -> f64 { $path($($a),*) }
                if hw_fma() {
                    // SAFETY: the processor has FMA, the one feature the copy is built with.
                    return unsafe { with_fma($($a),*) };
                }
            }
            $path($($a),*)
        }
    };
}

public!(/// e^x.
    exp = exp::exp; (x));
public!(/// The natural logarithm.
    log = log::log; (x));
public!(/// The logarithm to base 2.
    log2 = log2::log2; (x));
public!(/// The logarithm to base 10.
    log10 = log10::log10; (x));
public!(/// x to the power y.
    pow = pow::pow; (x, y));
public!(/// log(1 + x).
    log1p = log1p::log1p; (x));
public!(/// e^x - 1.
    expm1 = expm1::expm1; (x));
public!(/// The sine.
    sin = sin::sin; (x));
public!(/// The cosine.
    cos = sin::cos; (x));
public!(/// The arc cosine.
    acos = acos::acos; (x));
public!(/// log|Γ(x)| for x >= 0, for |x| < 2^-70, and for ±inf and NaN.
    ///
    /// # Panics
    /// On a negative x of magnitude at least 2^-70, which is not ported (R's `lbeta`, the only
    /// caller, never passes one).
    lgamma = lgamma::lgamma; (x));

public!(/// The arc tangent of glibc 2.31, correctly rounded ([`v231::atan`]).
    #[doc(hidden)]
    atan_v231 = atan::atan; (x));

#[inline(always)]
pub(crate) fn asuint64(x: f64) -> u64 { x.to_bits() }
#[inline(always)]
pub(crate) fn asdouble(x: u64) -> f64 { f64::from_bits(x) }
#[inline(always)]
pub(crate) fn fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }

/// glibc's `__math_invalid(x)`, `(x - x) / (x - x)` on x86-64: a NaN argument comes back quiet
/// with its sign and payload (R's NA stays NA), any other gives the default NaN of x86-64.
#[inline(never)]
pub(crate) fn invalid(x: f64) -> f64 { if x.is_nan() { quiet(x) } else { f64::from_bits(0xfff8_0000_0000_0000) } }
/// A NaN made quiet, as an x86-64 operation returns its NaN operand.
#[inline(always)]
pub(crate) fn quiet(x: f64) -> f64 { f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000) }
/// `a op b` on x86-64 when one of them is a NaN: the first NaN operand, made quiet.
#[inline(always)]
pub(crate) fn nan2(a: f64, b: f64) -> f64 { if a.is_nan() { quiet(a) } else { quiet(b) } }

/// The functions as methods of `f64`, named apart from the standard library's (which call the
/// C library of the platform): `x.glibc_exp()` in place of `x.exp()`, and so on.
pub trait Glibc {
    fn glibc_exp(self) -> f64;
    fn glibc_ln(self) -> f64;
    fn glibc_log2(self) -> f64;
    fn glibc_log10(self) -> f64;
    fn glibc_powf(self, y: f64) -> f64;
    fn glibc_ln_1p(self) -> f64;
    fn glibc_exp_m1(self) -> f64;
    fn glibc_sin(self) -> f64;
    fn glibc_cos(self) -> f64;
    fn glibc_acos(self) -> f64;
}
impl Glibc for f64 {
    #[inline(always)] fn glibc_exp(self) -> f64 { exp(self) }
    #[inline(always)] fn glibc_ln(self) -> f64 { log(self) }
    #[inline(always)] fn glibc_log2(self) -> f64 { log2(self) }
    #[inline(always)] fn glibc_log10(self) -> f64 { log10(self) }
    #[inline(always)] fn glibc_powf(self, y: f64) -> f64 { pow(self, y) }
    #[inline(always)] fn glibc_ln_1p(self) -> f64 { log1p(self) }
    #[inline(always)] fn glibc_exp_m1(self) -> f64 { expm1(self) }
    #[inline(always)] fn glibc_sin(self) -> f64 { sin(self) }
    #[inline(always)] fn glibc_cos(self) -> f64 { cos(self) }
    #[inline(always)] fn glibc_acos(self) -> f64 { acos(self) }
}

/// The portable paths themselves, without the FMA copy, for the tests (a processor without FMA
/// runs these).
#[doc(hidden)]
pub mod portable {
    pub use crate::acos::acos;
    pub use crate::exp::exp;
    pub use crate::expm1::expm1;
    pub use crate::lgamma::lgamma;
    pub use crate::log::log;
    pub use crate::log10::log10;
    pub use crate::log1p::log1p;
    pub use crate::log2::log2;
    pub use crate::pow::pow;
    pub use crate::sin::{cos, sin};
}
