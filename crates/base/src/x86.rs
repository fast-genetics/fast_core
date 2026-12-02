// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Arithmetic of doubles whose NaN results are those of x86-64 (SSE2) on every processor.
//!
//! R's NA is a signalling NaN (its quiet bit is clear) with the payload 1954. When an operation
//! meets two NaNs, x86-64 returns the first operand, made quiet; ARM returns the signalling one
//! first. So `NaN * NA` is NaN on x86-64 and NA on arm64, and R itself prints different results
//! on the two. An operation without a NaN operand that is invalid (Inf - Inf, 0 * Inf) gives
//! the default NaN, which is negative on x86-64 and positive on arm64. These functions give
//! x86-64's result on both; without a NaN in or out they are the plain operation.
//!
//! The operands are taken in the order in which R's C source writes them (`a op b`, with `a`
//! first), which is the order the compiled R uses on x86-64.

const QUIET: u64 = 0x0008_0000_0000_0000;
const DEFAULT_NAN: u64 = 0xfff8_0000_0000_0000;

#[cold]
fn nan_result(a: f64, b: f64) -> f64 {
    if a.is_nan() { f64::from_bits(a.to_bits() | QUIET) }
    else if b.is_nan() { f64::from_bits(b.to_bits() | QUIET) }
    else { f64::from_bits(DEFAULT_NAN) }
}

/// `a + b`.
#[inline(always)]
pub fn add(a: f64, b: f64) -> f64 { let r = a + b; if r.is_nan() { nan_result(a, b) } else { r } }
/// `a - b`.
#[inline(always)]
pub fn sub(a: f64, b: f64) -> f64 { let r = a - b; if r.is_nan() { nan_result(a, b) } else { r } }
/// `a * b`.
#[inline(always)]
pub fn mul(a: f64, b: f64) -> f64 { let r = a * b; if r.is_nan() { nan_result(a, b) } else { r } }
/// `a / b`.
#[inline(always)]
pub fn div(a: f64, b: f64) -> f64 { let r = a / b; if r.is_nan() { nan_result(a, b) } else { r } }

#[cfg(test)]
mod tests {
    use super::*;
    const NA: f64 = f64::from_bits(0x7ff0_0000_0000_07a2);
    #[test]
    fn as_on_x86_64() {
        let nan = f64::NAN;
        assert_eq!(mul(nan, NA).to_bits(), nan.to_bits());
        assert_eq!(mul(NA, nan).to_bits(), 0x7ff8_0000_0000_07a2);
        assert_eq!(add(1.0, NA).to_bits(), 0x7ff8_0000_0000_07a2);
        assert_eq!(sub(f64::INFINITY, f64::INFINITY).to_bits(), DEFAULT_NAN);
        assert_eq!(mul(0.0, f64::INFINITY).to_bits(), DEFAULT_NAN);
        assert_eq!(div(0.0, 0.0).to_bits(), DEFAULT_NAN);
        assert_eq!(add(1.0, 2.0), 3.0);
        assert_eq!(mul(-0.0, 1.0).to_bits(), (-0.0f64).to_bits());
    }
}
