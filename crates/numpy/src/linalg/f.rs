// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! Fortran's view of an array, so that the BLAS and LAPACK routines can be written line for
//! line as the Fortran writes them: an argument `A(I,J)` is an array that starts at that
//! element, indices count from 1, and two arguments may be parts of one array (as Fortran
//! passes `A(1,J)` and `A(1,J+1)`). The elements are `Cell`s, so overlapping views are safe
//! Rust; every access is checked against the end of the array.
use std::cell::Cell;

/// An array of `T` seen from one of its elements (Fortran's `X(*)`), indexed from 1.
#[derive(Clone, Copy)]
pub struct A<'a, T: Copy = f64>(pub &'a [Cell<T>]);

/// An array of integers (Fortran's `INTEGER IWORK(*)`).
pub type I<'a> = A<'a, isize>;

impl<'a, T: Copy> A<'a, T> {
    /// The view of a mutable slice.
    pub fn new(x: &'a mut [T]) -> A<'a, T> { A(Cell::from_mut(x).as_slice_of_cells()) }
    /// `X(i)`.
    #[inline(always)]
    pub fn g(self, i: isize) -> T { self.0[(i - 1) as usize].get() }
    /// `X(i) = v`.
    #[inline(always)]
    pub fn s(self, i: isize, v: T) { self.0[(i - 1) as usize].set(v) }
    /// The array that starts at `X(i)` (what Fortran passes for the argument `X(I)`). Past the
    /// end it is empty: Fortran passes such an address when the routine will not use it.
    #[inline(always)]
    pub fn at(self, i: isize) -> A<'a, T> {
        let k = (i - 1) as usize;
        A(if k <= self.0.len() { &self.0[k..] } else { &[] })
    }
    /// `A(i,j)` of a matrix with leading dimension `ld`.
    #[inline(always)]
    pub fn g2(self, i: isize, j: isize, ld: isize) -> T { self.0[((i - 1) + (j - 1) * ld) as usize].get() }
    /// `A(i,j) = v`.
    #[inline(always)]
    pub fn s2(self, i: isize, j: isize, ld: isize, v: T) { self.0[((i - 1) + (j - 1) * ld) as usize].set(v) }
    /// The array that starts at `A(i,j)`.
    #[inline(always)]
    pub fn at2(self, i: isize, j: isize, ld: isize) -> A<'a, T> { self.at(i + (j - 1) * ld) }
    pub fn len(self) -> usize { self.0.len() }
    pub fn is_empty(self) -> bool { self.0.is_empty() }
}

pub const ZERO: f64 = 0.0;
pub const ONE: f64 = 1.0;
pub const TWO: f64 = 2.0;
pub const HALF: f64 = 0.5;

/// 2^k for an exponent of a normal double.
pub const fn pow2(k: i32) -> f64 { f64::from_bits(((1023 + k) as u64) << 52) }

/// DLAMCH (INSTALL/dlamch.f) for IEEE double precision with rounding: 'E' (eps), 'S' (safe
/// minimum), 'B' (base), 'P' (eps * base), 'O' (overflow), 'U' (underflow).
pub fn dlamch(c: u8) -> f64 {
    match c {
        b'E' => pow2(-53),
        b'S' => f64::MIN_POSITIVE, // TINY; 1/HUGE is smaller
        b'B' => 2.0,
        b'P' => pow2(-52),
        b'O' => f64::MAX,
        b'U' => f64::MIN_POSITIVE,
        b'N' => 53.0,
        b'R' => 1.0,
        b'M' => -1021.0,
        b'L' => 1024.0,
        _ => panic!("dlamch: unknown argument"),
    }
}

/// Fortran's SIGN(a, b): |a| with the sign of b (gfortran honours the sign of a zero b).
#[inline(always)]
pub fn sign(a: f64, b: f64) -> f64 { a.abs().copysign(b) }

/// Fortran's MAX(a, b) of two doubles as GCC compiles it for x86-64 (maxsd: `a > b ? a : b`,
/// which gives b when either is a NaN). Where GCC swapped the operands the NaN case would
/// differ; the routines ported here meet a NaN in MAX and MIN only after a breakdown.
#[inline(always)]
pub fn fmax(a: f64, b: f64) -> f64 { if a > b { a } else { b } }
/// Fortran's MIN(a, b) (minsd: `a < b ? a : b`).
#[inline(always)]
pub fn fmin(a: f64, b: f64) -> f64 { if a < b { a } else { b } }
