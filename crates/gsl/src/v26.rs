// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//! GSL 2.6, as the static binary of GEMMA 0.98.5 holds it (with glibc 2.31's maths functions
//! and OpenBLAS 0.3.9 behind its BLAS interface).
//!
//! * [`blas`]: the `gsl_blas_*` calls on GSL's row-major matrices (`ddot`, `daxpy`, `dgemv`,
//!   `dgemm`, `dger`).
//! * [`cdf`]: `gsl_cdf_chisq_Q`, `gsl_cdf_chisq_Qinv`, `gsl_cdf_fdist_Q`, `gsl_cdf_gaussian_P`.
//! * [`sf`]: the special functions under them (`gsl_sf_*_e`), value and error estimate.
//! * [`roots`]: the Brent and Newton solvers and the two convergence tests.
//! * [`eigen`]: `gsl_eigen_symm`.
//! * [`linalg`]: the LU routines (`gsl_linalg_LU_decomp`, `LU_invert`, `LU_solve`, `LU_lndet`,
//!   `LU_det`, `LU_sgndet`) and `gsl_linalg_cholesky_decomp1`, `cholesky_decomp`.
//!
//! GSL reports an error by calling its error handler and then goes on with a value. A
//! function here returns that value (what a caller sees that has turned the handler off);
//! the `_e` forms also say which error was reported first, which is where a program with a
//! handler that stops (GEMMA's raises SIGINT) would have stopped.
pub mod blas;
pub mod cdf;
pub mod eigen;
pub mod linalg;
pub mod roots;
pub mod sf;

/// GSL's status codes (`gsl_errno.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Status {
    /// `GSL_SUCCESS`
    Success = 0,
    /// `GSL_FAILURE`
    Failure = -1,
    /// `GSL_CONTINUE`: the iteration has not converged
    Continue = -2,
    /// `GSL_EDOM`: input domain error
    Edom = 1,
    /// `GSL_ERANGE`: output range error
    Erange = 2,
    /// `GSL_EFAULT`: invalid pointer
    Efault = 3,
    /// `GSL_EINVAL`: invalid argument supplied by the user
    Einval = 4,
    /// `GSL_EFAILED`: generic failure
    Efailed = 5,
    /// `GSL_EFACTOR`: factorization failed
    Efactor = 6,
    /// `GSL_ESANITY`: sanity check failed
    Esanity = 7,
    /// `GSL_ENOMEM`: malloc failed
    Enomem = 8,
    /// `GSL_EBADFUNC`: problem with the user-supplied function
    Ebadfunc = 9,
    /// `GSL_ERUNAWAY`: iterative process is out of control
    Erunaway = 10,
    /// `GSL_EMAXITER`: exceeded the maximum number of iterations
    Emaxiter = 11,
    /// `GSL_EZERODIV`: tried to divide by zero
    Ezerodiv = 12,
    /// `GSL_EBADTOL`: the tolerance given by the user is invalid
    Ebadtol = 13,
    /// `GSL_ETOL`: failed to reach the specified tolerance
    Etol = 14,
    /// `GSL_EUNDRFLW`: underflow
    Eundrflw = 15,
    /// `GSL_EOVRFLW`: overflow
    Eovrflw = 16,
    /// `GSL_ELOSS`: loss of accuracy
    Eloss = 17,
    /// `GSL_EROUND`: failed because of roundoff error
    Eround = 18,
    /// `GSL_EBADLEN`: matrix or vector lengths are not conformant
    Ebadlen = 19,
    /// `GSL_ENOTSQR`: the matrix is not square
    Enotsqr = 20,
    /// `GSL_ESING`: apparent singularity detected
    Esing = 21,
    /// `GSL_EDIVERGE`: integral or series is divergent
    Ediverge = 22,
}
impl Status {
    /// The integer GSL returns.
    pub fn code(self) -> i32 { self as i32 }
}

/// What GSL's error handler was told during a call: how often it was called, and the code of
/// the first call. With the default handler, or GEMMA's, the program ends at the first call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Errors {
    /// The number of calls of `gsl_error`.
    pub calls: u32,
    /// The code of the first call.
    pub first: Option<Status>,
}
impl Errors {
    /// `GSL_ERROR(reason, code)`: tell the handler, and hand the code back.
    #[inline]
    pub(crate) fn raise(&mut self, s: Status) -> Status {
        self.calls += 1;
        if self.first.is_none() { self.first = Some(s); }
        s
    }
}
