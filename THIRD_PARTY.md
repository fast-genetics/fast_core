# Third-party work this library is built on

fast_core is distributed under the GNU General Public License, version 3 or (at your option)
any later version (see `LICENSE`). Its routines follow the code of other projects operation
for operation. This file lists, per part, the files that were followed. (Taken from mr_fast's
`THIRD_PARTY.md` at commit 15666e7, for the parts that are here.)

## R 4.3.3 (GPL-2 or later, the R Core Team and contributors)

* `crates/rlib/src/rng.rs`: `src/main/RNG.c`, `src/main/random.c` (`do_sample`),
  `src/main/unique.c` (`do_sample2`), `src/library/base/R/sample.R`,
  `src/library/stats/src/random.c`, `src/nmath/snorm.c`, `rnorm.c`, `runif.c`.
* `crates/rlib/src/nmath/`: `src/main/arithmetic.c` (`R_pow`, `R_pow_di`) and, of `src/nmath`,
  `pnorm.c`, `qnorm.c`, `dnorm.c`, `pt.c`, `pbeta.c`, `toms708.c`, `pf.c`, `pbinom.c`,
  `dbinom.c`, `dpois.c`, `bd0.c`, `stirlerr.c`, `gamma.c`, `lgamma.c`, `lgammacor.c`,
  `chebyshev.c`, `lbeta.c`, `beta.c`, `cospi.c`, `pgamma.c`, `pchisq.c`, `dgamma.c`, `qgamma.c`,
  `qchisq.c`, `qbeta.c`, `qf.c`, `fmax2.c`, `fmin2.c`, `dpq.h`, `nmath.h`;
  `src/library/stats/R/binom.test.R`. Several of these carry notices of their own:
  `toms708.c` is ACM TOMS 708 (Didonato and Morris); `pgamma.c` and `bd0.c` are in part
  copyright Morten Welinder; `bd0.c`, `dbinom.c`, `dpois.c` and `stirlerr.c` Catherine Loader;
  `qnorm.c` is algorithm AS 241 (Wichura); `pnorm.c` follows Cody; `qgamma.c` AS 91 and
  AS 239; `qbeta.c` AS 109.
* `crates/rstats/src/stats/`: `src/main/summary.c`, `cum.c`, `sort.c`, `qsort-body.c`, `seq.c`;
  `src/appl/dqrdc2.f`, `dqrls.f`, `dqrsl.f`, `dqrutl.f`, `optim.c`; `src/nmath/dnorm.c`;
  `src/library/stats/src/cov.c`, `lm.c`, `massdist.c`, `fft.c`, `fourier.c`, `approx.c`,
  `optim.c`, `optimize.c`; `src/library/stats/R/cor.R`, `sd.R`, `median.R`, `mad.R`, `quantile.R`,
  `weighted.mean.R`, `lm.R`, `density.R`, `bandwidths.R`, `approx.R`, `optim.R`, `optimize.R`;
  `src/library/base/R/mean.R`, `range.R`, `sort.R`. `fft.c` is R's translation of
  Singleton's mixed-radix FFT, `qsort-body.c` Singleton's CACM algorithm 347, and the
  Nelder-Mead routine is from J. C. Nash.
* `crates/rstats/src/linalg/`: `src/main/array.c` (`matprod`, `simple_matprod`), `src/modules/lapack/Lapack.c`
  (`La_solve`, `La_chol2inv`), `src/library/base/R/solve.R`, `diag.R`, `qr.R`, `chol.R`,
  `eigen.R`.

`crates/rstats/src/text.rs` follows `src/main/format.c` (`scientific`, `formatReal`,
`encodeReal`), `src/library/base/R/merge.R`, and R's ordering of character vectors, which R
takes from the ICU library: the order of the printable ASCII characters in the Unicode
collation (CLDR root) was read from R's own output (`tests/fixtures/text_names.txt`), not
from ICU's data. `crates/rstats/src/pow10l.rs` holds values that glibc's `powl` returned.

## Reference BLAS and LAPACK (modified BSD; University of Tennessee, University of California Berkeley, University of Colorado Denver, NAG Ltd.)

* `crates/rstats/src/linalg/blas.rs`, `lapack.rs`: of the BLAS `ddot`, `daxpy`, `dscal`,
  `dnrm2`, `dasum`, `idamax`, `dgemv`, `dgemm`, `dsyrk`, `dtrsm`, `dtrsv`, `dtrmv`; of LAPACK
  `dgesv`, `dgetrf`, `dgetrf2`, `dgetrs`, `dlaswp`, `dlange`, `dgecon`, `dlacn2`, `dlatrs`,
  `drscl`, `dlabad`, `dpotri`, `dtrtri`, `dtrti2`, `dlauum`, `dlauu2`, `dlamch`. Read in R's
  bundled copy (LAPACK 3.11.0) and checked against the installed 3.12.0.

* `crates/numpy/src/linalg/`: LAPACK 3.11.0 as NumPy calls it (`dgelsd` with `dlalsd` and the
  divide and conquer routines, `dgeqrf`, `dormqr`, `dgebrd`, `dormbr`, `dgesdd` for the values,
  `dbdsdc`, `dlasdq`, `dbdsqr`, `dlasq1` to `dlasq6`, `dgesv`, `dgetrf`, `dgetrf2`, `dgetrs`) and
  the BLAS routines under them, each ported from the Fortran of that version.

## R 4.5.2 (GPL-2 or later, the R Core Team and contributors)

* `crates/rstats/src/serialize.rs`: `src/main/serialize.c`, `src/main/saveload.c` and the
  compact classes of `src/main/altclasses.c` (the format of `save()` and `saveRDS()`).
* `crates/r_openblas/src/linpack.rs`: `src/appl/dqrdc2.f`, `dqrsl.f`, `dqrls.f`.
* `crates/r_openblas/src/lib.rs` and `glm.rs`: `src/library/base/R/qr.R`,
  `src/library/stats/R/lm.R` (`lm.fit`), `glm.R` (`glm.fit`), `family.R`,
  `src/library/stats/src/family.c`, `src/main/array.c` (matrix products),
  `src/modules/lapack/Lapack.c` (`solve`).

## OpenBLAS 0.3.34 and 0.3.30 (BSD-3-Clause, the OpenBLAS project; parts from GotoBLAS2, the University of Texas at Austin)

`crates/openblas` follows, operation for operation, the x86-64 Haswell kernels and the
drivers above them: `kernel/x86_64/*_microk_haswell-2.c` and the assembly kernels of
`sgemm`, `dgemm`, `sgemv` and `dgemv`, `kernel/x86_64/ddot.c`, `daxpy.c`, `dscal.c`,
`dgemv_n_4.c`, `dgemv_t_4.c`, `sgemv_n_4.c`, `sgemv_t_4.c`, `nrm2_sse2.S`,
`kernel/generic/trsm_kernel_*.c`, `driver/level2/trsv_*.c`, `driver/level3/gemm.c`,
`level3.c`, `trsm_L.c`, `lapack/getrf/getrf_single.c`, `getf2`, `getrs`, `potf2`, `trti2`,
`lauu2`. The order of the operations in the compiled library was read from its machine code.

## psych 2.4.1 (GPL-2 or later, William Revelle)

* `crates/rlib/src/nmath/tests_stat.rs`: `R/r.test.R` (the branch for two independent
  correlations), `fisherz`, `fisherz2r`.

## glibc 2.39 (LGPL-2.1 or later, the Free Software Foundation and contributors)

* `crates/libm/src/exp.rs`, `log.rs`, `log2.rs`, `pow.rs` and the tables in `tables.rs`:
  `sysdeps/ieee754/dbl-64/e_exp.c`, `e_exp_data.c`, `e_log.c`, `e_log_data.c`, `e_log2.c`,
  `e_log2_data.c`, `e_pow.c`, `e_pow_log_data.c`, `math_config.h` (written by Szabolcs Nagy
  of Arm).
* `crates/libm/src/sin.rs` and `sin_tables.rs`: `sysdeps/ieee754/dbl-64/s_sin.c`, `usncs.h`,
  `sincostab.c`, `branred.c`, `branred.h` (the IBM Accurate Mathematical Library).
* `crates/libm/src/acos.rs` and `asin_tables.rs`: `sysdeps/ieee754/dbl-64/e_asin.c`,
  `uasncs.h`, `asincos.tbl`, `root.tbl`, `powtwo.tbl` (the IBM Accurate Mathematical Library),
  and the wrapper `math/w_acos_compat.c`.
* `crates/libm/src/log1p.rs`, `expm1.rs`, `lgamma.rs`, `log10.rs`: `sysdeps/ieee754/dbl-64/s_log1p.c`,
  `s_expm1.c`, `e_lgamma_r.c`, `e_log10.c`, which come from Sun's fdlibm and carry its notice:

  > Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
  >
  > Developed at SunPro, a Sun Microsystems, Inc. business.
  > Permission to use, copy, modify, and distribute this
  > software is freely granted, provided that this notice
  > is preserved.

  `s_log1p.c` was modified by Naohiko Shimizu (Tokai University, 1997).
* The places where GCC fused a multiplication into an addition when it built glibc's FMA
  variants (`sysdeps/x86_64/fpu/multiarch`, `-mfma -mavx2`) were read from the machine code of
  Ubuntu 24.04's `libm.so.6` (package version 2.39-0ubuntu8.12).

## data.table 1.14.10 and 1.18.6.1 (MPL-2.0, Matt Dowle, Arun Srinivasan and contributors)

* `crates/base/src/fread.rs`: `parse_double_regular_core` of `src/fread.c` in both versions;
  `crates/base/src/fread_tables.rs`: the constants of `src/freadLookups.h`, as GCC stores them.

## susie_fast and cojo_fast (GPL-3.0-or-later, fast-genetics)

* `crates/base/src/ld.rs`: the x87 loops of susie_fast's `src/ld80.rs` (commit 824f2cb).
* `crates/tabix`: susie_fast's `src/tabix.rs` and `src/pread.rs` (commit 824f2cb), with
  `query_with` and `first_line` of cojo_fast's `src/tabix.rs` (commit c4f188b). The `.bgz`
  and `.tbi` files of its key were made by htslib 1.19 (MIT/Expat).

## SciPy 1.15.0 (BSD-3-Clause, the SciPy developers)

* `crates/scipy/src/lib.rs`: `scipy/stats/_distn_infrastructure.py` (`rv_continuous.sf`, `isf`,
  `pdf`), `scipy/stats/_continuous_distns.py` (`chi2_gen`, `norm_gen`, `t_gen`, `_norm_pdf`).
* `crates/scipy/src/cephes.rs` and `igam_coeff.rs`: of `scipy/special/xsf/cephes/`, `polevl.h`,
  `trig.h`, `gamma.h`, `zeta.h`, `unity.h`, `lanczos.h`, `ndtr.h`, `ndtri.h`, `igam.h`,
  `igam_asymp_coeff.h`, `igami.h`, `chdtr.h`, `const.h`. These are the Cephes Math Library
  (Copyright 1984-2000 by Stephen L. Moshier; SciPy distributes it under the 3-clause BSD
  licence with the author's permission) as SciPy changed it; `lanczos.h` and `igami.h` were
  formed from Boost.Math ((C) Copyright John Maddock 2006, Boost Software License 1.0), and
  `igami.h` follows Didonato and Morris (ACM TOMS 12, 1986).
* `crates/scipy/src/cdflib.rs`: `scipy/special/cdflib.c` (Copyright 2024 SciPy developers,
  BSD-3-Clause; SciPy's C rewrite of the public-domain Fortran CDFLIB of Brown, Lovato and
  Russell, whose `bratio` is ACM TOMS 708 by Didonato and Morris) and the `stdtr` wrapper of
  `scipy/special/_cdflib_wrappers.pxd`.
* numpy 2.4.3 (BSD-3-Clause) only through what `norm.pdf` computes with it.

* `crates/dcdflib`: cojo_fast's `src/stat.rs` (commit 8cd1cd7).

## DCDFLIB (public domain; Barry Brown, James Lovato, Kathy Russell, University of Texas)

* `crates/dcdflib/src/lib.rs`: `cumchi`, `cumgam`, `gratio`, `erf1`, `erfc1` and `exparg` of
  `dcdflib.cpp` as GCTA 1.95.4 carries it, for the one call GCTA makes (`cdfchi` with one
  degree of freedom). The key was computed by that file.

* `crates/dcdflib/src/lib.rs`, module `o0`: the same functions as PWCoCo 1.1.1 carries them
  (`src/dcdflib.cpp`), built without optimisation; the key was computed by that file.

## OpenBLAS 0.3.30 (BSD-3-Clause, the OpenBLAS Project) and Armadillo 15.0 (Apache-2.0, Conrad Sanderson and Ryan Curtin)

* `crates/openblas/src/v0330.rs`: `kernel/x86_64/sdot.c` with its microkernel
  `sdot_microk_haswell-2.c`; and the loop of Armadillo's `dot` for vectors of up to 32
  elements (`op_dot` of `armadillo_bits`, as RcppArmadillo 15.0 carries it). The answer key
  holds results computed by OpenBLAS through RcppArmadillo.

## SuiteSparse, CHOLMOD's Check module (LGPL-2.1 or later, Timothy A. Davis)

* `crates/rstats/src/matrixmarket.rs`: `CHOLMOD/Check/cholmod_write.c` (`cholmod_write_sparse`,
  `print_value`), which the R package Matrix (GPL-2 or later, Douglas Bates, Martin Maechler
  and Mikael Jagan) calls for `writeMM()`. The answer key holds files written by Matrix 1.7-4.

## musl (MIT)

* `ldexp` in `crates/rlib/src/nmath/mod.rs` follows the steps of musl's `scalbn`.

## Eigen 3.3.9 (MPL-2.0, Benoît Jacob, Gaël Guennebaud and the Eigen contributors)

* `crates/eigen/src/v339.rs`: `Eigen/src/Core/Redux.h`, `Visitor.h`, `ProductEvaluators.h`,
  `arch/SSE/PacketMath.h`, `arch/SSE/MathFunctions.h` (`pexp<Packet2d>`, which is the
  exponential of the Cephes Math Library, Stephen L. Moshier, as adapted by Julien Pommier and
  the Eigen authors), `products/GeneralMatrixMatrix.h`, `GeneralBlockPanelKernel.h`,
  `GeneralMatrixVector.h`, `GeneralMatrixMatrixTriangular.h`, `TriangularSolverMatrix.h`,
  `Cholesky/LLT.h`. Eigen is distributed under the Mozilla Public License 2.0, which allows
  its code to be combined with and distributed under the GNU GPL version 3 or later
  (section 3.3, a "Larger Work" under a Secondary License); the text of the MPL is at
  https://www.mozilla.org/MPL/2.0/.

## Eigen 3.4.0 and 3.3.90 (MPL-2.0, Gael Guennebaud, Benoit Jacob and the Eigen contributors)

* `crates/eigen/src/v340/sparse.rs` and `kernels.rs` (moved unchanged from cojo_fast's
  `src/sparse.rs` and `src/kernels.rs`, commit `0bdd019`), `v340/dense.rs`, `v340/products.rs`
  and `v3390.rs` repeat, operation for operation, `Eigen/src/SparseCholesky/SimplicialCholesky.h`,
  `SimplicialCholesky_impl.h`, `Eigen/src/OrderingMethods/Amd.h`,
  `Eigen/src/SparseCore/SparseSelfAdjointView.h`, `TriangularSolver.h`, `SparseView.h`,
  `SparseDenseProduct.h`, `SparseDiagonalProduct.h`, `SparseDot.h`, `ConservativeSparseSparseProduct.h`,
  `Eigen/src/Core/Redux.h`, `Dot.h` and `arch/SSE/PacketMath.h` of Eigen 3.4.0 and of the
  Eigen 3.3.90 that PWCoCo 1.1.1 bundles:

      Copyright (C) 2008-2012 Gael Guennebaud <gael.guennebaud@inria.fr>
      Copyright (C) 2006-2008 Benoit Jacob <jacob.benoit.1@gmail.com>

      This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a
      copy of the MPL was not distributed with this file, You can obtain one at
      http://mozilla.org/MPL/2.0/.

  The MPL allows this code to be combined with and distributed under the GNU GPL version 3 or
  later (section 3.3). `SimplicialCholesky_impl.h` is in turn an adaptation of the LDL package
  of Timothy A. Davis (LDL Copyright (c) 2005 by Timothy A. Davis, LGPL 2.1 or later).
* `amd_order` in `crates/eigen/src/v340/sparse.rs` follows Eigen's `Amd.h`, itself a port of
  `cs_amd` of CSparse (Copyright (c) 2006, Timothy A. Davis, http://www.suitesparse.com), free
  software under the GNU Lesser General Public License 2.1 or later, which allows the
  combination with GPL code (https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html).

## fmt 7.0.3 (MIT, Victor Zverovich and the fmt contributors)

* `crates/cxx/src/fmt703.rs` follows `format.h` and `format-inl.h` of fmt 7.0.3 as spdlog 1.8.1
  bundles it (`grisu_gen_digits`, `fixed_handler`, `grisu_shortest_handler`, `fallback_format`,
  `bigint`, `format_float`, the tables of cached powers of ten, and the layout of `{}`,
  `{:.Nf}`, `{:.Ne}`):

      Copyright (c) 2012 - present, Victor Zverovich

      Permission is hereby granted, free of charge, to any person obtaining a copy of this
      software and associated documentation files (the "Software"), to deal in the Software
      without restriction, including without limitation the rights to use, copy, modify, merge,
      publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
      to whom the Software is furnished to do so, subject to the following conditions:

      The above copyright notice and this permission notice shall be included in all copies or
      substantial portions of the Software.

      THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
      INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
      PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
      FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
      OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
      DEALINGS IN THE SOFTWARE.

## glibc 2.39 (LGPL-2.1-or-later) and libstdc++ of GCC 14 (GPL-3.0-or-later with the GCC Runtime Library Exception)

* `crates/cxx/src/glibc.rs` computes the results that glibc's `strtod`, `strtol`, `atof` and
  `atoi` give (`stdlib/strtod_l.c`, `strtol_l.c`, the `ERANGE` rules of `round_and_return`),
  checked against glibc 2.39 itself; `crates/cxx/src/libstdcxx.rs` follows libstdc++'s
  `std::stod`, `std::stoi` (`ext/string_conversions.h`, `__stoa`), the `istream` sentry and
  `num_get::_M_extract_float`, `_M_extract_int` and `__convert_to_v` (`bits/locale_facets.tcc`,
  `config/locale/generic/c_locale.cc`), (C) the Free Software Foundation. Both are free
  software whose licences allow their logic to be followed in GPL-3.0-or-later code. The
  `fmtg` module, moved from cojo_fast, reproduces glibc's `printf("%.*g")`.

## MPFR and Rmpfr

* `crates/mpfr` follows no code of MPFR (LGPL-3.0-or-later, the MPFR developers) or of Rmpfr
  (GPL-2-or-later, Martin Maechler): it computes the correctly rounded results that MPFR is
  specified to return, and how Rmpfr hands a double to MPFR (a whole number as an integer)
  was read from Rmpfr's `src/Ops.c`. Its answer key holds results computed by Rmpfr 0.9-5 on
  MPFR 4.2.1.
* `crates/rlib/src/nmath/mod.rs`, `fround`: `src/nmath/fround.c` of R 4.3.3.

The `.tsv` answer key of `crates/libm` holds results computed by glibc, that of `crates/scipy`
results computed by scipy; the other fixtures hold results computed by R.

## NumPy 2.4.3 (BSD-3-Clause, the NumPy developers)

* `crates/numpy/src/reduce.rs`: the pairwise summation of
  `numpy/_core/src/umath/loops_utils.h.src`, and `_mean`, `_var` of `numpy/_core/_methods.py`.
* `crates/numpy/src/stats.rs`: `median`, `cov` (`numpy/lib/_function_base_impl.py`), `linspace`
  (`numpy/_core/function_base.py`).
* `crates/numpy/src/text.rs`: `FloatingFormat` and `_formatArray` of
  `numpy/_core/arrayprint.py`; the digits are those of NumPy's Dragon4 (Ryan Juckett's
  algorithm, MIT) and of Python's `repr` (David Gay's `dtoa`), obtained here from Rust's
  formatter.
* `crates/numpy/src/linalg/mod.rs`: what `numpy/linalg/_linalg.py` and `umath_linalg.cpp` do
  around LAPACK.
* `crates/pandas/src/stats.rs`: `percentile` of `numpy/lib/_function_base_impl.py`, and the
  order of `argsort` (x86-simd-sort, BSD-3-Clause, Intel Corporation, as NumPy ships it).

## pandas 2.3.3 (BSD-3-Clause, the pandas development team)

* `crates/pandas/src/io.rs` and `io/`: `pandas/_libs/src/parser/tokenizer.c`,
  `pandas/_libs/parsers.pyx`, `pandas/io/parsers/`, `pandas/io/formats/csvs.py`.
* `crates/pandas/src/stats.rs`: `pandas/core/nanops.py`, `nancorr` of `pandas/_libs/algos.pyx`,
  `pandas/core/methods/describe.py`.
* `crates/pandas/src/display.rs`: `pandas/io/formats/format.py`, `string.py`, `printing.py`.

## SuperLU 7.0.1 (BSD-3-Clause, The Regents of the University of California, through Lawrence Berkeley National Laboratory) and COLAMD 2.9.1 (BSD-3-Clause, Timothy A. Davis and Stefan Larimore, as SuperLU carries it)

* `crates/superlu/src/v701.rs`: `SRC/dgssv.c`, `get_perm_c.c` (`get_colamd`), `sp_preorder.c`,
  `sp_coletree.c`, `relax_snode.c`, `dgstrf.c`, `dsnode_dfs.c`, `dsnode_bmod.c`, `dpanel_dfs.c`,
  `dpanel_bmod.c`, `dcolumn_dfs.c`, `dcolumn_bmod.c`, `dcopy_to_ucol.c`, `dpivotL.c`,
  `dpruneL.c`, `util.c` (`fixupL`), `dgstrs.c`, `sp_ienv.c`.
* `crates/superlu/src/v701/colamd.rs`: `SRC/colamd.c`.
* `validation/superlu/gen_dgssv.c` calls the library to make the answer key.

## Matrix 1.7-6 (GPL-2 or later; Douglas Bates, Martin Maechler, Mikael Jagan and contributors) with the SuiteSparse 7.6.0 it bundles: CHOLMOD 5.2.0 (Timothy A. Davis and, for the Modify and Supernodal parts not used here, William W. Hager and others; the Cholesky and Utility modules LGPL-2.1-or-later, the MatrixOps module GPL-2.0-or-later) and AMD 3.3.1 (BSD-3-Clause; Timothy A. Davis, Patrick R. Amestoy, Iain S. Duff)

* `crates/cholmod/src/v520/amd.rs`: `src/SuiteSparse/AMD/Source/amd_2.c`, `amd_postorder.c`,
  `amd_post_tree.c` (BSD-3-Clause).
* `crates/cholmod/src/v520.rs`: of `src/SuiteSparse/CHOLMOD/Cholesky` (LGPL-2.1-or-later)
  `cholmod_analyze.c`, `cholmod_amd.c`, `cholmod_etree.c`, `cholmod_postorder.c`,
  `cholmod_rowcolcounts.c` (its result; the counts are made by walking the rows),
  `cholmod_factorize.c`, `cholmod_rowfac.c` with `t_cholmod_rowfac_worker.c`,
  `cholmod_solve.c` with `t_cholmod_solve_worker.c`, `t_cholmod_psolve_worker.c`,
  `t_cholmod_lsolve_template.c`, `t_cholmod_ltsolve_template.c`, `cholmod_spsolve.c` with
  `t_cholmod_spsolve_worker.c`; of `src/SuiteSparse/CHOLMOD/Utility` (LGPL-2.1-or-later)
  `t_cholmod_copy.c` with `t_cholmod_copy_worker.c`, `t_cholmod_transpose_sym.c` with its
  workers, `t_cholmod_ptranspose.c`.
* `crates/cholmod/src/matrix176.rs`: of Matrix, `R/HBMM.R` (`readMM`), `R/solve.R`,
  `src/coerce.c` (`tsort`), `src/subscript.c` (`CsparseMatrix_subscript_2ary`, `keep_sy`),
  `src/sparse.c` (`sparse_diag_set`, `sparse_diag_get`), `src/factor.c` (`dpCMatrix_trf`),
  `src/solve.c` (`CHMfactor_solve`), `src/cholmod-common.c`, `src/validity.c`;
  `src/SuiteSparse/CHOLMOD/MatrixOps/cholmod_sdmult.c` with `t_cholmod_sdmult_worker.c`
  (GPL-2.0-or-later); of R 4.5.2 (GPL-2 or later, the R Core Team), `src/main/arithmetic.c`
  (`R_strtod5`) and `src/main/scan.c`.
* `validation/cholmod/make_key.R` calls Matrix to make the answer key.

## OpenBLAS 0.3.9 (BSD-3-Clause, the OpenBLAS project; parts from GotoBLAS2, the University of Texas at Austin) and the LAPACK 3.9.0 it bundles (modified BSD; University of Tennessee, University of California Berkeley, University of Colorado Denver, NAG Ltd.)

`crates/openblas/src/v039.rs` and `v039/level3.rs` follow the x86-64 Haswell kernels of
OpenBLAS 0.3.9 and the drivers above them: `kernel/x86_64/dscal.c`, `ddot.c`, `daxpy.c`,
`dgemv_n_4.c`, `dgemv_t_4.c`, `dsymv_L.c`, `dger.c`, `dgemm_kernel_4x8_haswell.S`,
`dtrmm_kernel_4x8_haswell.c`, `dtrsm_kernel_RN_haswell.c`, `kernel/generic/trsm_kernel_*.c`,
`interface/*.c`, `driver/level2/trmv_*.c`, `trsv_*.c`, `syr_k.c`, `syr2_k.c`,
`driver/level3/gemm.c`, `level3.c`, `trmm_L.c`, `trmm_R.c`, `trsm_L.c`, `trsm_R.c`,
`level3_syrk.c`, `level3_syr2k.c`, `kernel/x86_64/iamax_sse2.S`, `dsymv_U.c`, `dswap.c`. `v039/dense.rs`, `v039/syevr.rs`, `v039/syev.rs` and `v039/stemr.rs` with
the files under `v039/stemr/` follow the Fortran of `lapack-netlib/SRC`: `dsyevr.f`, `dsyev.f`, `dorgtr.f`, `dorgqr.f`,
`dorg2r.f`, `dsteqr.f`, `dlartg.f`, `dlasr.f`,
`dsytrd.f`, `dsytd2.f`, `dlatrd.f`, `dlarfg.f`, `dlarf.f`, `dlarft.f`, `dlarfb.f`,
`dormtr.f`, `dormql.f`, `dormqr.f`, `dorm2r.f`, `dlansy.f`, `dlapy2.f`, `dstemr.f`,
`dlarre.f`, `dlarrv.f` and the `dlarr*.f` under them, `dlar1v.f`, `dlasq2.f` to `dlasq6.f`,
`dsterf.f`, `dlae2.f`, `dlaev2.f`, `dlanst.f`, `dlarnv.f`, `dlaruv.f`, `dlasrt.f`,
`dlascl.f`, `dstebz.f`, `dlaebz.f`, `dstein.f`, `dlagtf.f`, `dlagts.f`, and `dlamch.f` of
`INSTALL`. The order of the operations in the compiled library was read from its machine
code where the source leaves it open. The answer keys hold results computed by the library
as the static binary of GEMMA 0.98.5 contains it.

## GSL 2.6 (GPL-3.0-or-later, the GSL Team: M. Galassi, J. Davies, J. Theiler, B. Gough, G. Jungman, P. Alken, M. Booth, F. Rossi, R. Ulerich and contributors)

`crates/gsl` follows, operation for operation: `cdf/gamma.c`, `gammainv.c`, `fdist.c`,
`beta_inc.c`, `gauss.c`, `gaussinv.c`, `chisq.c`, `chisqinv.c`; the functions of `specfunc`
they reach (`gamma.c`, `gamma_inc.c`, `beta.c`, `erfc.c`, `exp.c`, `log.c`, `psi.c`,
`zeta.c`, `elementary.c`, `cheb_eval.c`); `randist/gamma.c` and `gauss.c` (the densities);
`roots/brent.c`, `newton.c`, `convergence.c`; `eigen/symm.c`, `qrstep.c`,
`linalg/symmtd.c`, `householder.c`; `linalg/lu.c`, `invtri.c`, `trimult.c`, `cholesky.c`,
`recurse.h`; `blas/blas.c`; `matrix/swap_source.c`; `permutation/permute_source.c`. The
answer keys hold results computed by GSL 2.6 as the static binary of GEMMA 0.98.5 contains
it.

## GEMMA 0.98.5 (GPL-3.0-or-later, Xiang Zhou, Pjotr Prins and contributors)

No code of GEMMA is in this library. Its released static executable for Linux x86-64
(checked by its SHA-256 in `validation/pinned_gemma/inject.sh`) is the pinned original of
`fast_openblas::v039` and of `fast_gsl::v26`: the key generators are run inside it, calling
the copies of OpenBLAS 0.3.9, LAPACK 3.9.0, GSL 2.6 and glibc 2.31 it holds.

## glibc 2.31 (LGPL-2.1-or-later, Free Software Foundation; `s_log1p.c` from fdlibm, Sun Microsystems)

`crates/libm/src/v231.rs` follows `sysdeps/ieee754/dbl-64/s_log1p.c` and `e_hypot.c` of glibc
2.31, as compiled for x86-64 without FMA. The answer key holds results computed by the glibc
2.31 inside the static binary of GEMMA 0.98.5.

## SKAT 2.2.5 (GPL-2 or later, Seunggeun Lee and contributors; `qfc.cpp` is Robert B. Davies' algorithm AS 155)

* `crates/skat/src/v225/`: `R/SKAT_Meta_Optimal.R` (`Met_SKAT_Get_Pvalue`, `SKAT_META_Optimal*`),
  `R/SKAT_Optimal.R` (`SKAT_Optimal_Each_Q`, the integrands, `SKAT_Optimal_PValue_Davies`,
  `SKAT_Optimal_PValue_Liu`), `R/Function.R` (`Get_Lambda`, `Get_PValue.Lambda`, the Liu
  parameters and p-values, `Get_Davies_PVal`, `Get_Liu_PVal`), `R/SKAT_CompQuadForm.R`
  (`SKAT_davies`), `src/qfc.cpp`.

## For fast_skat: R 4.5.2, QUADPACK, LAPACK 3.12.0, OpenBLAS 0.3.34, glibc 2.31

* `crates/rstats/src/stats/integrate.rs`: R's `src/library/stats/R/integrate.R`,
  `src/library/stats/src/integrate.c`, `src/appl/integrate.c` (GPL-2 or later; R's translation
  of QUADPACK's `dqagse`, `dqagie`, `dqk21`, `dqk15i`, `dqelg`, `dqpsrt`, which is in the public
  domain: R. Piessens, E. de Doncker-Kapenga, C. Ueberhuber, D. Kahaner).
* `crates/rlib/src/nmath/r452/`: of R 4.5.2's `src/nmath` (GPL-2 or later) `pnchisq.c`,
  `qnchisq.c`, `dchisq.c`, `pcauchy.c`, and the files named under R 4.3.3 above in the state
  of 4.5.2 (`stirlerr.c`, `lgammacor.c`, `gamma.c`, `pgamma.c`, `pnorm.c`, `qgamma.c`,
  `dpois.c`); `expl` follows glibc 2.31's `sysdeps/x86_64/fpu/e_expl.S` (LGPL-2.1 or later).
* `crates/r_openblas/src/lib.rs` (`eigen_symmetric_values`, `chol_pivot`): R's
  `src/modules/lapack/Lapack.c` (`La_rs`, `La_chol`), `src/library/base/R/eigen.R`, `chol.R`.
* `crates/openblas/src/v0334/lapack.rs`: LAPACK 3.12.0 as OpenBLAS 0.3.34 bundles it (modified
  BSD) `dsyevr`, `dsytrd`, `dlatrd`, `dpstrf`, `dpstf2`, with the routines of
  `crates/openblas/src/v039` that give the same bits in this version; of OpenBLAS 0.3.34
  (BSD-3-Clause) `dsyr2k` and `dgemv` with a step in `y`, whose order of operations was read
  from the machine code of the library.
* `crates/libm/src/tan.rs` gives the results of glibc 2.31's `s_tan.c` and `e_atan2.c` (the
  correctly rounded values) by arithmetic of its own; no code of those files is followed.
* `crates/libm/src/atan.rs`, `atan_tables.rs`, and `expm1` in `v231.rs`: glibc 2.31's
  `sysdeps/ieee754/dbl-64/s_atan.c`, `uatan.tbl`, `atnat.h`, `mpatan.c` (IBM Accurate
  Mathematical Library, LGPL-2.1 or later) and `s_expm1.c` (fdlibm, Sun Microsystems).

