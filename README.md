# fast_core

The shared foundations of the [fast-genetics](https://github.com/fast-genetics) tools: the
parts of R's runtime that the originals' results rest on, reproduced bit for bit (random
numbers, distribution functions, statistics, linear algebra in R's order), the C maths
library those rest on, 80-bit arithmetic without x86-only code,
and the harness that compares a port with its answer key. Every routine gives the same bits
on Linux x86-64 and arm64, macOS and Windows, with one stated exception (the `native` modules,
below).

This is a library for the tools of the organisation, not a tool to run. What goes here, in
which order, and how each tool moves onto it is in
[fast-genetics/skills, issue 19](https://github.com/fast-genetics/skills/issues/19).

## The crates

| Crate | Directory | Holds | Answer key (bundled) |
|---|---|---|---|
| `fast_base` | `crates/base` | values as R holds them (with its NA), their text form with every bit, tab-separated tables, the answer-key harness (`golden`), 80-bit arithmetic in integers (`f80`) and its loops over a vector on the x87 unit where there is one (`ld`), the NaN results of x86-64 on every processor (`x86`), data.table's `fread` reading of a decimal number in versions 1.14.10 and 1.18.6.1, and of a file of one name per line in 1.18.6.1 (`fread`), and `fwrite`'s text of a double in 1.18.6.1, with `na`, `dec`, `scipen` and `forceDecimal` (`fwrite`) | `f80`: 3,000 cases of 7 operations computed by the x87 unit (`validation/f80/gen.c`); `ld`: the x87 loops against `f80` on 300,000 vectors; `fread`: 8,300 numbers read by both versions of data.table (`validation/fread/make_key.R`), 1,289 files of names read by 1.18.6.1 in the image of SAIGE 1.5.3 (`validation/fread/make_key_ids.R`); `fwrite`: 12,479 numbers written by 1.18.6.1 there (`validation/fread/make_key_fwrite.R`) |
| `fast_libm` | `crates/libm` | glibc 2.39's `exp`, `log`, `log2`, `log10`, `pow`, `log1p`, `expm1`, `sin`, `cos`, `acos` and `lgamma` (x >= 0), as built for x86-64 with FMA, which is what R calls on the pinned platform; of glibc 2.31 (`v231`), the functions whose bits differ from 2.39's and, in `v231::x87`, the `long double` functions `expl`, `expm1l`, `logl`, `log1pl` and `powl` with the x87 instructions under them, which are computed correctly rounded where the processor's are not always (see that module); and `v231::x87::native`, the same functions on the processor's own x87 instructions on x86-64 (see below) | 44,609 results of glibc 2.39 on x86-64 with FMA (`validation/libm/gen.c`); for `v231`, results of glibc 2.31 (`validation/libm/gen_v231*.c`); for `v231::x87` 10,007 results of glibc 2.31 on each of three processors (`validation/libm/gen_v231_x87.c`): on two AMD ones (`amd_f25m1`, `amd_f23m49`, the same bytes) 197 are listed known differences of one unit of the 64-bit significand, with both values (`validation/libm/v231_x87_<processor>_known_differences.tsv`), on an Intel one (`intel_f6m85`) 684; `native` gives every line of the key of the processor it runs on |
| `fast_rlib` | `crates/rlib` | R 4.3.3's generator (`set.seed`, `.Random.seed` in and out, `runif`, `rnorm`, `sample`), and of `src/nmath` the normal, t, chi-square, F, beta, gamma, binomial and Poisson functions, `gamma`, `lgamma`, `beta`, `lbeta`, R's `^`, `round(x, digits)`, `binom.test`, `psych::r.test`; of R 4.5.2 on glibc 2.31 (`nmath::r452`), the chi-squared functions with a non-centrality (with `qchisq(log.p = TRUE)`), `pcauchy`, `dbeta` and `lbeta` | R 4.3.3 (`tests/fixtures/make_*.R`); R 4.5.2 in the image of SAIGE 1.5.3 (`validation/nmath_r452/`) |
| `fast_rstats` | `crates/rstats` | `sum`, `prod`, `mean`, `var`, `sd`, `cov`, `cor`, `median`, `mad`, `quantile`, `sort`, `order`, `cumsum`, `density` with its FFT, `approx`, `lm` and `summary.lm` (LINPACK `dqrdc2`), `optim` (Nelder-Mead and Brent), `optimize`; `%*%`, `crossprod`, `solve`, `eigen` of 1 x 1, through the reference BLAS and LAPACK in their order of operations; and what R does with text on the way to a result (`text`): `order()` of names as ICU orders them, `as.character()` and `format()` of doubles, the rows of `merge()` and their order (with keys that repeat, as R 4.5.2 orders them), `as.numeric()` of a string as R 4.5.2 reads it; `matrixmarket`: the file `Matrix::writeMM()` writes for a symmetric sparse matrix; `serialize`: the files of `save()` and `saveRDS()` (serialization version 3), read and written, with the compact forms R keeps of sequences and of numbers not yet turned into text | R 4.3.3 with the reference BLAS and LAPACK (`tests/fixtures/*_gen*.R`; for `text`: 11,779 names, 41,842 numbers in three formats, 60 merges, and 400 merges with repeated keys and 3,209 strings read by `as.numeric()` from R 4.5.2; for `matrixmarket`: 5,547 numbers and six matrices from Matrix 1.7-4; for `serialize`: objects saved by R 4.5.2, read, written again and compared byte for byte, and one built from nothing) |
| `fast_openblas` | `crates/openblas` | OpenBLAS in the order of operations of its Haswell kernels (processors with AVX2 and FMA; Zen runs the same code). `v0330`: `sdot`, `arma::dot` of floats, and the same for many pairs of rows at once. `v0334` (OpenBLAS 0.3.34, one thread): `ddot`, `daxpy`, `dscal`, `dnrm2`, `dgemv`, `sgemv`, `dgemm`, `sgemm`, `dtrsv`, `dtrsm` (left side), `dgetrf`, `dgetrs`, `dgesv`, and `spotrf` and `spotri` of the lower triangle up to 32 x 32, and in `v0334::lapack` the QR factorisation of up to 32 columns as Armadillo's `qr_econ` calls it (`dgeqrf`, `dorgqr`), `dsyrk`, `dpotrf` and `dpotri` of the lower triangle up to 32 x 32, and `dgesdd` with `jobz = 'S'` of a square matrix of order up to 25 (`dgesdd_s_small`; larger orders and infinities are refused), with in `v0334::arma156` Armadillo 15.6's `pinv` over it (any order for a diagonal matrix); its routines with fused multiply-adds (`ddot`, `daxpy`, `gemv`, `gemm`, `trsm`, `getrf`, `sdot`) choose at run time, on x86-64, between a copy built for AVX2 and FMA and the portable one, which give the same bits, and `dnrm2` runs on the x87 unit itself on x86-64 (the 80-bit arithmetic in integers elsewhere), with the same bits. `v039` (OpenBLAS 0.3.9, one thread; since 0.26.0 its `dgemm`, `dgemv`, `dsymv` and level-3 kernel compute blocks of elements at once, with the AVX2 copy and the portable one, every bit as before, near the speed of OpenBLAS on large products): `ddot`, `daxpy`, `dscal`, `dnrm2`, `dswap`, `idamax`, `dgemv`, `dsymv`, `dger`, `dsyr`, `dsyr2`, `dtrmv`, `dtrsv`, `dgemm`, `dtrmm`, `dtrsm`, `dsyrk`, `dsyr2k`, and of the LAPACK 3.9.0 it bundles `dsytrd`, `dormtr`, `dstemr`, `dsterf`, `dstebz`, `dstein`, `dsyevr` and `dsyev` (both for all eigenvalues and vectors from the lower triangle; `dsyev` with `dorgtr` and `dsteqr`; `dsyevr_lower_v2` is `dsyevr` for a matrix that may hold NaNs and infinities: the library's NaNs with their signs and payloads, and an error where the library never returns, key of 1,367 such matrices) | the real libraries: 354 pairs of vectors through Armadillo for `v0330` (`tests/fixtures/sdot_fixture.R`); for `v0334` 19,000 calls of the library itself over sizes, strides and shapes (`validation/openblas/make_key_v0334.sh`; long outputs are kept as hashes); for the QR 2,614 calls of the library in the image of SAIGE 1.5.3 (`validation/openblas/make_key_v0334_dense.sh`: 1 to 100,003 rows, 1 to 32 columns, zero, collinear and rank-deficient columns, scales from 2^-1000 to 2^1015, NaN and Inf), every bit but the sign of a NaN (349 lines differ in it alone); for `dsyrk` 2,148 calls (orders 1 to 33, inner dimensions 1 to 400,009, all four forms), every bit; for `dpotrf` and `dpotri` 878 calls (orders 1 to 32: positive definite, singular, nearly singular, indefinite, zero, scaled, with NaN), every bit but the sign of a NaN (46 lines differ in it alone). That sign is the one exception of these four routines: x86-64 keeps one of two NaNs by the place of each operand in the instruction, which the ported kernels do not follow; SAIGE gives them finite numbers only, so it does not reach SAIGE's output; for `dgesdd` 1,349 calls in the same image (orders 1 to 25: the kinds of data of the QR and of `dpotrf`, graded, low rank, a signed permutation, bidiagonal, a zero row, scales from 2^-1000 to 2^1015, NaN), every bit; for `pinv` 1,204 calls of Armadillo 15.6 itself there (`validation/openblas/make_key_arma156_pinv.sh`: orders 1 to 25 and diagonal ones to 64, covariances, singular and nearly singular, values on both sides of the tolerance, diagonal with zeros, NaN and infinities, scales 2^-1000 and 2^1000, the 220 that Armadillo refuses with `pinv(): svd failed`), every bit; for `v039` 100,200 calls of the library inside the static binary of GEMMA 0.98.5 (`validation/openblas/make_key_v039.sh`, `make_key_v039_stemr.sh`, `make_key_v039_syev.sh`), every bit, and 1,367 calls of `dsyevr` on matrices with NaNs and infinities (`make_key_v039_syevr_nan.sh`), 527 of which the library does not finish |
| `fast_r_openblas` | `crates/r_openblas` | what R 4.5.2 computes when it is linked to OpenBLAS 0.3.34: `qr()` (LINPACK `dqrdc2` over that BLAS), `qr.Q`, `qr.R`, `lm.fit`, `glm.fit` for the binomial and the gaussian family with offset and weights, `%*%`, `crossprod`, `t`, `solve` | R 4.5.2 with OpenBLAS 0.3.34 (`validation/r_openblas/make_key.R`): 507 cases, every bit |
| `fast_superlu` | `crates/superlu` | SuperLU 7.0.1's `dgssv`, the direct solve of a sparse system, as Armadillo's `spsolve()` calls it (column order by COLAMD, partial pivoting, no equilibration, no refinement), over `fast_openblas::v0334`: the permutations and every bit of the solution | SuperLU itself over OpenBLAS 0.3.34 (`validation/superlu/make_key.sh`): 418 systems of order 1 to 1,000 (shaped like a sparse relationship matrix, random with a strong diagonal, random with a weak one), every bit |
| `fast_cholmod` | `crates/cholmod` | R's `solve(a, b, sparse = TRUE)` of a sparse symmetric matrix (a `dsCMatrix`), as Matrix 1.7-6 computes it under R 4.5.2 through CHOLMOD 5.2.0 and AMD 3.3.1: the fill-reducing permutation (AMD and CHOLMOD's weighted postorder), the simplicial `L D L'` factorisation, the two triangular solves and the sparse result, with every bit; one factorisation serves any number of right-hand sides, and a matrix with other values on the same pattern is factorised again without the analysis. Around it, what a program does on the way: `readMM` of a MatrixMarket file with R's reading of numbers, also of a damaged file with R's warnings and stops (`read_mm_scan`), triplets to columns with repeated entries added in R's order, `x[i, i]`, `diag(x) <- value`, `t(x)`, and `t(g) %*% x` of the sparse solution. Not here: METIS (a matrix for which CHOLMOD would try it is refused) and the sparse LU factorisation R falls back to when a pivot is exactly zero (the error is returned) | Matrix itself in the image of SAIGE 1.5.3 (`validation/cholmod/make_key.R`): 280 systems of order 2 to 50,000 through the lines of SAIGE's step 1, 30 files, 84 sets of triplets, 1,233 numbers, 16 files `readMM` reads or refuses, 519 whole, cut, lengthened and damaged files through `read_mm_scan`, every bit |
| `fast_skat` | `crates/skat` | The p-values of the R package SKAT 2.2.5 from a score vector and its covariance, as `SKAT:::Met_SKAT_Get_Pvalue` computes them under R 4.5.2 with OpenBLAS 0.3.34 on glibc 2.31 (`v225`): Davies' `qfc`, Liu and modified Liu, `Get_Lambda`, `Get_PValue.Lambda`, SKAT-O (`optimal`, `optimal.mod`, `optimal.adj`) with its integrations and fallbacks, and R's errors with their messages. Under it, added to the other crates: `fast_rstats::stats::integrate` (R's `integrate()`, QUADPACK), `fast_r_openblas::eigen_symmetric_values` and `chol_pivot`, `fast_openblas::v0334::lapack` (`dsytrd`, `dsyevr` for values, `dpstrf`), `fast_rlib::nmath::r452` (the chi-squared functions of R 4.5.2 with a non-centrality, `pcauchy`), `fast_libm::v231::atan`, `tan`, `atan2` and `expm1` | SKAT itself in the image of SAIGE 1.5.3 (`validation/skat/make_key.R`): 414 calls of `Met_SKAT_Get_Pvalue` on 1 to 300 variants (full rank, rank-deficient, 1 x 1, zero, indefinite, scaled by 2^-600 to 2^300, with NaN and Inf; p-values from 1 to 5e-324 and 0), its stages on 192 to 251 of them, 400 `SKAT_davies`, 166 `qfc`, 240 Liu, 240 `Get_PValue.Lambda`, 390 `integrate()` (kept and tested in `fast_rstats`), 216 `eigen()` of orders 1 to 300 and 160 `chol(pivot = TRUE)` (in `fast_r_openblas` and `fast_openblas`), every bit and every error message; these are every third line of the key, the whole of which (three times as many) is identical too. `validation/nmath_r452/make_key.R`, `validation/libm/gen_v231_dyn.c` and `gen_v231_tan.c` (523 `tan`, 366 terms of a Cauchy combination, 1,266 `atan2`), `validation/openblas/make_key_v0334_lapack.sh` for the routines under it |
| `fast_boost` | `crates/boost` | Boost.Math 1.90 as the R package BH 1.90.0-1 holds it, compiled by R 4.5.2 on x86-64 with glibc 2.31 (`v190`): the density of the beta distribution, which Boost computes in `long double` through glibc's x87 functions (`fast_libm::v231::x87`), and the distribution function of the Cauchy distribution and its complement; Boost's exceptions with their messages; `v190::native`, the density on the processor's own x87 instructions (see below) | Boost itself in the image of SAIGE 1.5.3 (`validation/boost/make_key_v190.sh`): 6,046 beta densities (counts of up to 60 among 240 to 100,000 and random shapes and arguments, the ends of the range, 61 errors), on AMD processors identical but for 2 densities, found on a larger key and added to it, which differ in the last bit and are listed known differences with both values (`validation/boost/beta_pdf_amd_f25m1_known_differences.tsv`; the Intel and the other AMD key are the same bytes), and that `native` gives on the processor of each key; 4,109 values of the Cauchy distribution, every bit |
| `fast_gsl` | `crates/gsl` | GSL 2.6 over OpenBLAS 0.3.9 (`v26`), for a tool whose original is linked to them: `gsl_cdf_chisq_Q`, `chisq_Qinv`, `fdist_Q`, `gaussian_P`, `ugaussian_Qinv` and the special functions under them; the root solvers `brent` and `newton`; `gsl_eigen_symm`; `gsl_linalg` LU and Cholesky (decomposition, solve, inverse, determinant) at every order; `gsl_blas` `ddot`, `daxpy`, `dgemv`, `dgemm`, `dger`, `dsyr`, `dsyr2`, `dsyrk` | 19,200 calls of GSL itself inside the static binary of GEMMA 0.98.5 (`validation/gsl/make_key.sh`), every bit |
| `fast_tabix` | `crates/tabix` | windows of a bgzip-compressed, tabix-indexed table: the lines `tabix` prints; a truncated table, an index of another table and a damaged block are errors | 4,000 windows of two tables as htslib 1.19 prints them (`validation/tabix/make_key.py`) |
| `fast_dcdflib` | `crates/dcdflib` | the upper tail of the chi-square distribution with one degree of freedom as GCTA 1.95.4 computes it (DCDFLIB's `cdfchi`), with glibc's `exp`; `o0::pchisq1`: the same built without optimisation, as PWCoCo 1.1.1 builds its copy (glibc's `pow` in `erfc1`) | 24,826 results of GCTA's own copy of DCDFLIB (`validation/dcdflib/make_key.sh`); for `o0`, the same arguments through PWCoCo's copy built with its flags (`make_key_o0.sh`; one result differs from `pchisq1`) |
| `fast_numpy` | `crates/numpy` | NumPy 2.4.3: its order of summation (`sum`, `mean`, `var`, `std` pairwise, sums along the other axis in order), `median`, `cov`, `linspace`, `power` with one exponent; the text of numbers and arrays (`repr` of a float, C's `%f` and `%e`, `numpy.round`, `str()` of a float array at a precision); `numpy.linalg.lstsq` (rcond=None, one right-hand side, m >= n), `solve` (one right-hand side), `svd(compute_uv=False)` and `cond` (m >= n), as numpy 2.4.3 computes them through the reference BLAS and LAPACK 3.11.0 (DGELSD with its divide and conquer, DGESV, DGESDD), every routine ported loop by loop | 1,257 cases from numpy 2.4.3 itself, n from 1 to 200, m up to a million, ill-conditioned, rank-deficient and singular matrices (`tests/fixtures/linalg_gen.py`); 349 cases of sums and statistics, 11,567 numbers and 428 arrays as text, 30,090 powers (`tests/fixtures/*_gen.py`) |
| `fast_scipy` | `crates/scipy` | of `scipy.stats` as scipy 1.15.0 computes them, `chi2.sf`, `chi2.isf`, `norm.sf`, `norm.isf`, `norm.pdf` and `t.sf`, with the special functions under them (cephes' `igamc`, `igamci`, `ndtr`, `ndtri`; cdflib's `stdtr`, TOMS 708) | 104,285 results of scipy 1.15.0 (`tests/fixtures/stats_gen.py`) |
| `fast_pandas` | `crates/pandas` | pandas 2.3.3: `read_csv` of the C engine (its tokenizer, type inference per column and per internal piece, its number parser, which is not correctly rounded, chunked reading, its error texts) and `to_csv`; `Series` and `DataFrame` statistics (`sum`, `mean`, `var`, `std`, `median`, `quantile`, `describe`, `corr`, sums along both axes by memory layout, the row order of `sort_values`); the text of `str(DataFrame)`, `str(Series)` and `to_string` with a float format, wrapped at the display width | 149 tables and 54,156 numbers read, 21 tables written, 945 cases of statistics, 165 printed frames and series, all from pandas 2.3.3 (`tests/fixtures/*_gen.py`) |
| `fast_mpfr` | `crates/mpfr` | numbers of a fixed precision (2 to 128 bits) with correct rounding, as MPFR 4.2.1 gives them with rounding to nearest and its default exponent range: `+`, `-`, `*`, `/` between two numbers and with a double as Rmpfr does them, `exp`, `log`, comparisons, the conversion to double. Not a port of MPFR's code: a correctly rounded result is one number, computed here from exact integers and intervals | 41,062 results of Rmpfr 0.9-5 on MPFR 4.2.1 (`validation/mpfr/make_key.R`; 334,942 with its larger counts) |
| `fast_eigen` | `crates/eigen` | Eigen's dense kernels in the order of operations of Eigen 3.3.9 compiled for x86-64 with SSE2 and no FMA (`v339`): `sum`, `dot`, `prod`, `maxCoeff` of contiguous vectors (packets of two) and of rows and diagonals (one at a time), Eigen's vector `exp`, products of plain matrices (coefficient-based and blocked), a row times a matrix times the row, the Cholesky factorisation (unblocked and blocked) and the triangular solve with a matrix (up to 120 rows: above, Eigen's own results depend on the processor's cache size). `v340` (Eigen 3.4.0 as GCTA 1.95.4 is built, moved from cojo_fast unchanged, with new dense reductions and sparse products): `SimplicialLDLT` with AMD ordering, `vectorD()`, `solve(identity)` stored as `sparseView()`, Eigen's SSE2 reduction, `sum`, `dot`, `squaredNorm`, `minCoeff`, `maxCoeff`, the dot product and squared norm of packed genotypes, `Z.col(j).transpose() * B`, `B * D.asDiagonal() * b`, `B.diagonal()`. `v3390` (Eigen 3.3.90 as PWCoCo 1.1.1 bundles and builds it): the same, with 3.3.90's `minCoeff` and `maxCoeff` | 10,770 results of Eigen 3.3.9 itself, built with R's flags (`validation/eigen/make_key.sh`); for `v340` and `v3390` 5,011 results each of Eigen 3.4.0 and of PWCoCo's Eigen 3.3.90 on the same inputs (`validation/eigen/make_key_v340_v3390.sh`: 375 factorisations of orders 1 to 60, 62 of them failing, and 4,636 reductions and products), compared with both modules |
| `fast_cxx` | `crates/cxx` | Numbers as text and text as numbers as a C++ program gives them on Linux x86-64 with glibc 2.39 and libstdc++ (GCC 14.2), and as fmt 7.0.3 writes them: `fmtg` (moved from cojo_fast: C's `%.Ng`, `ostream << double`, its `atof`, `atoi`); `glibc` (`strtod` with ERANGE, `strtol`, `atof`, `atoi`); `libstdcxx` (`std::stod`, `std::stoi` with their exceptions, `istringstream >>` into `double`, `int`, `unsigned short`, `std::string`); `fmt703` (`{}` of a double and an integer, `{:.Nf}`, `{:.Ne}`) | a C++ program in the image of PWCoCo 1.1.1 with its flags (`validation/cxx/make_key.sh`): 13,064 doubles written six ways, 514 integers, 2,945 texts read ten ways, 23 streams of `.bim` and `.fam` lines, every character and bit |

What each crate is checked against, which tools rest on it and what of its original is not
here: [docs/VALIDATION.md](docs/VALIDATION.md).

Each crate's tests compare every bit of every number with the stored output of the original
(R's own fixtures leave out the sign and payload of a NaN, which R does not show, but keep
NA apart from NaN). Every number in the fixtures is written with all its bits.

The readers for PLINK panels and plink2's LD matrix (`fast_plink`, `fast_plink2`) were here up to 0.12.0 and are now in [plink_fast](https://github.com/fast-genetics/plink_fast), unchanged; the earlier tags of fast_core keep them.

The crates were taken from [mr_fast](https://github.com/fast-genetics/mr_fast) at commit
`15666e7`, where they were written and validated; `fast_tabix` and the x87 loops of `ld` from
[susie_fast](https://github.com/fast-genetics/susie_fast) (commit `824f2cb`); `fast_dcdflib` from
[cojo_fast](https://github.com/fast-genetics/cojo_fast)'s `src/stat.rs` (commit `8cd1cd7`).

## Pinned originals

* R 4.3.3 of Ubuntu 24.04 (`r-base-core`), x86-64, glibc 2.39, the reference BLAS and LAPACK
  3.12.0 (no OpenBLAS), the R package psych 2.4.1 for `r.test`.
* glibc 2.39 on a processor with FMA and AVX2, where glibc chooses its FMA variants of the
  maths functions (as on every x86-64 processor of the last ten years); the same code that
  glibc runs on Linux arm64.
* numpy 2.4.3 with Python 3.13 from conda-forge (`numpy-2.4.3-py313hf6604e3_0`), linked to
  conda-forge's reference (netlib) BLAS and LAPACK 3.11.0 (`libblas`/`liblapack` 3.11.0, build
  `*_netlib`), Linux x86-64.
* data.table 1.14.10 (the Ubuntu 24.04 package `r-cran-data.table`) and 1.18.6.1 (built from
  CRAN's source), each with Ubuntu 24.04's GCC 13.
* htslib 1.19 (the Ubuntu 24.04 package `tabix`).
* DCDFLIB as GCTA carries it (`main/dcdflib.cpp` of GCTA's source at commit `c6bbbee`, the same
  file as in release 1.95.4), built as GCTA's release is (`g++ -O3`, no `-march`) with GCC 13.
* Rmpfr 0.9-5 on MPFR 4.2.1 (the Ubuntu 24.04 packages `r-cran-rmpfr` and `libmpfr6`), for
  `fast_mpfr`.
* Eigen 3.3.9 as RcppEigen 0.3.3.9.4 carries it (CRAN's archive), compiled with the compiler
  and flags that R 4.3.3 of Ubuntu 24.04 gives an Rcpp package (`g++ -std=gnu++17 -O2`, no
  `-march`: SSE2, no FMA), for `fast_eigen`.
* Eigen 3.4.0 (the release tag, commit `3147391d`), built as GCTA 1.95.4 is (`g++ 13 -O3
  -DNDEBUG -std=c++17`, no `-march`), for `fast_eigen::v340`; PWCoCo 1.1.1 (commit `357eb2f`)
  with the Eigen 3.3.90, fmt 7.0.3 (in spdlog 1.8.1) and DCDFLIB it bundles, built as its README
  says (`g++ 13 -std=c++17 -fopenmp`, no `-O`, no `-march`) on Ubuntu 24.04 (glibc 2.39, the
  libstdc++ of GCC 14.2), for `fast_eigen::v3390`, `fast_cxx` and `fast_dcdflib::o0`.
* scipy 1.15.0 with numpy 2.4.3 and Python 3.13, the conda-forge builds for Linux x86-64
  (`scipy-1.15.0-py313h750cbce_1`, `numpy-2.4.3-py313hf6604e3_0`), numpy's AVX-512 code switched
  off (`NPY_DISABLE_CPU_FEATURES`), so that its `exp` is the C library's.
* pandas 2.3.3 with numpy 2.4.3 and Python 3.13, the conda-forge build for Linux x86-64
  (`pandas-2.3.3-py313h08cd8bf_2`), without bottleneck, numexpr and pyarrow.
* OpenBLAS 0.3.30 with its Haswell kernel (`OPENBLAS_CORETYPE=Haswell`) through RcppArmadillo
  15.0, for `fast_openblas`; Matrix 1.7-4, for `fast_rstats::matrixmarket`.
* GEMMA 0.98.5's released static executable for Linux x86-64 (`gemma-0.98.5-linux-static-AMD64`, SHA-256
  `ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b`), for `fast_openblas::v039`,
  `fast_gsl` and `fast_libm::v231`: it holds GSL 2.6, OpenBLAS 0.3.9 with LAPACK 3.9.0 and glibc
  2.31, built with GCC 7.5.0. The key generators are loaded into it and call its own routines
  (`validation/pinned_gemma/inject.sh`, which downloads and checks it; it needs gcc, ld and gdb),
  with the Haswell kernels on one thread (`OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1`).
* The 80-bit results: the x87 unit of an x86-64 processor (`validation/f80/gen.c`).
* The image of SAIGE 1.5.3 (`container/original/saige_1.5.3.def`, pinned by its digest): R 4.5.2
  with Matrix 1.7-6, data.table 1.18.6.1 and BH 1.90.0-1 (Boost 1.90) on glibc 2.31, for
  `fast_cholmod`, `fast_skat`, `fast_boost`, `fast_rlib::nmath::r452`, `fast_libm::v231::x87` and
  the 1.18.6.1 parts of `fast_base::fread` and `fast_base::fwrite`. The results of
  `fast_libm::v231::x87` and `fast_boost::v190::beta_pdf` rest on the processor's x87
  instructions; their keys name the processor that made them.

`container/original/Dockerfile` describes this installation.

## Using it from a tool

```toml
[dependencies]
fast_rlib = { git = "https://github.com/fast-genetics/fast_core", tag = "v0.10.0" }
```

Pin a tag, never a branch, and commit `Cargo.lock`: a release of a tool is then reproducible.
The answer-key harness (`fast_base::golden`) reads the key of the tool that runs it: the first
`tests/golden` from the current directory upwards, or the directory in `FAST_GOLDEN_DIR`.

## Rules

* Every routine has its own bundled answer key against a pinned original.
* A released routine never changes a bit. A routine that must follow another version of R is
  added beside the old one, not in its place.
* No x86-only code, and the same bits on every platform (see below).
* One exception, decided in fast-genetics/skills#86 on 2026-12-12: the `native` modules
  (`fast_libm::v231::x87::native` and `fast_boost::v190::native`) give the bits of the
  processor they run on, as glibc does, so that a tool can match a C++ original that calls
  glibc's `long double` functions on the same machine. Every other routine keeps the rule.

## Every platform gives the same bits

The answer keys come from Linux x86-64 with glibc 2.39. CI runs every test on Linux x86-64 for
every pull request, and on Linux arm64, macOS on Apple silicon and Windows x86-64 before every
release: all must give every bit, or the release is not made. Two things
would otherwise differ between them, and both are reproduced here:

* **The C maths library.** R's distribution functions and `density` call `exp`, `log`, `pow`,
  `log1p`, `expm1`, `sin`, `cos` and `lgamma` (and PLINK calls `acos`), which macOS and Windows compute differently
  from glibc in the last bits. `fast_libm` is glibc 2.39's code in Rust, operation for
  operation, with the multiply-adds that GCC fused when it built glibc's FMA variants (read
  from the disassembly of Ubuntu 24.04's libm). It was compared with glibc on 9 billion
  inputs on the FMA path and 9 billion on the portable path, without a difference (`acos`,
  added later, on 3 billion on each). On x86-64
  it chooses at run time between a copy built with the FMA instruction and the portable path
  (where `f64::mul_add` calls the C library's `fma`); both give the same bits, and the copy
  with FMA is as fast as glibc.
* **NA and NaN.** R's NA is a NaN. Where an operation meets NA and another NaN, x86-64 returns
  its first operand and arm64 the signalling one, so R on the two can print NA in one place
  and NaN in the other. `fast_base::x86` gives x86-64's result on every processor; the plain
  loop of `%*%` and `crossprod` uses it.

One consequence to know: on an x86-64 processor without FMA (from before 2013), glibc itself
takes its non-FMA variants, which can differ in the last bit; R there can therefore differ
from the answer keys, and the library still gives the keys' bits.

### The exception: the processor's own x87 instructions

glibc 2.31's `long double` functions `expl`, `expm1l`, `logl`, `log1pl` and `powl` on x86-64
are built on the x87 instructions `f2xm1`, `fyl2x` and `fyl2xp1`, whose last bit differs
between processors (neither AMD's nor Intel's are always correctly rounded). `fast_libm::v231::x87` and
`fast_boost::v190` compute those instructions correctly rounded and give the same bits
everywhere; their keys list the lines where a processor gave another value. The `native`
modules beside them run the three instructions on the processor's own x87 unit on x86-64, on
every operating system (each block sets the unit to 64-bit precision and rounding to nearest,
and restores it, as Windows starts at 53 bits), around the same code, so a tool gets the bits
that its C++ original gets from glibc on the same machine. On other targets they are the
correctly rounded modules. Their test compares every line exactly with the key of the
processor it runs on, with no list of differences; on a processor without a key it says so
and checks the results within a few units of the last place.

## Build and test

```bash
cargo test --release
```

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE). The code follows other projects operation for
operation; they are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
