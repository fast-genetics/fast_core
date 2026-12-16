# fast_core (notes for AI agents)

`fast_core` will hold what every fast-genetics tool needs and none should write twice: the
parts of R's runtime reproduced bit for bit, 80-bit arithmetic, the reader for
tabix-indexed tables, and the answer-key harness. The tools depend on it by a pinned tag.

**State: `v0.27.0`.** The crates `base`, `rlib` and `rstats`, taken from mr_fast at commit `15666e7`; `libm` (glibc's maths functions, so that every
platform gives the same bits); `tabix`, taken from susie_fast; `fast_rstats::text` (for
coloc_fast); `dcdflib` (cojo_fast's p-value). `plink` and `plink2` were here up to 0.12.0 and
are now in [plink_fast](https://github.com/fast-genetics/plink_fast) (issues 32 and 67). mr_fast
is built on it; susie_fast and cojo_fast moved with 0.12.0. 0.15.0 adds what a port of GEMMA rests
on (`fast_openblas::v039`, `fast_gsl`, `fast_libm::v231`; fast-genetics/skills, issue 55); 0.16.0 what SAIGE's set tests rest on (`fast_skat`, R's `integrate`, eigenvalues and pivoted Cholesky of OpenBLAS 0.3.34, `fast_rlib::nmath::r452`; issue 86); 0.17.0 the sparse solve of R's Matrix package (`fast_cholmod`) and run-time dispatch for the kernels of `fast_openblas::v0334`; 0.18.0 R's reading of the files of a sparse matrix, damaged ones too (`matrix176::read_mm_scan`, `fread::one_character_column`, `text::merge_rows_with_repeats`); 0.19.0 the rest of what SAIGE's set tests call (`fast_boost`, `fast_libm::v231::x87`, R 4.5.2's `dbeta`, `lbeta`, `qchisq(log.p = TRUE)`, `fwrite::write_double`, `text::as_numeric`); 0.20.0 those `long double` functions and the beta density on the processor's own x87 instructions (`fast_libm::v231::x87::native`, `fast_boost::v190::native`; the first exception to the rule below); 0.21.0 what SAIGE's Firth regression calls (`fast_openblas::v0334::lapack`: `dgeqrf`/`dorgqr`, a key for `dsyrk`, `dpotrf`/`dpotri` of the lower triangle; the second exception); 0.22.0 what its conditioning calls (`fast_openblas::v0334::lapack::dgesdd_s_small`, the SVD of order up to 25, and Armadillo 15.6's `pinv` over it, `fast_openblas::v0334::arma156`); 0.23.0 `fast_openblas::v0334::dnrm2` on the x87 unit itself on x86-64, the same bits 44 times faster; 0.25.0 what a port of PWCoCo rests on (issue 96: `fast_eigen::v340` with cojo_fast's sparse `SimplicialLDLT` and kernels, `fast_eigen::v3390`, `fast_cxx`, `fast_dcdflib::o0`); 0.26.0 LAPACK's `dsyev` of OpenBLAS 0.3.9 (`fast_openblas::v039::syev`), which GEMMA's `-eigen` calls (issue 55), and the products of `v039` and `v0334` 4 to 49 times faster with the same bits; 0.27.0 `dsyevr_lower_v2` of `fast_openblas::v039::syevr`, the successor of `dsyevr_lower` for a matrix that holds NaNs or infinities, with the library's NaNs, their signs and payloads too, and an error where the library never returns. The plan
and its state are in
[fast-genetics/skills, issue 19](https://github.com/fast-genetics/skills/issues/19). Read it
before doing anything here.

Rules of the library, decided in that issue:

* Every routine has its own bundled answer key against a pinned original (R version, BLAS,
  C library).
* A released routine never changes a bit. A routine that must follow another version of R
  is added beside the old one, not in its place.
* No x86-only code, and every platform gives the same bits (decided in the issue: glibc's
  maths functions are carried in `crates/libm`, and where NA and NaN meet the result is that
  of x86-64, `fast_base::x86`).
* Two exceptions, both decided in fast-genetics/skills#86 on 2026-12-12. First, the `native` modules
  (`fast_libm::v231::x87::native`, `fast_boost::v190::native`) give the bits of the processor
  they run on, as glibc does. On x86-64 (every operating system) they run the x87 instructions
  `f2xm1`, `fyl2x` and `fyl2xp1` on the processor itself, so that a tool can match a C++
  original that calls glibc's `long double` functions on the same machine; on other targets
  they are the correctly rounded modules. Their keys are per processor and are compared
  exactly, with no list of differences, on the processor of each key. Second, the sign of a
  NaN result of `fast_openblas::v0334::lapack::dgeqrf`, `dorgqr`, `dpotrf_lower_small` and
  `dpotri_lower_small` (0.21.0) is not always the library's: x86-64 keeps one of two NaNs by
  the place of each operand in the instruction, which the ported kernels do not follow. Every
  other bit is the library's, the NaN's place and payload included; the lines of their keys
  that differ in that sign alone are 349 of 2,614 (QR) and 46 of 878 (`dpotrf`/`dpotri`), and
  any other difference fails the test. SAIGE gives these routines finite numbers only, so the
  sign does not reach its output. Every other routine keeps the rule.

## Build and test

```bash
cargo test --release      # under a minute; also `cargo test` (the test profile)
```

CI (`.github/workflows/ci.yml`) runs both on every pull request and on `main`, on Linux
x86-64 (stable Rust and 1.89, the `rust-version`), where it also compares `crates/libm` with
the runner's glibc 2.39 on fresh inputs. Linux arm64, macOS on Apple silicon and Windows
x86-64 run before a release (a version on `main` that has no release yet) and when the
workflow is started by hand: every bit on every one, or no release is made. Before merging
a pull request that raises the version, start it by hand on the branch
(`gh workflow run ci.yml --ref <branch>`), so that a difference on another platform is found
before the merge and not after it. The tools release a binary for Linux x86-64 only, so this
is where the other platforms are checked.

`cargo run --release -p fast_libm --example against_system -- all <millions> [seed] [portable]`
compares `crates/libm` with this machine's glibc (it must be 2.39 on x86-64 with FMA and AVX2);
`--example speed` times the two.

## Which crate holds what

| Crate | Holds | Its answer key |
|---|---|---|
| `crates/base` (`fast_base`) | R's values and NA, their text form with every bit, tables, the answer-key harness (`golden`), 80-bit arithmetic (`f80`) and its loops on the x87 unit (`ld`), x86-64's NaN results (`x86`), data.table's `fread` reading of numbers in two versions and of a file of one name per line in 1.18.6.1 (`fread`), `fwrite`'s text of a double in 1.18.6.1 (`fwrite`) | `tests/f80_fixture.tsv`, from the x87 unit (`validation/f80/gen.c`); `tests/fixtures/fread_double.tsv`, from data.table 1.14.10 and 1.18.6.1 (`validation/fread/make_key.R`); `tests/fixtures/fread_ids.tsv`, from data.table 1.18.6.1 in the image of SAIGE 1.5.3 (`validation/fread/make_key_ids.R`); `tests/fixtures/fwrite_double.tsv`, the same (`validation/fread/make_key_fwrite.R`; the tables of `src/fwrite_tables.rs` by `make_fwrite_tables.py`) |
| `crates/libm` (`fast_libm`) | glibc 2.39's `exp`, `log`, `log2`, `log10`, `pow`, `log1p`, `expm1`, `sin`, `cos`, `acos`, `lgamma` as built for x86-64 with FMA; `v231`: the `log1p` and `hypot` of glibc 2.31, which give other bits (for a program linked statically to that version); `v231::x87`: glibc 2.31's `long double` functions `expl`, `expm1l`, `logl`, `log1pl`, `powl` on the x87 instructions `f2xm1`, `fyl2x`, `fyl2xp1`, which are computed correctly rounded: AMD's and Intel's are not always (197 and 684 lines of the key), so the keys are per processor (`amd_f25m1`, `amd_f23m49`, `intel_f6m85`) and the lines where they differ are listed with both values in `validation/libm/v231_x87_<processor>_known_differences.tsv`; every other line is identical. `v231::x87::native` (0.20.0) runs the three instructions on the processor's x87 unit on x86-64 (inline assembly, the control word set to 0x037f and restored) around the same code, written once over the instructions, and is the correctly rounded module elsewhere: on the processor of a key every line of that key is identical, with no list (`tests/v231_x87_native.rs`); on one without a key it is held within 4 units of the 64-bit significand of the correctly rounded module, a check of the wiring only | `tests/libm_fixture.tsv`, from glibc itself (`validation/libm/gen.c`); `tests/v231_fixture.tsv`, from the glibc 2.31 inside the pinned GEMMA binary (`validation/libm/gen_v231.c`); `tests/v231_x87_<processor>.tsv`, in the image of SAIGE 1.5.3 (`validation/libm/gen_v231_x87.c`; on an Intel processor `validation/intel_keys.sh`) |
| `crates/rlib` (`fast_rlib`) | R's generator and `sample`, R's `src/nmath` (with `round` and `signif`) | `tests/fixtures/*.tsv`, made by `tests/fixtures/make_*.R` |
| `crates/rstats` (`fast_rstats`) | R's statistics, `lm`, `density`, `optim`, the reference BLAS and LAPACK, `%*%`, `crossprod`, `isSymmetric` and `all.equal` of numbers; `text`: R's order of names, numbers as text, the rows of `merge()` (with keys that repeat, in R 4.5.2's order: `merge_rows_with_repeats`), `as.numeric()` of a string in R 4.5.2 (`as_numeric`) | `tests/fixtures/*.txt`, made by `tests/fixtures/*_gen*.R` |
| `crates/openblas` (`fast_openblas`) | OpenBLAS in the order of its Haswell kernels, one module per version of the library: `v0330` (`sdot`, Armadillo's `dot` of floats, the block forms with AVX2 and FMA beside a plain path), `v0334` (level 1, `gemv`, `gemm`, `trsv`, `trsm`, `getrf`/`getrs`/`gesv`, small `spotrf`/`spotri`; in `v0334::lapack` since 0.21.0 `dgeqrf`/`dorgqr` of up to 32 columns, as Armadillo's `qr_econ` calls them, whose results hold a NaN where the library's do but not always with its sign (the second exception above); `dsyrk` with a key of its own; `dpotrf_lower_small`/`dpotri_lower_small` in double up to 32 x 32, also without the library's sign of NaNs; since 0.22.0 `dgesdd_s_small`, `dgesdd` with `jobz = 'S'` of a square matrix of order up to 25 (where `dbdsdc` hands it to `dlasdq` and `dbdsqr`), every bit, NaNs too, which stops on an order above 25 and on an infinity (on which the library can loop for ever); `v0334::arma156`: Armadillo 15.6's `pinv` of a square matrix over it, its diagonal route at any order; on x86-64 the routines with fused multiply-adds choose at run time between a copy built for AVX2 and FMA and the portable one, with the same bits, and `dnrm2` runs on the x87 unit (since 0.23.0; the 80-bit arithmetic in integers elsewhere, the same bits): `with_portable_path` runs the second of each, and the tests hold both against the keys) and `v039` (OpenBLAS 0.3.9 on one thread: levels 1 to 3 as GSL 2.6 and LAPACK call them, with `level3`; of the LAPACK 3.9.0 it bundles `dsytrd` and `dormtr` in `dense`, `dstemr`, `dsterf`, `dstebz`, `dstein` in `stemr`, and `dsyevr` for all eigenvalues and vectors of the lower triangle in `syevr` (`dsyevr_lower` for a matrix of numbers; since 0.27.0 its successor `dsyevr_lower_v2` for any doubles: on a matrix with NaNs or infinities it gives the library's results, the sign and payload of every NaN too on x86-64, says how many eigenvalues the library wrote, and returns an error on the matrices on which the library's bisection never ends, which are most matrices of order 3 or more with a NaN), and `dsyev` for the same in `syev`, with `dorgtr`, `dsteqr`, `dlartg` and `dlasr`; the size of the workspace is an argument of both, because it chooses the blocked or the unblocked path; since 0.26.0 `dgemm`, `dgemv`, `dsymv` and the kernel of the level-3 routines compute many elements at once, with the AVX2 copy and the portable one, every bit as before: a block whose result holds a NaN is computed again by the released loops, so that the sign of the NaN stays, and `tests/v039_fast.rs` holds the new forms to the released ones on fresh random inputs). A routine is added with a key from the library itself; another version or another core goes beside these under its own name | `tests/fixtures/arma_dot_haswell.tsv` (`sdot_fixture.R`); `tests/fixtures/v0334_*.txt`, made by `validation/openblas/make_key_v0334.sh` in the image that holds the library (`v0334_qr.txt`, `v0334_syrk.txt`, `v0334_potrf.txt` and `v0334_svd.txt` by `make_key_v0334_dense.sh`, in the image of SAIGE 1.5.3; the first and the third compared without the sign of NaNs; `v0334_arma156_pinv.txt` from Armadillo itself there, by `make_key_arma156_pinv.sh`) (long outputs as `h:` and a hash; `FAST_OPENBLAS_KEY=<dir>` reads full keys and names the first word that differs); `tests/fixtures/v039_*.txt`, made by `validation/openblas/make_key_v039.sh`, `make_key_v039_stemr.sh`, `make_key_v039_syev.sh` and `make_key_v039_syevr_nan.sh` (`v039_dsyevr_nan.txt`: 1,367 matrices with NaNs and infinities, each given 3 seconds, 527 of which the library does not finish and the key says so; off x86-64 compared with every NaN taken as any other) inside the static binary of GEMMA 0.98.5, which holds the library (`validation/pinned_gemma/inject.sh`) |
| `crates/r_openblas` (`fast_r_openblas`) | R 4.5.2 over OpenBLAS 0.3.34: `qr`, `lm.fit`, `glm.fit`, matrix products, `solve`. For a tool whose original runs R linked to OpenBLAS; `fast_rstats` holds the same functions over the reference BLAS | `tests/fixtures/r_openblas_key.txt`, made by `validation/r_openblas/make_key.R` |
| `crates/tabix` (`fast_tabix`) | windows of a bgzip-compressed, tabix-indexed table | `tests/fixtures/queries.tsv`, from htslib 1.19 (`validation/tabix/make_key.py`) |
| `crates/dcdflib` (`fast_dcdflib`) | the chi-square tail with one degree of freedom, as GCTA calls DCDFLIB | `tests/pchisq1_fixture.tsv`, from GCTA's copy of DCDFLIB (`validation/dcdflib/make_key.sh`); `tests/pchisq1_o0_fixture.tsv`, from PWCoCo's copy built without `-O` (`o0`; `make_key_o0.sh`) |
| `crates/numpy` (`fast_numpy`) | NumPy 2.4.3: its order of summation and the statistics on it (`reduce`, `stats`), `power` (`umath`), numbers and float arrays as text (`text`), and `linalg.lstsq`, `solve`, `svd` (values), `cond` with the reference BLAS and LAPACK 3.11.0 (`linalg`) | `tests/fixtures/*.tsv` and `*.txt`, each from NumPy itself by the `*_gen.py` beside it |
| `crates/scipy` (`fast_scipy`) | `scipy.stats` of scipy 1.15.0: `chi2.sf`, `chi2.isf`, `norm.sf`, `norm.isf`, `norm.pdf`, `t.sf` (for LDSC), through cephes and cdflib | `tests/fixtures/stats_*.tsv`, from scipy 1.15.0 (`tests/fixtures/stats_gen.py`) |
| `crates/pandas` (`fast_pandas`) | pandas 2.3.3: `read_csv` and `to_csv` (`io`), statistics of series and frames (`stats`), the text of frames and series (`display`) | `tests/fixtures/io_*`, `stats_key.tsv`, `display_key.txt`, from pandas itself (`io_gen.py`, `stats_gen.py`, `display_gen.py`) |
| `crates/mpfr` (`fast_mpfr`) | numbers of a fixed precision with correct rounding, as MPFR 4.2.1 and Rmpfr give them: sums, products, quotients, `exp`, `log`, comparisons, the conversion to double | `tests/mpfr_fixture.tsv`, from Rmpfr 0.9-5 (`validation/mpfr/make_key.R`) |
| `crates/eigen` (`fast_eigen`) | Eigen 3.3.9's reductions, vector `exp`, dense products, Cholesky factorisation and triangular solve in their SSE2 order (`v339`), each also in a form that writes into buffers of the caller (`*_into`, `*_in_place`); a later Eigen or another build goes beside it under its own name. `v340`: Eigen 3.4.0 as GCTA builds it, with cojo_fast's `sparse.rs` and `kernels.rs` moved unchanged (`SimplicialLDLT`, AMD, packed-genotype kernels) and the dense reductions and sparse products of PWCoCo; `v3390`: Eigen 3.3.90 as PWCoCo bundles it, whose `minCoeff`/`maxCoeff` differ (NaN, signed zeros) and the rest re-exported from `v340` | `tests/redux_fixture.tsv`, `tests/dense_fixture.tsv`, from Eigen itself (`validation/eigen/make_key.sh`); `tests/v340_fixture.tsv`, `v3390_fixture.tsv`, one generator against both versions (`make_key_v340_v3390.sh`) |
| `crates/cxx` (`fast_cxx`) | C and C++ text and numbers on glibc 2.39 and libstdc++: cojo_fast's `fmtg` moved unchanged (`%g`, `ostream << double`), `glibc` (`strtod` with ERANGE, `strtol`, `atof`, `atoi`), `libstdcxx` (`stod`, `stoi`, `Istream` for `>>`), `fmt703` (fmt 7.0.3's `{}`, `{:.Nf}`, `{:.Ne}`) | `tests/{num,int,str,seq}_fixture.tsv`, from a C++ program in the image of PWCoCo 1.1.1 (`validation/cxx/make_key.sh`); `validation/cxx/fmtg_known_differences.tsv` |
| `crates/superlu` (`fast_superlu`) | SuperLU 7.0.1's `dgssv` as Armadillo's `spsolve()` calls it (COLAMD, pivot threshold 1, no equilibration, no refinement), over `fast_openblas::v0334` (`v701`); another version or other options go beside it under their own name | `tests/fixtures/dgssv_key.txt`, from SuperLU itself over OpenBLAS 0.3.34 (`validation/superlu/make_key.sh`; solutions of orders above 64 as `h:` and a hash; `FAST_SUPERLU_KEY=<dir>` reads the full key) |
| `crates/cholmod` (`fast_cholmod`) | R's `solve()` of a sparse symmetric matrix as Matrix computes it: `v520` is CHOLMOD 5.2.0 as Matrix 1.7-6 bundles and sets it (`cholmod_analyze` with the default strategy, simplicial `L D L'` by `cholmod_rowfac`, `cholmod_solve` in its forms for one to four right-hand sides) with AMD 3.3.1 in `v520::amd`; `matrix176` is Matrix 1.7-6 under R 4.5.2 around it (`readMM` with `scan()`'s numbers, and `read_mm_scan`, `readMM` of any file, damaged ones too, with R's warnings and stops; `tsort`, `x[i, i]`, `diag<-`, `t`, `solve(<dsCMatrix>, b, sparse = TRUE)` as a `Solver` that keeps the factor, `t(g) %*% x`). METIS and the sparse LU fallback are not ported: such a matrix is an `Err`. Another version of CHOLMOD or of Matrix goes beside these under its own name | `tests/fixtures/{solve,pipe,tsort,readmm,readmm_bad}.txt`, from Matrix itself in the image of SAIGE 1.5.3 (`validation/cholmod/make_key.R`; `readmm_scan.txt`, `make_key_scan.R`; `container/original/saige_1.5.3.def`; long results as `h:` and a hash; `FAST_CHOLMOD_KEY=<dir>` reads full keys, `FAST_CHOLMOD_SHOW=<id>` prints a case of `solve.txt`) |
| `crates/skat` (`fast_skat`) | SKAT 2.2.5's `Met_SKAT_Get_Pvalue` and its parts under R 4.5.2 with OpenBLAS 0.3.34 on glibc 2.31 (`v225`): `qfc`, `skat_davies`, Liu, `get_lambda`, `get_pvalue_lambda`, SKAT-O. It rests on routines added for it elsewhere, whose keys are here or beside them: `fast_rstats::stats::integrate` (R's `integrate()`), `fast_r_openblas::eigen_symmetric_values` and `chol_pivot`, `fast_openblas::v0334::lapack`, `fast_rlib::nmath::r452` (R 4.5.2's `pchisq`/`qchisq` with a non-centrality, `dchisq`, `pcauchy`, on glibc 2.31, and since 0.19.0 `dbeta`, `lbeta`, `qnchisq_log` for SAIGE; `expl` follows the x87 instruction `f2xm1` as correctly rounded, which it is not always: 99.75% of results identical, and the line of its key that differs is listed in `validation/nmath_r452/r452_expl_known_differences.tsv`), `fast_libm::v231::atan`, `tan`, `atan2` (correctly rounded, as that glibc is) and `expm1`. Another version of SKAT, of R or of the BLAS goes beside it under its own name | `tests/fixtures/*.txt`, from SKAT itself in the image of SAIGE 1.5.3 (`validation/skat/make_key.R`; every third line of the key; `FAST_SKAT_KEY=<dir>` reads a whole one); `crates/rlib/tests/fixtures/r452_*.tsv` (`validation/nmath_r452/`), `crates/libm/tests/v231_dyn_fixture.tsv` and `v231_tan_fixture.tsv` (`validation/libm/gen_v231_dyn.c`, `gen_v231_tan.c`), `crates/rstats/tests/fixtures/integrate.txt`, `crates/r_openblas/tests/fixtures/eigen.txt` and `chol.txt`, `crates/openblas/tests/fixtures/v0334_r_*.txt` (the files of the same script that belong to those crates), `crates/openblas/tests/fixtures/v0334_sym_*.txt` (`validation/openblas/make_key_v0334_lapack.sh`) |
| `crates/boost` (`fast_boost`) | Boost.Math as the R package BH holds it, compiled by R on x86-64 with glibc 2.31 (`v190`, Boost 1.90 of BH 1.90.0-1): `beta_pdf` (`pdf(beta_distribution<>(a, b), x)`, in `long double` through `fast_libm::v231::x87`, so its key is per processor; the densities where it differs from the port in the last bit are listed in `validation/boost/beta_pdf_<processor>_known_differences.tsv`; `v190::native`, since 0.20.0, is the same density on `fast_libm::v231::x87::native`, identical on every line of the key of the processor it runs on, `tests/v190_native.rs`) and `cauchy_cdf`, with Boost's exceptions as `Err` and their messages. Another version of Boost goes beside it under its own name | `tests/fixtures/beta_pdf_<processor>.tsv` and `cauchy_cdf.tsv`, from Boost itself in the image of SAIGE 1.5.3 (`validation/boost/make_key_v190.sh`, `make_key_v190.cpp`; on an Intel processor `validation/intel_keys.sh`) |
| `crates/gsl` (`fast_gsl`) | GSL 2.6 over OpenBLAS 0.3.9 (`v26`): the tails and quantiles `cdf` (`chisq_q`, `chisq_qinv`, `fdist_q`, `gaussian_p`, `ugaussian_qinv`) with the special functions under them (`sf`), the root solvers `brent` and `newton` (`roots`), `gsl_eigen_symm` (`eigen`), LU and Cholesky decomposition with solve, inverse and determinant (`linalg`), and `gsl_blas` on row-major matrices (`blas`). Another version of GSL or GSL over another BLAS goes beside it under its own name | `tests/fixtures/v26_*.txt`, made by `validation/gsl/make_key.sh` inside the static binary of GEMMA 0.98.5 (long outputs as `h:` and a hash, with `n:` and a second hash without the sign of NaNs where the output has one: off x86-64 the sign of a NaN made by an invalid operation is the processor's, and that hash is the one compared there; `FAST_GSL_KEY=<dir>` reads full keys) |

The pinned originals are in the README; `container/original/Dockerfile` installs them, except
the static binary of GEMMA 0.98.5, which `validation/pinned_gemma/inject.sh` downloads and
checks by its SHA-256. `container/original/saige_1.5.3.def` is the image of SAIGE 1.5.3, pinned by
its digest, whose R 4.5.2 holds Matrix 1.7-6: the key of `crates/cholmod` is made in it.

## Rules for a change

* The order of floating-point operations is part of the result. Do not reorder a sum, replace
  a division by a multiplication, let the compiler fuse a multiply and an add, or link a BLAS.
* A routine that follows another version of its original gets its own function beside the
  first, named by the version (`fread::Version`), with its own key.
* Nothing calls the platform's maths library: not `f64::exp`, `ln`, `ln_1p`, `exp_m1`,
  `powf`, `sin`, `cos`, `acos`, `log2` or any other function of `f64` that is not exact (`sqrt`,
  `abs`, `floor` and the like are). Use `fast_libm` (`use fast_libm::Glibc;` gives
  `x.glibc_exp()` and so on), and port a missing function there with its key. Where NA and
  NaN can meet in double arithmetic, use `fast_base::x86`.
* A released routine never changes a bit. A fix or another version of the original is a new
  routine beside the old one, with its own key, in a new release.
* **Rewriting a released routine** (to be faster, to share code with another) is allowed
  only with a test, in the same pull request, that runs the old form and the new one on
  fresh random inputs and compares every bit; the old form stays in the tests as the
  reference, and the release notes name the test. The stored key is not enough for a
  rewrite: it holds the inputs somebody thought of. The tools rest on this: they raise
  their pin on the strength of their bundled key alone
  ([CONTRIBUTING.md, "Raising a pin"](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md#raising-a-pin)).
* **A key file that a release holds may gain lines and never loses or changes one.** CI
  (`keys` in `ci.yml`) compares every file under `crates/*/tests` that is not a script with
  the last release and fails on a removed or changed line (a crate that leaves the
  repository whole, as `plink` and `plink2` did, takes its keys with it). A key that is wrong is not
  corrected in place: the routine it belongs to gets a successor with a key of its own.
* **After a release**, CI (`bump` in `ci.yml`) opens a pull request in every repository of
  the organisation that pins an older tag (the workflow `bump-dependents` of
  fast-genetics/.github). It needs the organisation's secret `BUMP_TOKEN`; without it the job
  says so and does nothing.
* **Adding a routine:** with its answer key: the script that makes it against the pinned
  original, committed next to the fixture, and a test that compares every bit. Only
  synthetic or public data.
* A tool takes a routine from here only when its own whole answer key stays identical with
  it; where the tool's copy and the library's differ, the difference is found and written
  down first (issue 19).
* **Releasing:** raise the version in `Cargo.toml` and write `docs/releases/vX.Y.Z.md` (what
  was added, and any result that changes) in the pull request. When it is merged and every
  test has passed on `main`, on all four platforms, CI (`release` in `ci.yml`) tags the merge commit `vX.Y.Z` and
  publishes the release with those notes; nobody makes a tag by hand. A new routine raises the
  minor version. Tools depend on the tag.

## What must never be written here

This repository is public, with its whole history: every
commit of every branch, commit messages, branch names, release files, container images, CI
logs, and the text of issues, pull requests and their comments. A session that has worked on
a cluster or with private data knows things that must not arrive here. Before every commit,
push, issue, pull request and comment, read what you are about to write and look for:

* **Restricted data and what is derived from it:** genotypes, per-variant statistics, LD
  matrices, per-locus or per-sample results. Aggregate counts and timings of a private run
  may be reported, marked as private, if its data access agreement allows it; if you do not
  know that it does, ask.
* **What identifies an unpublished analysis:** the names of its cohorts, datasets, traits or
  studies, its dates, its design, the names of its pipeline stages, its file layout. Write
  "a private production run", not what it was.
* **Where the work ran:** the names of clusters, partitions, queues, accounts and projects,
  host names, user names, home and scratch paths, job logs and job ids.
* **Credentials:** tokens, keys, passwords, and the contents of environment variables.
* **Links into private places:** private documents, internal chats, private repositories.

Test data and examples are synthetic or public and downloadable, never a piece of private
data cut small. Validation scripts that are committed run on public data only; a script
written for a private run stays out of the repository.

If you are not sure whether something may be said, do not write it: describe it in general
terms and ask the person who directs the work. If you find that something of this kind is
already in the repository, in an issue or in a pull request, say so to that person at once,
without repeating it in a new public text, and do not rewrite history on your own.

## Contributing, and where the work is tracked

The organisation's rules are written in one place and hold here:
[CONTRIBUTING.md of fast-genetics/skills](https://github.com/fast-genetics/skills/blob/main/CONTRIBUTING.md).
Read it before starting work: where issues are filed and how work is tracked, who merges a
pull request (the rule differs for members of the organisation and for contributors from
outside), and the bar a tool must meet. The method for making a tool is the
[`port-tool` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/port-tool/SKILL.md).
