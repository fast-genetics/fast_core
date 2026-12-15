# Validation

fast_core is a library: it has no command to run, no benchmark and no public campaign of its
own. What it promises is that every routine returns the bits of its pinned original, on every
platform. This document says, crate by crate, what that promise rests on, which tools rest on
the crate, and what of the original is not here. The sizes of the keys are those of the
[README](../README.md); the pinned originals are listed there in full.

## What is checked, and where

* **The bundled answer keys.** Every crate has fixtures written by the original itself, and
  the script that wrote them beside them. `cargo test --release` compares every bit of every
  number (R's own fixtures leave out the sign and payload of a NaN, which R does not show,
  and keep NA apart from NaN). No comparison has a tolerance; 197 lines of the x87 key and 2
  of the beta key are listed known differences (AMD's x87 instructions are not correctly
  rounded), each with both values, and so is 1 line of the key of R 4.5.2's `expl` (0.16.0),
  which rests on the same instruction. The x87 instructions `f2xm1`, `fyl2x` and `fyl2xp1`
  are computed here correctly rounded (`fast_libm::v231::x87`); no rule that reproduces the
  processor's results is known. The lists are `validation/libm/v231_x87_amd_f25m1_known_differences.tsv`,
  `validation/boost/beta_pdf_amd_f25m1_known_differences.tsv` and
  `validation/nmath_r452/r452_expl_known_differences.tsv`: a line that is not listed must
  give the key's value, a listed one the port's value of the list, so a test fails as well
  when a listed line starts to agree.
* **The platforms.** CI runs every test on Linux x86-64 for every pull request, in the release
  and the test profile, and on Linux arm64, macOS on Apple silicon and Windows x86-64 before
  every release: every bit on all four, or no release is made. The tools test on Linux
  x86-64 only, so this is where the other platforms are checked for them.
* **The tools' own keys and campaigns.** A tool takes a routine from here only when its whole
  answer key stays identical with it, and its public campaign runs the routine on real data.
  Those results are in each tool's `docs/VALIDATION.md`, not here.
* **Not checked here:** speed against the original (a tool's benchmark measures it where it
  matters), and anything of an original that no tool calls.

## The crates

"Tools" are the released tools whose `Cargo.toml` names the crate (8 December 2026).

| Crate | Original, pinned | Tests | Tools | Not here |
|---|---|---|---|---|
| `fast_base` | the x87 unit of an x86-64 processor; data.table 1.14.10 and 1.18.6.1 (for files of names: 1.18.6.1 in the image of SAIGE 1.5.3) | `tests/f80.rs`, `ld.rs`, `fread.rs`, `fwrite.rs` | susie_fast, mr_fast, coloc_fast, hyprcoloc_fast, popkin_fast | of data.table, everything but `fread`'s reading of a decimal number and of a file of one name per line and `fwrite`'s text of a double; of such a file, those fread could read as several columns or with quotes (a separator, a tab, a quote within a line), control characters and a carriage return within a line (refused) |
| `fast_libm` | glibc 2.39, x86-64 with FMA; glibc 2.31 (`v231`; for `v231::x87` in the image of SAIGE 1.5.3, on AMD processors of the families 23 and 25) | `tests/libm.rs`, `v231_*.rs`; in CI also the runner's glibc on 20 million fresh inputs per function and path | susie_fast, mr_fast, coloc_fast, hyprcoloc_fast, and the crates below that need `exp` or `log` | every function but the eleven listed; `lgamma` for x < 0; glibc's variants for processors without FMA; of glibc 2.31's `long double` functions, all but `expl`, `expm1l`, `logl`, `log1pl` and `powl`, and the processor's rounding of the x87 instructions under them (computed correctly rounded: on AMD processors 2.6% to 3.4% of the instructions' results and 0.3% to 2.8% of the functions' differ in the last bit of the 64-bit significand; 197 lines of the key are listed known differences; no Intel processor was measured) |
| `fast_rlib` | R 4.3.3; psych 2.4.1; R 4.5.2 on glibc 2.31 for `nmath::r452`, in the image of SAIGE 1.5.3 | `tests/rng.rs`, `nmath.rs`, `nmath_r452.rs` | susie_fast, mr_fast, coloc_fast, hyprcoloc_fast, popkin_fast, saige_fast | what of R's generators and of `src/nmath` the README does not list |
| `fast_rstats` | R 4.3.3 with the reference BLAS and LAPACK; Matrix 1.7-4; R 4.5.2 for `merge_rows_with_repeats` and `as_numeric` | `tests/stats_*.rs`, `linalg.rs`, `text.rs`, `matrixmarket.rs` | the same six | `eigen` beyond 1 x 1; `optim` methods other than Nelder-Mead and Brent; `writeMM` of matrices that are not symmetric; `as.numeric()` of text with bytes outside ASCII |
| `fast_openblas` | OpenBLAS 0.3.30 through RcppArmadillo 15.0; OpenBLAS 0.3.34 in the image of SAIGE 1.5.3 for `v0334::lapack`'s QR, `dsyrk`, `dpotrf`, `dpotri` and `dgesdd`, and Armadillo 15.6 (RcppArmadillo 15.6.2) there for `v0334::arma156::pinv` | `tests/dot.rs`, `v0334_dense.rs` | saige_fast | every routine but `sdot`; every kernel but Haswell's (the AVX-512 kernel gives other last bits); `dgesdd` of an order above 25 (`dbdsdc`'s divide and conquer) or of a matrix that is not square or holds an infinity (the library can loop for ever on one: 5 of 100 random such matrices in `svd_inf` of `gen_v0334_dense.c`), and with it `pinv` of a matrix of order above 25 that is not diagonal (Armadillo's refusal of NaN and infinities is reproduced), and `pinv`'s route through `dsyevd` for a symmetric matrix above 40; the sign of a NaN in the results of `v0334::lapack::dgeqrf`, `dorgqr`, `dpotrf_lower_small` and `dpotri_lower_small` (x86-64 picks between two NaNs by the place of each operand in the instruction, which the ported kernels do not follow): 349 of the 2,614 lines of the QR key and 46 of the 878 of `dpotrf`/`dpotri` differ in it alone, every other bit is compared and any other difference fails; SAIGE gives these routines finite numbers only |
| `fast_tabix` | htslib 1.19 | `tests/tabix.rs` | susie_fast, cojo_fast | everything of htslib but the lines of a window of a tabix-indexed text table |
| `fast_dcdflib` | DCDFLIB as GCTA 1.95.4 carries it; for `o0`, as PWCoCo 1.1.1 carries and builds it (no `-O`) | `tests/pchisq1.rs`, `pchisq1_o0.rs` | cojo_fast | every function but the chi-square tail with one degree of freedom |
| `fast_numpy` | NumPy 2.4.3 with the reference BLAS and LAPACK 3.11.0 | `tests/reduce.rs`, `text.rs`, `umath.rs`, `linalg.rs` | ldsc_fast | what the README does not list; `lstsq` and `solve` with several right-hand sides, `lstsq` and `cond` with m < n, the singular vectors of `svd`, `power` with an array of exponents |
| `fast_scipy` | SciPy 1.15.0 | `tests/stats.rs` | ldsc_fast | every function of `scipy.stats` but the six listed |
| `fast_pandas` | pandas 2.3.3 | `tests/io.rs`, `stats.rs`, `display.rs` | ldsc_fast | the engines of `read_csv` other than the C engine; what of pandas the README does not list |
| `fast_mpfr` | Rmpfr 0.9-5 on MPFR 4.2.1 | `tests/mpfr.rs` | hyprcoloc_fast | precisions above 128 bits; rounding other than to nearest; functions other than `exp` and `log` |
| `fast_eigen` | Eigen 3.3.9 as RcppEigen 0.3.3.9.4 carries it, SSE2 without FMA | `tests/redux.rs`, `dense.rs` | hyprcoloc_fast | other builds of Eigen (AVX, FMA); matrices above 120 rows in the triangular solve |
| `fast_eigen::v340`, `v3390` | Eigen 3.4.0 built as GCTA 1.95.4 is; Eigen 3.3.90 as PWCoCo 1.1.1 bundles and builds it | `tests/v340_v3390.rs` (both keys against both modules, both kernel paths) | none yet (for pwcoco_fast; cojo_fast holds its own copy) | the sign of a NaN made by adding two NaNs (it follows the compiler's choice of operand order; any other bit of such a result is compared); supernodal and `LLT` sparse factorisations; Eigen's other orderings |
| `fast_cxx` | glibc 2.39 and the libstdc++ of GCC 14.2 (Ubuntu 24.04), fmt 7.0.3 as spdlog 1.8.1 bundles it, built with PWCoCo 1.1.1's flags | `tests/key.rs` | none yet (for pwcoco_fast) | locales other than C; `strtod`'s rounding modes other than to nearest; fmt's other formats and widths; `stoi` and `>>` in bases other than 10; cojo_fast's `atof` and `atoi` differ from glibc's on NaN payloads, hexadecimal numbers beyond 53 bits and integers outside `int` (204 listed known differences); its `atof` of a hexadecimal number below the normal range is the platform's (`powi`): 3 texts of the key, listed with the value of each platform |
| `fast_skat` | SKAT 2.2.5 under R 4.5.2 with OpenBLAS 0.3.34 (Haswell kernels, one thread) on glibc 2.31 | `tests/key.rs`; under it `fast_rstats` `tests/stats_integrate.rs`, `fast_r_openblas` `tests/eigen_chol.rs`, `fast_openblas` `tests/v0334_lapack.rs` and `v0334_r_lapack.rs`, `fast_rlib` `tests/nmath_r452.rs`, `fast_libm` `tests/v231_dyn.rs` and `v231_tan.rs` | none yet (for saige_fast) | resampling (`Score.Resampling`), `p.val.log`, `isFast`; `dsyevr`'s fallback to bisection when `dsterf` fails (never reached); of R's noncentral chi-squared the `log.p` forms; `expl` is identical only where the x87 `f2xm1` is correctly rounded (99.75% of 400,020 arguments), which no result of the keys depends on |
| `fast_boost` | Boost 1.90 (BH 1.90.0-1) compiled by R 4.5.2 on glibc 2.31, in the image of SAIGE 1.5.3 | `tests/v190.rs` | none yet (for saige_fast) | every function but the beta density and the Cauchy distribution function; the processor's rounding of the x87 instructions under the beta density (2 densities of the key, found on a larger key of 69,041, differ in the last bit on AMD processors and are listed known differences; no Intel processor was measured) |
| `fast_cholmod` | Matrix 1.7-6 (CHOLMOD 5.2.0, AMD 3.3.1) under R 4.5.2, in the image of SAIGE 1.5.3 | `tests/key.rs` | none yet (for saige_fast) | METIS: CHOLMOD tries it when AMD's ordering needs 500 operations or more per entry of `L` and `L` has five times the entries of `A` or more; such a matrix is refused (1 of the 280 systems of the key: 6,000 nodes joined by random pairs, three to a row). The sparse LU factorisation `solve()` goes on to when a pivot is exactly zero (the error of `Cholesky()` is returned and compared). Supernodal and `L L'` factorisations, `Imult`, `solve()` with `sparse = FALSE` or other systems than `A x = b`, general (`dgCMatrix`) and complex matrices. Of `readMM`: in `read_mm` (0.17.0), the `array` representation, `pattern` and `complex` elements, and the words `scan()` reads as numbers beside decimal ones (`NA`, `Inf`, `NaN`, hexadecimal); in `read_mm_scan` (0.18.0), which reads damaged files and stops where R stops, hexadecimal numbers, numbers with bytes outside ASCII, quotes in the header and control characters (refused). `x[i, i]` with a repeated index, and a matrix of one row (R drops it to a number) |

A crate holds the part of its original that the tools call, and no more. A routine that a new
tool needs is added with its own key (`AGENTS.md`, "Rules for a change"); what a crate lacks
is then one pull request away, and nothing that is released changes.

## Running it

```bash
cargo test --release      # every key, under a minute
cargo test                # the same in the test profile
cargo run --release -p fast_libm --example against_system -- all 20     # fast_libm against this machine's glibc (2.39, x86-64 with FMA and AVX2)
```

A key is made again by the script named in the README's table, inside the installation that
`container/original/Dockerfile` describes.
