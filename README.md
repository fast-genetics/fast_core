# fast_core

The shared foundations of the [fast-genetics](https://github.com/fast-genetics) tools: the
parts of R's runtime that the originals' results rest on, reproduced bit for bit (random
numbers, distribution functions, statistics, linear algebra in R's order), 80-bit arithmetic
without x86-only code, the reader for PLINK panels, and the harness that compares a port with
its answer key.

This is a library for the tools of the organisation, not a tool to run. What goes here, in
which order, and how each tool moves onto it is in
[fast-genetics/skills, issue 19](https://github.com/fast-genetics/skills/issues/19).

## The crates

| Crate | Directory | Holds | Answer key (bundled) |
|---|---|---|---|
| `fast_base` | `crates/base` | values as R holds them (with its NA), their text form with every bit, tab-separated tables, the answer-key harness (`golden`), 80-bit arithmetic in integers (`f80`) | `f80`: 3,000 cases of 7 operations computed by the x87 unit (`validation/f80/gen.c`) |
| `fast_rlib` | `crates/rlib` | R 4.3.3's generator (`set.seed`, `runif`, `rnorm`, `sample`), and of `src/nmath` the normal, t, chi-square, F, beta, gamma, binomial and Poisson functions, `gamma`, `lgamma`, `beta`, `lbeta`, R's `^`, `binom.test`, `psych::r.test` | R 4.3.3 (`tests/fixtures/make_*.R`) |
| `fast_rstats` | `crates/rstats` | `sum`, `mean`, `var`, `sd`, `cov`, `cor`, `median`, `mad`, `quantile`, `sort`, `order`, `cumsum`, `density` with its FFT, `approx`, `lm` and `summary.lm` (LINPACK `dqrdc2`), `optim` (Nelder-Mead); `%*%`, `crossprod`, `solve`, `eigen` of 1 x 1, through the reference BLAS and LAPACK in their order of operations | R 4.3.3 with the reference BLAS and LAPACK (`tests/fixtures/*_gen*.R`) |
| `fast_plink` | `crates/plink` | a PLINK 1 binary fileset as PLINK 1.9 loads it (`Panel`), with PLINK's reading of numbers and wrapping of log lines | none of its own yet: the plain loader against the fast one (`tests/panel.rs`); against PLINK 1.9 only through mr_fast's key of clumping and of the LD matrix |

Each crate's tests compare every bit of every number with the stored output of the original
(the sign and payload of a NaN excepted, which R does not show). Every number in the
fixtures is written with all its bits.

The crates were taken from [mr_fast](https://github.com/fast-genetics/mr_fast) at commit
`15666e7`, where they were written and validated; the computations are those of that commit.

## Pinned originals

* R 4.3.3 of Ubuntu 24.04 (`r-base-core`), x86-64, glibc 2.39, the reference BLAS and LAPACK
  3.12.0 (no OpenBLAS), the R package psych 2.4.1 for `r.test`. Also the platform of the
  fixtures: some of R's results go through the C library's `exp`, `log`, `pow`.
* PLINK 1.9, v1.90b7.2 64-bit (11 Dec 2023), the Ubuntu 24.04 package `plink1.9`.
* The 80-bit results: the x87 unit of an x86-64 processor (`validation/f80/gen.c`).

`container/original/Dockerfile` describes this installation.

## Using it from a tool

```toml
[dependencies]
fast_rlib = { git = "https://github.com/fast-genetics/fast_core", tag = "v0.1.0" }
```

Pin a tag, never a branch, and commit `Cargo.lock`: a release of a tool is then reproducible.
The answer-key harness (`fast_base::golden`) reads the key of the tool that runs it: the first
`tests/golden` from the current directory upwards, or the directory in `FAST_GOLDEN_DIR`.

## Rules

* Every routine has its own bundled answer key against a pinned original.
* A released routine never changes a bit. A routine that must follow another version of R is
  added beside the old one, not in its place.
* No x86-only code. CI runs every test on Linux x86-64 and arm64, macOS on Apple silicon and
  Windows x86-64.

## Other platforms

The keys are pinned to Linux x86-64 with glibc 2.39, and only there is every bit promised
(CI fails on a difference there). On the other platforms everything builds and runs, and CI
reports, without failing, what differs (`v0.1.0`):

* **Linux arm64:** 2 of 143 cases of `%*%` give NaN where R on x86-64 gives NA (arm64
  propagates the payload of a NaN otherwise). Everything else is identical.
* **Windows x86-64:** the functions of `src/nmath` (up to about 5 % of the values of a
  function; of the differences shown in the log, half are one unit in the last place and the
  largest is 1e-13 relative) and `density` (183 of 208 calls, about 1e-14 relative), because
  they call the C library's `exp`, `log` and `pow`, and Windows' are not glibc's. The generator, `sample`, `lm`, `optim`, the summaries,
  the linear algebra, the 80-bit arithmetic and the panel are identical.
* **macOS (Apple silicon):** the same 2 cases of `%*%` as on Linux arm64; the functions of
  `src/nmath` (up to about 1 % of the values of a function) and `density` (20 of 208 calls),
  for the same reason as on Windows (Apple's C library). Everything else is identical.

What the library should promise there (a portable copy of glibc's functions, a tolerance, or
nothing) is open in [issue 19](https://github.com/fast-genetics/skills/issues/19).

## Build and test

```bash
cargo test --release
```

## Licence

GPL-3.0-or-later. See [LICENSE](LICENSE). The code follows other projects operation for
operation; they are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
