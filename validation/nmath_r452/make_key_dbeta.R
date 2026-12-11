# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_rlib::nmath::r452::{dbeta, lbeta, qnchisq_log}
# (crates/rlib/tests/fixtures/r452_dbeta.tsv, r452_lbeta.tsv, r452_qnchisq_log.tsv): what
# R 4.5.2 on glibc 2.31 returns (the image of SAIGE 1.5.3). The format is that of make_key.R
# beside it: every double as its 64 bits in hexadecimal, logical arguments as T or F, the last
# column the result.
#
#   Rscript make_key_dbeta.R <output directory> [scale]
#
# scale 1 gives the files kept in the repository.
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
scale <- if (length(args) >= 2) as.numeric(args[2]) else 1
stopifnot(getRversion() == "4.5.2")
set.seed(20261219)
N <- function(n) ceiling(n * scale)
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
emit <- function(name, d, res) {
  cols <- lapply(d, function(v) if (is.logical(v)) ifelse(v, "T", "F") else bits(v))
  lines <- unique(do.call(paste, c(cols, list(bits(res), sep = "\t"))))
  writeLines(lines, file.path(out, paste0("r452_", name, ".tsv")))
  cat(sprintf("%-12s %7d lines, %d NaN/NA results\n", name, length(lines), sum(is.na(res))))
}
sp <- c(NA, NaN, Inf, -Inf, 0, -0)
lu <- function(n, lo, hi) 10^runif(n, lo, hi)
pick <- function(v, n) v[sample.int(length(v), n, TRUE)]
draw <- function(.k, ...) as.data.frame(lapply(list(...), function(v) pick(v, .k)), stringsAsFactors = FALSE)
cross <- function(...) expand.grid(..., KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
q <- function(expr) suppressWarnings(expr)
L <- c(TRUE, FALSE)
rows <- function(d, f) vapply(seq_len(nrow(d)), function(i) q(f(d[i, ])), 0)

# dbeta: both branches (a or b at most 2: lbeta; both above 2: dbinom_raw), the ends, the
# limits of the shapes; frequencies k / (2n) as SAIGE's weights take them
shapes <- c(0, 0.5, 1, 1.5, 2, 2 + 2^-50, 2.5, 3, 7.25, 10, 25, 30, 100, 1e5)
fr <- c((1:200) / 480, (1:200) / 10000, (1:100) / 200000)
d <- rbind(cross(x = c(sp, 0.5, 1, 1e-300, 2, -0.5), a = c(sp, 1, 2.5, -1), b = c(sp, 1, 25), log = L),
           cross(x = c(0, 1, 0.5), a = c(0, 0.5, 1, 2, Inf), b = c(0, 0.5, 1, 2, Inf), log = L),
           draw(N(2500), x = c(runif(400), lu(300, -12, 0), 1 - lu(100, -16, -1), fr), a = c(shapes, lu(80, -2, 3)), b = c(shapes, lu(80, -2, 3)), log = L),
           draw(N(1500), x = fr, a = c(1, 1, 1, 0.5, 2, 1.5), b = c(25, 25, 1, 0.5, 30, 7.25, 10), log = FALSE),
           draw(N(500), x = lu(300, -300, 0), a = lu(80, -3, 6), b = lu(80, -3, 6), log = L))
emit("dbeta", d, rows(d, function(r) dbeta(r$x, r$a, r$b, log = r$log)))

# lbeta: the three branches and the arguments below 1e-306
d <- rbind(cross(a = c(sp, 1, 2.5, 1e-310, 10, -1), b = c(sp, 1, 11, 1e-307, -2)),
           draw(N(2500), a = c(shapes[shapes > 0], lu(200, -3, 4), runif(100, 0, 10)), b = c(shapes[shapes > 0], lu(200, -3, 4), runif(100, 9, 12))),
           draw(N(300), a = lu(100, -320, -300), b = c(lu(100, -320, -300), lu(100, -2, 3))))
emit("lbeta", d, rows(d, function(r) lbeta(r$a, r$b)))

# qchisq(p, df, ncp, lower.tail, log.p = TRUE): p is a logarithm
ncps <- c(0, 0, 1e-9, 1e-3, 0.1, 1, 5, 20, 79.9, 80, 100, 300, lu(30, -6, 2.5))
lps <- c(-lu(200, -16, 2.5), log(runif(200)), log1p(-lu(100, -12, 0)), -1e-300, -745, -800)
d <- rbind(cross(p = c(sp, -0.3, 0.5, -1e-20), df = c(sp, 1, 2.5), ncp = c(sp, 0, 1, 100, -1), lower = L),
           draw(N(700), p = lps, df = c(1, 1, 2, 3, 5, 10, 30, 100, lu(30, -1, 2.5)), ncp = ncps, lower = L),
           draw(N(200), p = lps, df = 1, ncp = c(0, lu(40, -2, 1.5)), lower = FALSE))
emit("qnchisq_log", d, rows(d, function(r) qchisq(r$p, r$df, ncp = r$ncp, lower.tail = r$lower, log.p = TRUE)))
