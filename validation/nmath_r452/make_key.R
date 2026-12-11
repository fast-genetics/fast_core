# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_rlib::nmath::r452 (crates/rlib/tests/fixtures/r452_<function>.tsv):
# what R 4.5.2 on glibc 2.31 returns (the image of SAIGE 1.5.3). Every double is written as its
# 64 bits in hexadecimal, logical arguments as T or F; the last column is the result.
#
#   Rscript make_key.R <output directory> [scale]
#
# scale 0.3 gives the files kept in the repository.
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
scale <- if (length(args) >= 2) as.numeric(args[2]) else 1
stopifnot(getRversion() == "4.5.2")
set.seed(20261211)
N <- function(n) ceiling(n * scale)
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
emit <- function(name, d, res) {
  cols <- lapply(d, function(v) if (is.logical(v)) ifelse(v, "T", "F") else bits(v))
  lines <- unique(do.call(paste, c(cols, list(bits(res), sep = "\t"))))
  writeLines(lines, file.path(out, paste0("r452_", name, ".tsv")))
  cat(sprintf("%-10s %7d lines, %d NaN/NA results\n", name, length(lines), sum(is.na(res))))
}
sp <- c(NA, NaN, Inf, -Inf, 0, -0)
lu <- function(n, lo, hi) 10^runif(n, lo, hi)
pick <- function(v, n) v[sample.int(length(v), n, TRUE)]
draw <- function(.k, ...) as.data.frame(lapply(list(...), function(v) pick(v, .k)), stringsAsFactors = FALSE)
cross <- function(...) expand.grid(..., KEEP.OUT.ATTRS = FALSE, stringsAsFactors = FALSE)
q <- function(expr) suppressWarnings(expr)
L <- c(TRUE, FALSE)
# a table with the flags as columns is computed row by row (R uses only the first element)
rows <- function(d, f) vapply(seq_len(nrow(d)), function(i) q(f(d[i, ])), 0)

dfs <- c(0, 0.3, 0.5, 1, 1, 1, 1.5, 2, 2, 2.5, 3, 4, 5, 7.3, 10, 10.5, 11, 20, 30, 31, 47.5, 100, 219, 1000, 1e5, 1e10)
# pchisq, central
d <- rbind(cross(x = c(sp, 1, 1e-300, 1e300), df = c(sp, 1, 2.5), lower = L, log = L),
           draw(N(1500), x = lu(500, -3, 3), df = c(dfs, lu(60, -2, 3)), lower = L, log = L),
           draw(N(1200), x = lu(500, 0, 3.3), df = c(1, 1, 1, 2, 3, lu(30, -1, 1.5)), lower = FALSE, log = FALSE),
           draw(N(500), x = lu(300, -300, 5), df = c(dfs, lu(60, -5, 6)), lower = L, log = L),
           { df <- pick(c(dfs[dfs > 0], lu(100, -1, 5)), N(800)); data.frame(x = df * (1 + rnorm(N(800)) * pick(c(1e-8, 1e-4, 0.01, 0.3), N(800))), df = df, lower = pick(L, N(800)), log = pick(L, N(800))) })
emit("pchisq", d, rows(d, function(r) pchisq(r$x, r$df, lower.tail = r$lower, log.p = r$log)))
# dchisq
d <- rbind(cross(x = c(sp, 1, 1e-300), df = c(sp, 1, 2.5), log = L),
           draw(N(1500), x = lu(500, -3, 3), df = c(dfs, lu(60, -2, 3)), log = L),
           draw(N(1500), x = c(lu(400, -8, 3.2), runif(300, 0, 45)), df = 1, log = FALSE),
           draw(N(400), x = lu(300, -300, 5), df = c(dfs, lu(60, -5, 6)), log = L))
emit("dchisq", d, rows(d, function(r) dchisq(r$x, r$df, log = r$log)))
# qchisq, central
ps <- c(0, 1, 0.5, 1e-300, 1e-20, 1e-10, 1 - 1e-10, 1 - 2^-53, runif(300), lu(200, -300, 0), 1 - lu(200, -16, 0))
d <- rbind(cross(p = c(sp, 0.3, 1, 2, -1), df = c(sp, 1, 2.5), lower = L, log = FALSE),
           draw(N(2500), p = ps, df = c(dfs, lu(80, -2, 3)), lower = L, log = FALSE),
           draw(N(500), p = -lu(300, -5, 3), df = c(dfs, lu(80, -2, 3)), lower = L, log = TRUE))
emit("qchisq", d, rows(d, function(r) qchisq(r$p, r$df, lower.tail = r$lower, log.p = r$log)))
# pchisq with ncp
ncps <- c(0, 0, 0, 0, 1e-300, 1e-20, 1e-9, 3e-9, 1e-8, 1e-6, 1e-3, 0.1, 1, 5, 20, 40, 79.9, 80, 80.5, 100, 300, 1000, 1417, 1500, 1e4, lu(60, -10, 4))
d <- rbind(cross(x = c(sp, 1, 1e300), df = c(sp, 1, 2.5), ncp = c(sp, 0, 1, 100, -1), lower = L),
           draw(N(1500), x = lu(500, -3, 3.5), df = c(dfs, lu(60, -2, 3)), ncp = ncps, lower = L),
           draw(N(1500), x = lu(500, -1, 3.3), df = c(1, 1, 1, lu(60, -0.5, 1.5)), ncp = c(0, 0, 1e-9, 1e-8, lu(30, -10, -5)), lower = FALSE),
           draw(N(300), x = lu(300, -300, 5), df = c(dfs, lu(60, -5, 6)), ncp = ncps, lower = L),
           { m <- N(600); df <- pick(c(dfs, lu(50, -1, 3)), m); ncp <- pick(ncps, m); data.frame(x = pmax(0, (df + ncp) * (1 + rnorm(m) * pick(c(1e-4, 0.01, 0.3, 1), m))), df = df, ncp = ncp, lower = pick(L, m)) })
d <- d[!(is.finite(d$ncp) & d$ncp > 3000 & is.finite(d$x) & d$x > 1), ]     # long series
emit("pnchisq", d, rows(d, function(r) pchisq(r$x, r$df, ncp = r$ncp, lower.tail = r$lower)))
# qchisq with ncp
d <- rbind(cross(p = c(sp, 0.3, 1, 2, -1), df = c(sp, 1, 2.5), ncp = c(sp, 0, 1, 100, -1), lower = L),
           draw(N(500), p = c(0.5, 1e-20, 1e-10, 1 - 1e-10, runif(100), lu(60, -200, 0), 1 - lu(50, -16, 0)), df = c(dfs[dfs < 1e4], lu(40, -2, 2)), ncp = c(0, 0, 0, 1e-9, 1e-8, 1e-3, 1, 5, 20, 79.9, 80, 100, 300, lu(30, -10, 2)), lower = L))
emit("qnchisq", d, rows(d, function(r) qchisq(r$p, r$df, ncp = r$ncp, lower.tail = r$lower)))
# pcauchy
xs <- c(sp, 1, -1, 1 + 2^-52, 1 - 2^-53, tan(pi * (runif(600) - 0.5)), lu(300, -300, 300), -lu(300, -300, 300), rnorm(300) * 10)
d <- rbind(cross(x = c(sp, 0.3, -2), location = c(sp, 0, 1), scale = c(sp, 1, 2, -1), lower = L, log = FALSE),
           draw(N(3000), x = xs, location = 0, scale = 1, lower = L, log = L),
           draw(N(500), x = xs, location = rnorm(20), scale = lu(20, -2, 2), lower = L, log = L))
emit("pcauchy", d, rows(d, function(r) pcauchy(r$x, r$location, r$scale, lower.tail = r$lower, log.p = r$log)))
# pnorm (the limit moved in R 4.5), lgamma and gamma through the stirlerr of R 4.4
d <- draw(N(1500), x = c(sp, runif(300, -40, 40), runif(100, -38.6, -37.4), lu(100, -300, 2)), lower = L, log = L)
emit("pnorm", d, rows(d, function(r) pnorm(r$x, lower.tail = r$lower, log.p = r$log)))
d <- data.frame(x = c(sp, runif(N(600), 0, 30), lu(N(300), -5, 8), (1:60) / 2), lambda = c(sp, lu(N(600) + N(300) + 60, -3, 3)))
d <- rbind(d, data.frame(x = runif(N(1500), 0, 30), lambda = lu(N(1500), -1, 2)))
emit("dpois", d, q(dgamma(d$lambda, d$x + 1, 1)))    # dgamma(x, shape, 1) is dpois_raw(shape - 1, x) for shape >= 1
