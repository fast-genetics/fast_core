# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_base::fwrite::write_double (crates/base/tests/fixtures/
# fwrite_double.tsv): how data.table 1.18.6.1's fwrite() writes a double (writeFloat64 of
# src/fwrite.c), with its options scipen, dec and forceDecimal and na = "NA". Made under R 4.5.2
# in the image of SAIGE 1.5.3 (data.table 1.18.6.1), with
#   Rscript make_key_fwrite.R <output file>
# A line: the double as its 64 bits in hexadecimal, scipen, dec, forceDecimal (T or F), and the
# text fwrite writes.
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "fwrite_double.tsv"
stopifnot(getRversion() == "4.5.2", packageVersion("data.table") == "1.18.6.1")
set.seed(20261220)
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
from_bits <- function(h) {
  v <- vapply(h, function(s) readBin(as.raw(strtoi(substring(s, seq(1, 15, 2), seq(2, 16, 2)), 16L)), "double", endian = "big"), 0)
  unname(v)
}
rhex <- function(n, lo = 0, hi = 2046) {
  # doubles with random fractions and binary exponents from lo to hi (0: subnormal)
  e <- sample(lo:hi, n, TRUE)
  f <- vapply(seq_len(n), function(i) paste(sprintf("%x", sample(0:15, 13, TRUE)), collapse = ""), "")
  s <- sample(c(0, 8), n, TRUE)
  from_bits(sprintf("%x%s%s", s + e %/% 256, sprintf("%02x", e %% 256), f))
}
x <- c(0, -0, NA, NaN, Inf, -Inf, 1, -1, 0.5, 0.1, 0.2, 0.3, 1/3, 2/3, pi, exp(1), 100, 1000, 30460, 3.1416, 0.0072, 1e-4, 1e-5, 1.5e-10,
       123456, 1e15, 1e16, 1e17, 123456789012345, 1234567890123456, 12345678901234567, 99999.99999999999, 9.999999999999995,
       9.99999999999999, 9.999999999999990, 0.501983204151282, -0.0274292108081275, .Machine$double.xmax, .Machine$double.xmin,
       4.9406564584124654e-324, 2.2250738585072009e-308, 1e-300, 1e300, 1e-100, 1e100, 1e99, 1e-99,
       2^(seq(-1074, 1023, by = 7)), 10^(-323:308), (1:200) / 10, (1:100) / 1000, seq(0.05, 10, by = 0.05),
       rhex(2500), rhex(500, 0, 1), rhex(600, 1000, 1090), signif(runif(800) * 10^sample(-30:30, 800, TRUE), sample(1:17, 800, TRUE)),
       round(runif(300) * 10^sample(0:16, 300, TRUE)), (sample(1:999999, 200) + 0.5) * 10^sample(-20:5, 200, TRUE))
x <- c(x, -x[sample(length(x), 400)])
f <- tempfile(fileext = ".txt")
rows <- character()
one <- function(v, scipen, dec, force) {
  data.table::fwrite(list(v), f, col.names = FALSE, sep = "\t", na = "NA", scipen = scipen, dec = dec, forceDecimal = force)
  txt <- readLines(f)
  stopifnot(length(txt) == length(v))
  rows <<- c(rows, paste(bits(v), scipen, dec, ifelse(force, "T", "F"), txt, sep = "\t"))
}
one(x, 0L, ".", FALSE)
for (scipen in c(0L, -4L, 3L, 20L, -100L))
  for (dec in c(".", ","))
    for (force in c(FALSE, TRUE))
      if (!(scipen == 0L && dec == "." && !force)) one(x[sample(length(x), 300)], scipen, dec, force)
writeLines(rows, out)
cat(length(rows), "lines\n")
