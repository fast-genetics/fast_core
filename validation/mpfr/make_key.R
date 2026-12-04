# The answer key of crates/mpfr: what Rmpfr 0.9-5 on MPFR 4.2.1 returns, with every bit.
#   Rscript make_key.R ../../crates/mpfr/tests/mpfr_fixture.tsv
# Run in an R with Rmpfr (the container of an original that uses it, e.g. hyprcoloc's).
# A line: operation, precision, operands, result. A double is written as the 16 hexadecimal
# digits of its bits; a number of MPFR as kind:sign:exponent:mantissa (kind N, I, Z or F; the
# mantissa in hexadecimal as MPFR stores it: whole 64-bit limbs, the number's bits at the top).
suppressMessages(library(Rmpfr))
out <- commandArgs(TRUE)[1]
dbl <- function(x) vapply(x, function(v) paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""), "")
u32 <- function(i) if (is.na(i)) 2^31 else if (i < 0) i + 2^32 else i
one <- function(o) {
  s <- if (o@sign < 0) "-" else "+"
  if (is.na(o@exp[2])) return(paste0(c("Z", "N", "I")[o@exp[1]], ":", s, ":0:0"))
  stopifnot(o@exp[2] %in% c(0L, -1L))                       # the exponent fits in 32 bits
  limbs <- vapply(o@d, u32, 0)                              # 32-bit pieces, the least significant first
  hex <- paste(vapply(rev(limbs), function(l) sprintf("%04x%04x", as.integer(l %/% 65536), as.integer(l %% 65536)), ""), collapse = "")
  paste0("F:", s, ":", o@exp[1], ":", hex)
}
mp <- function(x) vapply(x@.Data, one, "")
lines <- character(0)
emit <- function(op, prec, ...) lines <<- c(lines, paste(op, prec, ..., sep = "\t"))
set.seed(20261204)
special <- c(0, -0, 1, -1, 0.5, 2, 3, 1/3, 1e-300, 1e300, 5e-324, .Machine$double.xmax, NaN, Inf, -Inf, 709.78, 710, 745, -745, -746, 1e5, -1e5, 7.4e8, 7.5e8, -7.4e8, -7.5e8, 744261117.26, 744261118.4, -744261119, 1e15, -1e15)
rd <- function(n) c(rnorm(n) * 10^sample(-20:20, n, TRUE), rnorm(n), runif(n, -800, 800), round(rnorm(n) * 1000), rnorm(n) * 1e4, exp(rnorm(n) * 40))
for (prec in c(120L, 64L, 128L, 100L, 53L, 113L)) {
  n <- if (prec == 120L) 150 else 20
  x <- c(special, rd(n))
  X <- mpfr(x, prec)
  emit("from_f64", prec, dbl(x), mp(X))
  E <- exp(X); emit("exp", prec, dbl(x), mp(E))
  emit("to_f64", prec, mp(E), dbl(asNumeric(E)))
  L <- suppressWarnings(log(E)); emit("log", prec, mp(E), mp(L))
  y <- sample(c(special, rd(n)), length(x)); Y <- exp(mpfr(y / 3, prec)) * sample(c(-1, 1, 1), length(x), TRUE)
  P <- E * Y; emit("mul", prec, mp(E), mp(Y), mp(P))
  emit("add", prec, mp(E), mp(Y), mp(E + Y)); emit("sub", prec, mp(E), mp(Y), mp(E - Y)); emit("div", prec, mp(E), mp(Y), mp(E / Y))
  emit("log", prec, mp(P), mp(suppressWarnings(log(P))))
  emit("to_f64", prec, mp(P), dbl(asNumeric(P))); emit("to_f64", prec, mp(L), dbl(asNumeric(L)))
  # numbers close to each other: cancellation in the sum, and logarithms near zero
  C <- E * (1 + mpfr(sample(c(-1, 1), length(x), TRUE) * 2^-sample(1:110, length(x), TRUE), prec))
  emit("sub", prec, mp(C), mp(E), mp(C - E)); emit("div", prec, mp(C), mp(E), mp(C / E)); emit("log", prec, mp(C / E), mp(suppressWarnings(log(C / E))))
  cmp <- function(a, b) { v <- a < b; e <- a == b; ifelse(is.na(v), "NA", ifelse(v, "lt", ifelse(e, "eq", "gt"))) }
  emit("cmp", prec, mp(E), mp(Y), cmp(E, Y)); emit("cmp", prec, mp(C), mp(E), cmp(C, E)); emit("cmp", prec, mp(E), mp(E), cmp(E, E))
  if (prec >= 64L) {
    d <- sample(c(special, rd(n), 1:40, 0.1, 1e-4), length(x))
    emit("mul_f64", prec, mp(E), dbl(d), mp(E * d)); emit("f64_mul", prec, mp(E), dbl(d), mp(d * E))
    emit("add_f64", prec, mp(E), dbl(d), mp(E + d)); emit("sub_f64", prec, mp(E), dbl(d), mp(E - d)); emit("div_f64", prec, mp(E), dbl(d), mp(E / d)); emit("f64_div", prec, mp(E), dbl(d), mp(d / E))
    emit("cmp_f64", prec, mp(E), dbl(d), cmp(E, d))
    emit("add_f64", prec, mp(Y), dbl(rep(1, length(x))), mp(1 + Y))
  }
}
# sums as a loop makes them, and the quotients hyprcoloc takes of them
for (r in 1:30) {
  v <- exp(mpfr(rnorm(40) * 10^sample(0:3, 1) + rnorm(1) * 3000, 120)) * runif(40)
  acc <- mpfr(0, 120); for (i in seq_along(v)) acc <- acc + v[i]
  emit("sum", 120L, paste(mp(v), collapse = " "), mp(acc))
  emit("log", 120L, mp(acc), mp(log(acc))); emit("div", 120L, mp(v[1]), mp(acc), mp(v[1] / acc)); emit("to_f64", 120L, mp(v[1] / acc), dbl(asNumeric(v[1] / acc)))
}
writeLines(lines, out)
cat(length(lines), "lines\n")
