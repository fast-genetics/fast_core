# The answer key of fast_r_openblas: R 4.5.2 linked to OpenBLAS 0.3.34 (the conda-forge build),
# with one BLAS thread and the kernels of the Haswell core:
#   OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell Rscript make_key.R <out file>
# Inputs are written as short decimals (both sides read them to the same doubles), outputs
# with every bit, in hexadecimal. A case is a block of lines: "case <kind> <name=value ...>",
# "in <name> <numbers>", "out <name> <words>", closed by "end".
out <- commandArgs(trailingOnly = TRUE)[1]
con <- file(out, "w")
hex <- function(v) { v <- as.double(v); if (!length(v)) return(""); r <- matrix(as.character(writeBin(v, raw(), endian = "big")), nrow = 8); paste(apply(r, 2, paste, collapse = ""), collapse = " ") }
w <- function(...) writeLines(paste(...), con)
num <- function(v, d = 3) paste(formatC(v, format = "f", digits = d), collapse = " ")
rd <- function(n, d = 3, s = 1) round(rnorm(n) * s, d)
cat("# ", R.version.string, "; BLAS ", extSoftVersion()[["BLAS"]], "\n", sep = "", file = con)
set.seed(20261208)

# qr, qr.Q, qr.R, lm.fit
for (n in c(1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 18, 31, 33, 40, 64, 65, 100, 257)) for (p in c(1, 2, 3, 5, 8)) {
  if (p > n) next
  for (kind in c("full", "collinear")) {
    if (kind == "collinear" && (p < 3 || n < 5)) next
    X <- matrix(rd(n * p), n, p)
    if (p >= 2 && n > 3) X[, 1] <- 1
    # a sum of two columns, rounded so that the decimals written below are the numbers used
    if (kind == "collinear") X[, p] <- round(X[, 1] + X[, 2], 3)
    y <- rd(n)
    q <- qr(X); f <- lm.fit(X, y)
    w("case qr", paste0("n=", n), paste0("p=", p), paste0("kind=", kind))
    w("in x", num(X)); w("in y", num(y))
    w("out qr", hex(q$qr)); w("out qraux", hex(q$qraux)); w("out pivot", hex(q$pivot)); w("out rank", hex(q$rank))
    w("out Q", hex(qr.Q(q))); w("out R", hex(qr.R(q)))
    w("out coef", hex(f$coefficients)); w("out residuals", hex(f$residuals)); w("out effects", hex(f$effects)); w("out lmrank", hex(f$rank))
    w("end")
  }
}

# glm.fit
for (fam in c("binomial", "gaussian")) for (n in c(5, 8, 16, 17, 19, 33, 50, 64, 100, 131, 300, 1000)) for (p in c(1, 2, 4, 7)) for (variant in c("plain", "offset", "weights", "collinear")) {
  if (p >= n) next
  if (variant == "collinear" && p < 4) next
  if (n == 5 && fam == "binomial") next
  X <- matrix(rd(n * p), n, p); X[, 1] <- 1
  if (variant == "collinear") X[, p] <- round(X[, 2] - 2 * X[, 3], 3)
  eta <- as.vector(X %*% (rd(p, 2, 0.5)))
  y <- if (fam == "binomial") rbinom(n, 1, plogis(eta)) else round(eta + rnorm(n), 3)
  if (fam == "binomial" && (sum(y) < 2 || sum(y) > n - 2)) y[1:4] <- c(0, 1, 0, 1)
  off <- if (variant == "offset") rd(n, 2, 0.3) else rep(0, n)
  wt <- if (variant == "weights") sample(c(0, 1, 2, 0.5), n, replace = TRUE, prob = c(0.05, 0.6, 0.2, 0.15)) else rep(1, n)
  family <- if (fam == "binomial") binomial() else gaussian()
  f <- suppressWarnings(glm.fit(X, y, weights = wt, offset = off, family = family))
  w("case glm", paste0("family=", fam), paste0("n=", n), paste0("p=", p), paste0("variant=", variant), paste0("iter=", f$iter), paste0("converged=", as.integer(f$converged)), paste0("rank=", f$rank))
  w("in x", num(X)); w("in y", num(y)); w("in offset", num(off, 2)); w("in weights", num(wt, 1))
  w("out coef", hex(f$coefficients)); w("out eta", hex(f$linear.predictors)); w("out mu", hex(f$fitted.values)); w("out residuals", hex(f$residuals))
  w("out deviance", hex(f$deviance)); w("out weights", hex(f$weights))
  w("end")
}

# %*%, crossprod, solve
for (n in c(1, 2, 3, 4, 5, 6, 7, 9, 16, 33, 100, 1001)) for (p in c(1, 2, 3, 4, 7, 12)) {
  A <- matrix(rd(n * p), n, p); B <- matrix(rd(p * 3), p, 3); v <- rd(p); u <- rd(n); C <- matrix(rd(n * 2), n, 2)
  S <- round(matrix(rd(p * p), p, p) + diag(p) * 4, 3); R1 <- matrix(rd(p * 2), p, 2); r <- rd(p)
  w("case prod", paste0("n=", n), paste0("p=", p))
  w("in A", num(A)); w("in B", num(B)); w("in v", num(v)); w("in u", num(u)); w("in C", num(C)); w("in S", num(S)); w("in R1", num(R1)); w("in r", num(r))
  w("out AB", hex(A %*% B)); w("out Av", hex(A %*% v)); w("out uA", hex(t(u) %*% A)); w("out tAC", hex(t(A) %*% C)); w("out tAu", hex(t(A) %*% u))
  w("out crossAC", hex(crossprod(A, C))); w("out crossAu", hex(crossprod(A, u))); w("out crossuA", hex(crossprod(u, A)))
  w("out solveS", hex(solve(S))); w("out solveSR", hex(solve(S, R1))); w("out solveSr", hex(solve(S, r)))
  w("end")
}
close(con)
cat("lines:", length(readLines(out)), " bytes:", file.size(out), "\n")
