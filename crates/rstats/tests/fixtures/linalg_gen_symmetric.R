# The answer key of fast_rstats::linalg::is_symmetric and all_equal_numeric (R 4.3.3).
#   Rscript linalg_gen_symmetric.R > linalg_symmetric.tsv
# A line: "sym", n, the n * n elements by columns as hexadecimal bits, and isSymmetric(x) as 0 or 1;
# or "eq", the tolerance, the length, target and current, and isTRUE(all.equal(target, current, tolerance)).
bits <- function(x) paste(vapply(x, function(v) paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""), ""), collapse = " ")
set.seed(4334)
eps <- .Machine$double.eps
sym <- function(x) cat("sym", nrow(x), bits(as.vector(x)), as.integer(isSymmetric(x)), sep = "\t", "\n")
eq <- function(t, c, tol) cat("eq", bits(tol), length(t), bits(t), bits(c), as.integer(isTRUE(all.equal(t, c, tolerance = tol))), sep = "\t", "\n")
for (n in c(1, 2, 3, 4, 5, 8, 13, 30)) for (rep in 1:14) {
  a <- matrix(rnorm(n * n) * 10^sample(-3:3, 1), n, n); s <- (a + t(a)) / 2
  sym(s)
  for (rel in c(1e-17, 2e-15, 1e-14, 2.2e-14, 2.3e-14, 5e-14, 1.7e-13, 1.8e-13, 3e-13, 1e-9)) {
    b <- s; i <- sample(n, 1); j <- sample(n, 1); b[i, j] <- b[i, j] * (1 + rel) + (rep %% 3 == 0) * rel
    sym(b)
  }
  b <- s; b[lower.tri(b)] <- b[lower.tri(b)] * (1 + 1e-14 * runif(sum(lower.tri(b)))); sym(b)
  b <- s; b[lower.tri(b)] <- b[lower.tri(b)] * (1 + 4e-14 * runif(sum(lower.tri(b)))); sym(b)
  b <- s; b[sample(n * n, 1)] <- NA; sym(b)
  b <- s; i <- sample(n, 1); j <- sample(n, 1); b[i, j] <- NaN; b[j, i] <- NA; sym(b)
  b <- s; i <- sample(n, 1); j <- sample(n, 1); b[i, j] <- Inf; b[j, i] <- Inf; sym(b)
  b <- s; b[sample(n, 1), sample(n, 1)] <- -Inf; sym(b)
  b <- s * 1e-20; if (n > 1) b[1, 2] <- b[1, 2] + 1e-30; sym(b)
  b <- s * 0; if (n > 1) b[n, 1] <- 1e-14; sym(b)
}
sym(matrix(NaN, 3, 3)); sym(matrix(NA_real_, 2, 2)); sym(matrix(0, 4, 4)); sym(matrix(c(1, 2, 2 + 4e-16, 1), 2, 2))
for (rep in 1:400) {
  n <- sample(c(1, 2, 3, 7, 20), 1); t <- rnorm(n) * 10^sample(-20:3, 1); tol <- sample(c(1.5e-8, 100 * eps, 800 * eps, 1e-3, 0), 1)
  c <- t * (1 + tol * runif(n, -2.5, 2.5) * (runif(n) < 0.7))
  if (rep %% 9 == 0) { k <- sample(n, 1); t[k] <- NA; c[k] <- if (rep %% 2) NaN else 5 }
  if (rep %% 13 == 0) { k <- sample(n, 1); t[k] <- Inf; c[k] <- if (rep %% 2) Inf else 1 }
  if (rep %% 17 == 0) { t[] <- 0; c[] <- sample(c(0, 1e-9, 1e-7), n, TRUE) }
  eq(t, c, tol)
}
