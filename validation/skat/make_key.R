# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_skat::v225 and of the routines of R under it
# (crates/skat/tests/fixtures/*.txt): what SKAT 2.2.5 returns under R 4.5.2 with OpenBLAS
# 0.3.34 on glibc 2.31, in the image of SAIGE 1.5.3, with
#   OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell Rscript make_key.R <output directory> [scale] [thin]
#
# The inputs are synthetic. They are made from a small generator of integers that the test
# (crates/skat/tests/common/mod.rs) repeats, by operations that are exact or a single rounding, so
# that a line holds only the parameters of its case and R's results. A double is written as
# its 64 bits in hexadecimal, NA and NaN by name; a result of more than 8 numbers as "h:" and
# a hash of its bits (FULL=1 in the environment writes every number).
# The files kept in the repository are every third line of each (scale 1, thin 3); the test
# reads a whole key from the directory FAST_SKAT_KEY names. integrate.txt is kept in
# crates/rstats/tests/fixtures, eigen.txt and chol.txt in crates/r_openblas/tests/fixtures and,
# as v0334_r_eigen.txt and v0334_r_chol.txt, in crates/openblas/tests/fixtures: each beside the
# test of the crate that holds the routine.
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
scale <- if (length(args) >= 2) as.numeric(args[2]) else 1
thin <- if (length(args) >= 3) as.numeric(args[3]) else 1     # write every thin-th line of a file only
full <- nzchar(Sys.getenv("FULL"))
stopifnot(getRversion() == "4.5.2", packageVersion("SKAT") == "2.2.5")
stopifnot(Sys.getenv("OPENBLAS_NUM_THREADS") == "1", Sys.getenv("OPENBLAS_CORETYPE") == "Haswell")
suppressPackageStartupMessages(library(SKAT))

# ---- the generator: integers in [0, M) from a seed and the index, exact in doubles
M <- 67108859
rnd <- function(seed, n) {
  i <- seq_len(n)
  v <- (i * 7919 + seed * 104729) %% M
  w <- (v * v + 12345) %% M
  (w * 48271 + i) %% M
}

# ---- writing
bits1 <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
bits <- function(x) { x <- as.double(x); ifelse(is.na(x), ifelse(is.nan(x), "NaN", "NA"), bits1(x)) }
M1 <- 2147483647; M2 <- 2147483629
pw <- function(b, m, n) { w <- numeric(n); s <- 1; for (i in seq_len(n)) { w[i] <- s; s <- (s * b) %% m }; w }
W1 <- pw(65599, M1, 400000); W2 <- pw(65537, M2, 400000)
hash <- function(x) {
  x <- as.double(x)
  x[is.nan(x)] <- 0; x[is.na(x)] <- 1          # where a NaN or NA stands, the test hashes the same
  b <- as.integer(writeBin(x, raw(), endian = "big"))
  ch <- b[c(TRUE, FALSE)] * 256 + b[c(FALSE, TRUE)]
  n <- length(ch)
  h1 <- sum((ch * W1[seq_len(n)]) %% M1) %% M1
  h2 <- sum(((ch + 1) * W2[seq_len(n)]) %% M2) %% M2
  sprintf("h:%08x%08x", as.integer(h1), as.integer(h2))
}
words <- function(x) if (length(x) == 0) "-" else if (full || length(x) <= 8) paste(bits(x), collapse = " ") else hash(x)
con <- list(); cnt <- list()
emit <- function(file, head, body) {
  if (is.null(con[[file]])) { con[[file]] <<- file(file.path(out, paste0(file, ".txt")), "w"); cnt[[file]] <<- 0 }
  cnt[[file]] <<- cnt[[file]] + 1
  if (file == "grid" || cnt[[file]] %% thin == 0) writeLines(paste(head, "|", paste(body, collapse = " ")), con[[file]])
}
quiet <- function(expr) withCallingHandlers(expr, warning = function(w) invokeRestart("muffleWarning"))
# a value, or "E" and the message of the error
att <- function(expr) tryCatch(quiet(expr), error = function(e) structure(list(msg = gsub("[\n|]", " ", conditionMessage(e))), class = "err"))
is.err <- function(x) inherits(x, "err")
E <- function(x) paste("E", x$msg)

# ---- matrices
make_phi <- function(kind, p, seed) {
  if (kind %in% c("gram", "lowrank", "negdef", "indef")) {
    m <- if (kind == "lowrank") max(1, p %/% 3) else p + 5
    A <- matrix(rnd(seed, m * p) %% 7 - 3, m, p)
    Phi <- crossprod(A) / m
    if (kind == "negdef") Phi <- -Phi
    if (kind == "indef") Phi <- Phi - 2 * diag(1, p)
  } else if (kind == "rare") {
    n <- 200; G <- matrix(0, n, p); w <- rnd(seed, 3 * p)
    for (j in seq_len(p)) {
      r1 <- w[3 * j - 2] %% 12 + 1; r2 <- w[3 * j - 1] %% n + 1; k <- w[3 * j] %% 3
      G[r1, j] <- G[r1, j] + 1
      if (k == 1) G[r2, j] <- G[r2, j] + 1
      if (k == 2) G[r1, j] <- G[r1, j] + 1
    }
    cs <- colSums(G)
    Phi <- (n * crossprod(G) - outer(cs, cs)) / n
    wt <- 1 / (1 + (seq_len(p) - 1) %% 7)
    Phi <- Phi * outer(wt, wt)
  } else if (kind == "dup") {
    Phi <- matrix((rnd(seed, 1) %% 5 + 1) / 4, p, p)
  } else if (kind == "rank1") {
    v <- rnd(seed, p) %% 5 - 2
    Phi <- outer(v, v) / 8
  } else if (kind == "diag") {
    Phi <- diag(rnd(seed, p) %% 4, nrow = p) / 2
  } else if (kind == "zero") {
    Phi <- matrix(0, p, p)
  } else if (kind == "unif") {
    u <- matrix(rnd(seed, p * p) / M - 0.5, p, p)
    Phi <- u; Phi[upper.tri(Phi)] <- t(u)[upper.tri(u)]
  } else if (kind == "graded") {
    u <- matrix(rnd(seed, p * p) / M - 0.5, p, p)
    Phi <- u; Phi[upper.tri(Phi)] <- t(u)[upper.tri(u)]
    Phi <- Phi * 2^-(outer(seq_len(p), seq_len(p), "+") %% 60)
  } else if (kind == "ident1") {
    Phi <- diag(1, p) + 1
  } else if (kind == "cluster") {
    u <- matrix(rnd(seed, p * p) / M - 0.5, p, p)
    Phi <- u; Phi[upper.tri(Phi)] <- t(u)[upper.tri(u)]
    Phi <- diag(seq_len(p) %% 3, nrow = p) + Phi * 2^-33
  } else stop(kind)
  Phi
}
make_score <- function(Phi, seed, sc, same) {
  p <- ncol(Phi)
  z <- (rnd(seed + 17, p) / M - 0.5) * 2 * sc
  if (same) z <- abs(z)
  z * sqrt(abs(diag(Phi)))
}
GRID <- SKAT:::SKAT_Check_Method(method = "optimal.adj", r.corr = 0)$r.corr
rcorr <- function(k) switch(k, saige = GRID, zero = 0, half = 0.5, one = 1, two = c(0, 1), three = c(0, 0.5, 1), quarter = 0.25)
emit("grid", "grid", bits(GRID))

# ---- Met_SKAT_Get_Pvalue and its stages
met_out <- function(re) {
  if (is.err(re)) return(E(re))
  if (!is.null(re$param$rho)) return(c("O", bits(c(re$p.value, re$param$p.val.each, re$param$q.val.each, re$param$rho, re$param$minp, length(re$param$rho_est), re$param$rho_est))))
  if (!is.null(re$param$liu_pval)) return(c("S", bits(c(re$p.value, re$param$liu_pval, re$param$Is_Converged, re$Q, !is.null(re$pval.zero.msg)))))
  if (!is.null(re$param$l)) return(c("L", bits(c(re$p.value, re$param$l, re$param$d, re$param$muQ, re$param$muX, re$param$sigmaQ, re$param$sigmaX))))
  c("Z", bits(re$p.value))
}
stages <- function(head, Score, Phi, r.corr, method) {
  r.all <- r.corr; r.all[r.all >= 0.999] <- 0.999
  Q.all <- rbind(SKAT:::SKAT_META_Optimal_Get_Q(Score, r.all)$Q.r)
  Phi2 <- Phi / 2; p.m <- ncol(Phi)
  lambda.all <- list(); body <- character(0); ok <- TRUE
  for (i in seq_along(r.all)) {
    R.M <- diag(rep(1 - r.all[i], p.m)) + matrix(rep(r.all[i], p.m * p.m), ncol = p.m)
    L <- quiet(chol(R.M, pivot = TRUE))
    lam <- att(SKAT:::Get_Lambda(L %*% (Phi2 %*% t(L))))
    if (is.err(lam)) { body <- c(body, E(lam)); ok <- FALSE; break }
    lambda.all[[i]] <- lam
    body <- c(body, length(lam), words(lam), ";")
  }
  emit("stage_lambda", head, body)
  if (!ok) return(invisible())
  pm <- att(SKAT:::SKAT_META_Optimal_Param(Phi2, r.all))
  emit("stage_param", head, if (is.err(pm)) E(pm) else c(bits(c(pm$MuQ, pm$VarQ, pm$KerQ, pm$VarRemain, pm$Df, pm$tau)), length(pm$lambda), words(pm$lambda)))
  if (is.err(pm)) return(invisible())
  ea <- att(SKAT:::SKAT_Optimal_Each_Q(pm, Q.all, r.all, lambda.all, method = method))
  emit("stage_each", head, if (is.err(ea)) E(ea) else bits(c(ea$pmin, ea$pval[1, ], ea$pmin.q[1, ])))
  if (is.err(ea)) return(invisible())
  for (which in c("Davies", "Liu")) {
    f <- get(paste0("SKAT_Optimal_Integrate_Func_", which), envir = asNamespace("SKAT"))
    re <- att(integrate(f, lower = 0, upper = 40, subdivisions = if (which == "Davies") 1000 else 2000, pmin.q = ea$pmin.q[1, ], param.m = pm, r.all = r.all, abs.tol = 10^-25))
    emit(paste0("stage_int", tolower(which)), head, if (is.err(re)) E(re) else bits(c(re$value, re$abs.error, re$subdivisions)))
  }
}
sizes <- c(1:13, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 63, 64, 65, 66, 80, 100, 128, 129, 150, 200, 256, 300)
seed <- 1000
case <- function(kind, p, e = 0, sc = 1, same = FALSE, flag = "none", rc = "saige", method = "optimal.adj", st = TRUE) {
  seed <<- seed + 1
  Phi <- make_phi(kind, p, seed) * 2^e
  if (flag == "phinan") Phi[1, 1] <- NaN
  if (flag == "phiinf") Phi[p, 1] <- Inf
  Score <- make_score(Phi, seed, sc, same)
  if (flag == "scorenan") Score[1] <- NaN
  if (flag == "scoreinf") Score[p] <- Inf
  r.corr <- rcorr(rc)
  head <- sprintf("met kind=%s p=%d seed=%d e=%d sc=%s same=%d flag=%s rc=%s method=%s", kind, p, seed, e, format(sc), as.integer(same), flag, rc, method)
  emit("met", head, met_out(att(SKAT:::Met_SKAT_Get_Pvalue(Score, Phi, r.corr, method = method, Score.Resampling = NULL))))
  # (the package's diag(rep(1 - r, p)) is not a 1 x 1 matrix for p = 1, which it never reaches)
  if (st && p > 1 && length(r.corr) > 1 && all(is.finite(Phi)) && all(is.finite(Score)) && sum(abs(Phi)) != 0) att(stages(head, Score, Phi, r.corr, method))
}
scs <- c(0.3, 1, 3, 10, 40, 200)
k <- 0
for (p in sizes) {
  reps <- if (p <= 13) 6 else if (p <= 66) 3 else 1
  for (rep in seq_len(ceiling(reps * scale))) for (kind in c("gram", "rare", "lowrank")) {
    k <- k + 1
    case(kind, p, sc = scs[k %% 6 + 1], same = k %% 4 == 0)
  }
}
for (p in c(1:12, 20, 33, 64, 65, 100)) {
  for (kind in c("dup", "rank1", "diag", "zero", "negdef", "indef")) { k <- k + 1; case(kind, p, sc = scs[k %% 6 + 1]) }
  for (e in c(-600, -300, 300)) { k <- k + 1; case("gram", p, e = e, sc = scs[k %% 6 + 1]); case("rare", p, e = e, sc = scs[k %% 5 + 1]) }
  for (flag in c("phinan", "phiinf", "scorenan", "scoreinf")) { k <- k + 1; case(if (k %% 2) "gram" else "rare", p, flag = flag) }
  for (rc in c("zero", "half", "one", "two", "three", "quarter")) { k <- k + 1; case(if (k %% 2) "gram" else "rare", p, sc = scs[k %% 6 + 1], rc = rc) }
  for (method in c("davies", "liu", "liu.mod", "optimal", "optimal.mod")) { k <- k + 1; case(if (k %% 2) "gram" else "rare", p, sc = scs[k %% 4 + 1], method = method) }
}
# many small genes, as a set test meets them
for (i in seq_len(ceiling(400 * scale))) { k <- k + 1; case(c("rare", "gram", "rare", "lowrank", "rare")[k %% 5 + 1], c(2:9, 11, 14, 18, 25)[i %% 12 + 1], sc = c(scs, 1.5, 2, 4, 6)[k %% 10 + 1], same = k %% 3 == 0, st = i %% 4 == 0) }

# ---- eigen(symmetric = TRUE, only.values = TRUE)
for (n in c(1:40, 47, 48, 49, 63, 64, 65, 96, 97, 128, 129, 130, 160, 200, 255, 256, 257, 300)) {
  for (kind in c("unif", "gram", "rare", "lowrank", "graded", "ident1", "cluster", "diag", "zero")) for (e in if (kind == "unif") c(0, -600, 600, -1000) else 0) {
    if (n > 64 && kind %in% c("ident1", "diag", "zero")) next
    seed <- seed + 1
    S <- make_phi(kind, n, seed) * 2^e
    v <- att(eigen(S, symmetric = TRUE, only.values = TRUE)$values)
    emit("eigen", sprintf("eigen kind=%s p=%d seed=%d e=%d", kind, n, seed, e), if (is.err(v)) E(v) else words(v))
  }
}
# ---- chol(pivot = TRUE)
for (n in c(1:20, 31, 32, 33, 63, 64, 65, 66, 100, 127, 128, 129, 130, 192, 193, 200, 257, 300)) {
  for (i in seq_along(GRID)) {
    r <- min(GRID[i], 0.999)
    R.M <- diag(1 - r, nrow = n) + matrix(rep(r, n * n), ncol = n)
    L <- quiet(chol(R.M, pivot = TRUE))
    emit("chol", sprintf("chol kind=rm p=%d seed=%d e=0", n, i), c(words(L), words(attr(L, "pivot")), attr(L, "rank")))
  }
  for (kind in c("gram", "lowrank", "rare", "rank1", "negdef", "zero")) {
    seed <- seed + 1
    L <- quiet(chol(make_phi(kind, n, seed), pivot = TRUE))
    emit("chol", sprintf("chol kind=%s p=%d seed=%d e=0", kind, n, seed), c(words(L), words(attr(L, "pivot")), attr(L, "rank")))
  }
}
# ---- the eigenvalues of chi-squared mixtures
lamgen <- function(kind, r, seed) {
  u <- rnd(seed, r) / M; i <- seq_len(r)
  switch(kind + 1, u, u * u, 2^-((i - 1) %% 900), u - 0.3, c(1000, u[-1]), rep(1, r), u * 2^-300, u * ((i %% 3) - 1), u * u / i, u * 2^300)
}
fs <- c(0.01, 0.5, 1, 1.5, 2, 3, 5, 10, 20, 50, 100, 1000, -1, 0)
for (r in c(1, 2, 3, 4, 5, 7, 10, 20, 30, 60, 100, 300)) for (kind in 0:9) for (j in seq_len(ceiling(6 * scale))) {
  seed <- seed + 1
  lam <- lamgen(kind, r, seed)
  s <- sum(lam); f <- fs[(seed + j) %% length(fs) + 1]
  q <- if (s > 0) f * s else f
  head <- sprintf("r=%d kind=%d seed=%d f=%s", r, kind, seed, format(f))
  for (acc in c(10^-6, 1e-4, 1e-9)[if (j %% 3 == 0) 1:3 else 1]) {
    d <- att(SKAT:::SKAT_davies(q, lam, acc = acc))
    emit("davies", sprintf("davies %s acc=%s", head, bits(acc)), if (is.err(d)) E(d) else c(d$ifault, bits(c(d$Qq, d$trace))))
  }
  pl <- att({ pr <- SKAT:::Get_Liu_Params_Mod_Lambda(lam); c(pr$l, pr$d, pr$muQ, pr$muX, pr$sigmaQ, pr$sigmaX, SKAT:::Get_Liu_PVal.MOD.Lambda(q, lam)) })
  emit("liu", paste("liu", head), if (is.err(pl)) E(pl) else bits(pl))
  g <- att(SKAT:::Get_PValue.Lambda(lam, q))
  emit("pvlambda", paste("pvlambda", head), if (is.err(g)) E(g) else c(bits(c(g$p.value, g$p.val.liu, g$is_converge)), if (is.null(g$pval.zero.msg)) "-" else gsub(" ", "_", g$pval.zero.msg)))
}
# ---- qfc itself, with the arguments SKAT_davies fixes
for (i in seq_len(ceiling(500 * scale))) {
  seed <- seed + 1
  w <- rnd(seed, 8)
  r <- c(1, 2, 3, 5, 8, 20)[w[1] %% 6 + 1]
  lam <- lamgen(c(0, 1, 3, 5, 7)[w[2] %% 5 + 1], r, seed)
  nc <- if (w[3] %% 3 == 0) rnd(seed + 5, r) / M * 3 else rep(0, r)
  df <- as.integer(1 + rnd(seed + 9, r) %% 3)
  if (w[4] %% 40 == 0) df[1] <- -1L
  if (w[4] %% 40 == 1) nc[1] <- -1
  if (w[4] %% 40 == 2) lam <- rep(0, r)
  sigma <- c(0, 0, 0.5, 2)[w[5] %% 4 + 1]
  lim <- c(10000L, 10000L, 200L, 30L, 5L)[w[6] %% 5 + 1]
  acc <- c(1e-4, 1e-6, 1e-10, 1e-13, 0.05)[w[7] %% 5 + 1]
  f <- fs[w[8] %% length(fs) + 1]
  q <- f * (sum(lam * df) + sum(lam * nc))
  o <- .C("qfc", lambdas = as.double(lam), noncentral = as.double(nc), df = df, r = as.integer(r), sigma = as.double(sigma), q = as.double(q), lim = lim, acc = as.double(acc), trace = as.double(rep(0, 7)), ifault = 0L, res = as.double(0), PACKAGE = "SKAT")
  emit("qfc", sprintf("qfc seed=%d", seed), c(o$ifault, bits(c(o$res, o$trace))))
}
# ---- integrate() on integrands of exact arithmetic
funs <- list(
  function(x) 1 / (1 + x * x), function(x) x * (1 - x), function(x) sqrt(abs(x)), function(x) 1 / sqrt(abs(x)), function(x) abs(x - 1 / 3),
  function(x) 1 / ((x - 0.3) * (x - 0.3) + 1e-4), function(x) (x > 0.4321) + 0, function(x) 1 / x, function(x) ((((x - 2) * x + 3) * x - 1) * x + 0.5) * x,
  function(x) x - floor(x), function(x) 1 / ((1 + x) * (1 + x)), function(x) ifelse(x > 0.7, NaN, x), function(x) 1 / (1 + x * x * x * x), function(x) sqrt(abs(x)) / (1 + x * x),
  function(x) 1 / (1e-12 + x * x), function(x) x * 0, function(x) 1 / sqrt(abs(x * (1 - x))), function(x) rep(1, length(x)))
lims <- list(c(0, 1), c(0, 40), c(-1, 2), c(1, 0), c(0.25, 0.25), c(0, Inf), c(-Inf, 0), c(-Inf, Inf), c(1, Inf), c(1e-3, 30.5), c(-Inf, -2), c(2, 1e6), c(NaN, 1))
for (fi in seq_along(funs)) for (li in seq_along(lims)) for (v in 1:5) {
  sub <- c(100L, 1000L, 1L, 3L, 20L)[v]; rel <- c(.Machine$double.eps^0.25, 1e-10, .Machine$double.eps^0.25, 1e-6, 1e-13)[v]
  abs.tol <- c(rel, 10^-25, rel, 0, 1e-300)[v]; stop.on.error <- v != 4
  if (v == 5 && fi %% 3 == 0) { rel <- 0; abs.tol <- 0 }
  re <- att(integrate(funs[[fi]], lims[[li]][1], lims[[li]][2], subdivisions = sub, rel.tol = rel, abs.tol = abs.tol, stop.on.error = stop.on.error))
  emit("integrate", sprintf("integrate f=%d lo=%s hi=%s sub=%d rel=%s abs=%s stop=%d", fi, bits(lims[[li]][1]), bits(lims[[li]][2]), sub, bits(rel), bits(abs.tol), as.integer(stop.on.error)),
       if (is.err(re)) E(re) else c(re$subdivisions, wk <- match(re$message, c("OK", "maximum number of subdivisions reached", "roundoff error was detected", "extremely bad integrand behaviour", "roundoff error is detected in the extrapolation table", "the integral is probably divergent", "the input is invalid")) - 1, bits(c(re$value, re$abs.error))))
}
for (f in con) close(f)
cat(sprintf("%s: %d lines\n", names(con), sapply(names(con), function(n) length(readLines(file.path(out, paste0(n, ".txt")))))), sep = "")
