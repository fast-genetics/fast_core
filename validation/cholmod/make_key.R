# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_cholmod (crates/cholmod/tests/fixtures/*.txt): what Matrix 1.7-6
# (CHOLMOD 5.2.0, AMD 3.3.1) returns under R 4.5.2, in the image of SAIGE 1.5.3, with
#   OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell Rscript make_key.R <output directory> [scale]
#
# The matrices are synthetic: blocks of relatives as a sparse relationship matrix holds them,
# and a few other shapes. They are made from a small generator of integers that the test
# (crates/cholmod/tests/key.rs) repeats, by operations that are exact or a single rounding,
# so that a line holds only the parameters of its case and R's results. A double is written
# as its 64 bits in hexadecimal; a result of more than 8 numbers as "h:" and a hash of its
# bits (FULL=1 in the environment writes every number). Integers are hashed as doubles.
#
# Every case of solve.txt goes the way SAIGE's step 1 goes with a sparse relationship
# matrix: a dsTMatrix with uplo = "L" (what readMM returns), subset by an index, times a
# variance component, a term added to the diagonal, then solve(S, g, sparse = TRUE) and
# t(g) %*% of the result. (The order of a matrix is at least 2: R drops a subset of one row
# and one column to a number.) TIMING=1 writes timing.txt only (not kept in the repository).
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
scale <- if (length(args) >= 2) as.numeric(args[2]) else 1
full <- nzchar(Sys.getenv("FULL"))
suppressPackageStartupMessages(library(Matrix))
stopifnot(getRversion() == "4.5.2", packageVersion("Matrix") == "1.7.6")
stopifnot(Sys.getenv("OPENBLAS_NUM_THREADS") == "1", Sys.getenv("OPENBLAS_CORETYPE") == "Haswell")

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
NW <- 2e7
pw <- function(b, m, n) {      # b^(k-1) mod m, by doubling
  w <- numeric(n); w[1] <- 1; len <- 1
  f <- b
  while (len < n) {
    take <- min(len, n - len)
    fh <- f %/% 65536; fl <- f %% 65536            # the product in two halves, exact in doubles
    w[len + seq_len(take)] <- (((w[seq_len(take)] * fh) %% m) * 65536 + w[seq_len(take)] * fl) %% m
    len <- len + take
    # f^2 mod m without leaving 2^53: by halves of 16 bits
    hi <- f %/% 65536; lo <- f %% 65536
    f <- (((hi * f) %% m) * 65536 + lo * f) %% m
  }
  w
}
W1 <- pw(65599, M1, NW); W2 <- pw(65537, M2, NW)
hash <- function(x) {
  x <- as.double(x)
  x[is.nan(x)] <- 0; x[is.na(x)] <- 1
  b <- as.integer(writeBin(x, raw(), endian = "big"))
  ch <- b[c(TRUE, FALSE)] * 256 + b[c(FALSE, TRUE)]
  n <- length(ch)
  stopifnot(n <= NW)
  h1 <- sum((ch * W1[seq_len(n)]) %% M1) %% M1
  h2 <- sum(((ch + 1) * W2[seq_len(n)]) %% M2) %% M2
  sprintf("h:%08x%08x", as.integer(h1), as.integer(h2))
}
words <- function(x) if (length(x) == 0) "-" else if (full || length(x) <= 8) paste(bits(x), collapse = " ") else hash(x)
con <- list()
emit <- function(file, head, body) {
  if (is.null(con[[file]])) con[[file]] <<- file(file.path(out, paste0(file, ".txt")), "w")
  writeLines(paste(head, "|", paste(body, collapse = " ")), con[[file]])
}
quiet <- function(expr) withCallingHandlers(expr, warning = function(w) invokeRestart("muffleWarning"))
att <- function(expr) tryCatch(quiet(expr), error = function(e) structure(list(msg = gsub("[\n|]", " ", conditionMessage(e))), class = "err"))
is.err <- function(x) inherits(x, "err")
E <- function(x) paste("E", x$msg)

# ---- the matrices: triplets of the lower triangle, 0-based, rows >= columns
pairs_of_blocks <- function(sizes) {
  start <- cumsum(c(0, sizes))[seq_along(sizes)]
  I <- vector("list", length(sizes)); J <- I
  for (b in seq_along(sizes)) {
    s <- sizes[b]
    if (s > 1) {
      I[[b]] <- start[b] + rep(2:s, 1:(s - 1)) - 1
      J[[b]] <- start[b] + sequence(1:(s - 1)) - 1
    }
  }
  list(i = unlist(I), j = unlist(J))
}
gen <- function(kind, n, seed, dens, bmax) {
  i <- j <- x <- numeric(0)
  d <- rnd(seed + 2, n)
  dx <- 1 + (d %% 2001 - 1000) * 2^-16
  if (kind %in% c("fam", "hub", "dense", "negd")) {
    if (kind == "dense") sizes <- n else {
      w <- rnd(seed, n) %% bmax + 1
      cs <- cumsum(w)
      nb <- which(cs >= n)[1]
      sizes <- w[seq_len(nb)]
      sizes[nb] <- n - (cs[nb] - w[nb])
    }
    pr <- pairs_of_blocks(sizes)
    if (length(pr$i)) {
      u <- rnd(seed + 1, length(pr$i))
      keep <- (u %% 1000) < dens
      kin <- c(0.5, 0.25, 0.125)[(u %/% 1000) %% 3 + 1]
      xx <- kin + ((u %/% 3000) %% 2001 - 1000) * 2^-17
      i <- pr$i[keep]; j <- pr$j[keep]; x <- xx[keep]
    }
    if (kind == "hub" && n > 1) { i <- c(i, 1:(n - 1)); j <- c(j, rep(0, n - 1)); x <- c(x, rep(0.0625, n - 1)) }
    if (kind == "negd") dx[seq_len(n) %% 3 == 1] <- -dx[seq_len(n) %% 3 == 1]
  } else if (kind == "rand") {
    m <- (n * dens) %/% 1000
    a <- rnd(seed + 1, m) %% n; b <- rnd(seed + 5, m) %% n
    keep <- a != b
    i <- pmax(a, b)[keep]; j <- pmin(a, b)[keep]; x <- rep(0.125, sum(keep))
  } else if (kind == "grid") {
    k <- floor(sqrt(n)); v <- 0:(n - 1)
    e1 <- v[(v + 1) %% k != 0 & v + 1 < n]; e2 <- v[v + k < n]
    i <- c(e1 + 1, e2 + k); j <- c(e1, e2); x <- rep(-0.2, length(i))
    dx <- rep(1, n)
  } else if (kind == "twin") {
    v <- seq(0, n - 2, by = 2); if (n < 2) v <- numeric(0)
    i <- v + 1; j <- v; x <- rep(1, length(v)); dx <- rep(1, n)
  } else if (kind == "zerod") {
    dx[(d %/% 2001) %% 4 == 0] <- 0
  } else stop(kind)
  list(i = c(i, 0:(n - 1)), j = c(j, 0:(n - 1)), x = c(x, dx))
}
# the order of the samples: 0 as made, 1 a permutation, 2 a part in ascending order,
# 3 a part permuted, 4 descending
index <- function(ord, n, seed) {
  p <- order(rnd(seed + 3, n), seq_len(n))
  m <- n - n %/% 5
  switch(as.character(ord), "0" = seq_len(n), "1" = p, "2" = sort(p[seq_len(m)]), "3" = p[seq_len(m)], "4" = rev(seq_len(n)))
}
rhs <- function(kind, n, seed, nc) {
  g <- matrix(0, n, nc)
  for (c in seq_len(nc)) {
    r <- rnd(seed + 6 + c, n)
    if (kind >= 1000) g[, c] <- r / M - 0.5
    else if (kind == 0) g[r[1] %% n + 1, c] <- 1
    else if (kind > 0) {
      G <- ((r %% 1000) < kind) + (((r %/% 1000) %% 1000) < kind)
      if (sum(G) == 0) G[1] <- 1
      g[, c] <- G / sqrt(sum(G))
    }
  }
  g
}
cls <- function(x) paste0(class(x), if (.hasSlot(x, "uplo")) x@uplo else "")

# SAIGE's own lines (getSparseSigma, and the variance ratio's solve), on a matrix as readMM returns it
sigma <- function(grm, idx, tau1, tau2, W) {
  sparseGRM <- grm[idx, idx]
  sparseSigma <- sparseGRM * tau2
  diag(sparseSigma) <- diag(sparseSigma) + (1 / W) * tau1
  list(S = sparseSigma, cl = c(cls(grm), cls(sparseGRM), cls(sparseSigma)))
}
solve_case <- function(file, id, kind, n, seed, dens, bmax, ord, up, tau1, tau2, rk, nc, grm = NULL, extra = "") {
  if (is.null(grm)) {
    t <- gen(kind, n, seed, dens, bmax)
    grm <- new("dsTMatrix", uplo = "L", Dim = c(as.integer(n), as.integer(n)), i = as.integer(t$i), j = as.integer(t$j), x = t$x)
  }
  idx <- index(ord, n, seed)
  m <- length(idx)
  W <- (rnd(seed + 4, m) %% 1000 + 1) / 4000
  sg <- sigma(grm, idx, tau1, tau2, W)
  S <- sg$S
  if (up) S <- t(S)
  g <- rhs(rk, m, seed, nc)
  head <- sprintf("s id=%d kind=%s n=%d seed=%d dens=%d bmax=%d ord=%d up=%d tau1=%s tau2=%s rk=%d nc=%d%s", id, kind, n, seed, dens, bmax, ord, up, bits(tau1), bits(tau2), rk, nc, extra)
  body <- c(sg$cl, cls(S), words(S@p), words(S@i), words(S@x))
  trf <- att(Cholesky(S, perm = TRUE, LDL = TRUE, super = FALSE))
  if (is.err(trf)) return(emit(file, head, c(body, E(trf))))
  X <- att(solve(S, g, sparse = TRUE))
  if (is.err(X)) return(emit(file, head, c(body, E(X))))
  v <- t(g[, 1, drop = FALSE]) %*% X
  body <- c(body, cls(trf), words(trf@perm), words(trf@colcount), words(trf@p), words(trf@i), words(trf@x),
            cls(X), words(X@p), words(X@i), words(X@x), words(as.numeric(as.matrix(v))))
  emit(file, head, body)
}

P2 <- function(e) 2^e
if (!nzchar(Sys.getenv("TIMING"))) {
  # ---- solve.txt
  id <- 0
  one <- function(...) { id <<- id + 1; solve_case("solve", id, ...) }
  t1 <- 1; t2s <- c(0.371826171875, 0.1, 2.5, 1 / 3)
  for (n in c(2, 3, 4, 5, 6, 8, 11, 16, 20, 33, 50, 100, 300)) for (s in seq_len(4 * scale)) {
    one("fam", n, 100 * n + s, c(1000, 300, 100, 20)[s %% 4 + 1], 20, s %% 5, 0, t1, t2s[s %% 4 + 1], c(100, 5, 400, 1000, 0)[s %% 5 + 1], 1)
    one("fam", n, 100 * n + s + 50, c(1000, 600)[s %% 2 + 1], 20, (s + 2) %% 5, 1, t1, t2s[(s + 1) %% 4 + 1], c(100, 1000)[s %% 2 + 1], 1 + s %% 6)
  }
  for (n in c(1000, 3000, 10000)) for (s in seq_len(3 * scale)) {
    one("fam", n, 100 * n + s, c(1000, 300, 100, 20)[s %% 4 + 1], 20, s %% 5, 0, t1, t2s[s %% 4 + 1], c(100, 5, 400, 1000)[s %% 4 + 1], 1)
    one("fam", n, 100 * n + s + 50, c(1000, 600)[s %% 2 + 1], 20, (s + 2) %% 5, 1, t1, t2s[(s + 1) %% 4 + 1], 100, 1)
  }
  for (s in 1:4) one("fam", 50000, 77000 + s, c(1000, 300, 100, 20)[s], 20, c(1, 0, 3, 1)[s], 0, t1, t2s[s], c(100, 5, 400, 1000)[s], 1)
  one("fam", 50000, 77011, 1000, 20, 1, 1, t1, 0.371826171875, 100, 1)
  # families of other sizes, a diagonal matrix, dense ones, a sample related to all
  for (n in c(7, 40, 500, 4000)) for (bm in c(2, 5, 60)) one("fam", n, n + bm, 800, bm, 1, 0, t1, 0.25, 100, 1)
  for (n in c(2, 9, 100, 5000)) for (up in 0:1) one("fam", n, n + 7, 0, 20, 1, up, t1, 0.5, 100, 2)
  for (n in c(2, 3, 5, 10, 17, 30, 64, 101, 150, 240)) for (up in 0:1) one("dense", n, n + 9, 1000, 1, c(0, 1)[n %% 2 + 1], up, t1, 0.25, 1000, 1 + n %% 5)
  for (n in c(2, 10, 150, 300, 2000, 6000)) for (ord in c(0, 1, 4)) one("hub", n, n + 3, 300, 20, ord, 0, t1, 0.25, 100, 1)
  # other patterns: random pairs, a grid (the library tries METIS on some of these)
  for (n in c(10, 60, 300, 1500, 6000)) for (de in c(300, 1000, 3000)) one("rand", n, n + de, de, 1, 0, de %% 7 %% 2, t1, 0.25, 1000, 1)
  for (n in c(9, 100, 2500, 10000, 22500)) for (up in 0:1) one("grid", n, n, 0, 1, 0, up, t1, 1, 1000, 1)
  # variance components: none of one kind, small and large ones
  for (n in c(5, 60, 700)) for (k in 1:6) {
    tt <- list(c(1, 0), c(0, 1), c(P2(-30), 1), c(1, P2(-40)), c(1, P2(20)), c(3.7, 0.01))[[k]]
    one("fam", n, 9 * n + k, 600, 20, k %% 5, k %% 2, tt[1], tt[2], 100, 1)
  }
  # nearly singular, singular, indefinite, zeros on the diagonal
  for (n in c(2, 3, 8, 101, 1000)) for (k in 1:5) {
    tt <- list(c(P2(-30), 1), c(P2(-52), 1), c(0, 1), c(P2(-45), 0.371826171875), c(0, 0.3))[[k]]
    one("twin", n, n + k, 0, 1, k %% 2, k %% 2, tt[1], tt[2], 1000, 1)
  }
  for (n in c(2, 6, 40, 300, 3000)) for (s in 1:3) one("negd", n, 3 * n + s, c(1000, 300, 600)[s], 20, s %% 5, s %% 2, c(1, 0.01, 0)[s], 0.4, 100, 1)
  for (n in c(2, 4, 30, 500)) for (s in 1:3) one("zerod", n, 5 * n + s, 0, 1, 1, s %% 2, c(0, 0, 1)[s], c(1, 0.3, 1)[s], 100, 1)

  # ---- tsort.txt: triplets with duplicates to a CsparseMatrix
  id <- 0
  for (n in c(1, 2, 3, 7, 20, 100, 1000)) for (s in seq_len(4 * scale)) for (sym in 0:2) {
    id <- id + 1
    seed <- 31 * n + s
    nz <- c(0, 1, n, 3 * n, 10 * n)[(s + n) %% 5 + 1]
    a <- rnd(seed, nz) %% n; b <- rnd(seed + 1, nz) %% n
    r <- rnd(seed + 2, nz)
    x <- (r - 33554432) * 2^(r %% 40 - 50)
    if (s %% 4 == 0) x[r %% 5 == 0] <- 0
    i <- if (sym == 1) pmax(a, b) else if (sym == 2) pmin(a, b) else a
    j <- if (sym == 1) pmin(a, b) else if (sym == 2) pmax(a, b) else b
    d <- c(as.integer(n), as.integer(n))
    Tm <- if (sym == 0) new("dgTMatrix", Dim = d, i = as.integer(i), j = as.integer(j), x = x)
          else new("dsTMatrix", uplo = c("L", "U")[sym], Dim = d, i = as.integer(i), j = as.integer(j), x = x)
    C <- as(Tm, "CsparseMatrix")
    emit("tsort", sprintf("t id=%d n=%d seed=%d nz=%d sym=%d zero=%d", id, n, seed, nz, sym, as.integer(s %% 4 == 0)), c(cls(C), words(C@p), words(C@i), words(C@x)))
  }

  # ---- readmm.txt: the numbers of a MatrixMarket file as readMM reads them
  numtok <- function(seed, k) {
    r <- rnd(seed, 40)
    dg <- function(m, off) paste(r[off + seq_len(m)] %% 10, collapse = "")
    f <- k %% 12
    sgn <- c("", "-", "+")[r[40] %% 3 + 1]
    body <- switch(f + 1,
      dg(1 + r[1] %% 9, 1),
      paste0(dg(1 + r[1] %% 3, 1), ".", dg(1 + r[2] %% 17, 5)),
      paste0("0.", dg(1 + r[2] %% 25, 5)),
      paste0(dg(1, 1), ".", dg(15 + r[2] %% 3, 5), "e", c("-", "+", "")[r[3] %% 3 + 1], r[4] %% 30),
      paste0(dg(1, 1), ".", dg(1 + r[2] %% 20, 5), "E", c("-", "")[r[3] %% 2 + 1], r[4] %% 310),
      paste0(dg(1 + r[1] %% 30, 1)),
      paste0(".", dg(1 + r[2] %% 12, 5)),
      paste0(dg(1 + r[1] %% 5, 1), "."),
      paste0("0.", strrep("0", r[1] %% 30), dg(1 + r[2] %% 18, 5)),
      paste0(dg(1 + r[1] %% 20, 1), ".", dg(1 + r[2] %% 18, 21), "e-", 290 + r[4] %% 60),
      paste0(dg(1 + r[1] %% 4, 1), "e", 280 + r[4] %% 40),
      paste0("0.", dg(6, 5)))
    paste0(sgn, body)
  }
  toks <- c(vapply(seq_len(1200 * scale), function(k) numtok(1000 + k, k), ""),
            "0", "-0", "0.0", "1", "0.5", "0.25", "0.125", "1e0", "1e-0", "0e9999", "1e9999", "1e-9999", "4.9e-324", "2.4703282292062328e-324",
            "2.4703282292062327e-324", "1.7976931348623157e308", "1.7976931348623159e308", "2.2250738585072014e-308", "2.2250738585072011e-308",
            "0.1", "0.3", "9007199254740993", "9007199254740992.5", "18446744073709551615", "18446744073709551616", "18446744073709551617",
            "0.000001", "123456789012345678901234567890", "1.0000000000000002", "1.00000000000000011102230246251565404236316680908203125",
            "1.00000000000000011102230246251565404236316680908203126", "5e-1", "00012.5000")
  nt <- length(toks)
  f <- tempfile(fileext = ".mtx")
  writeLines(c("%%MatrixMarket matrix coordinate real general", "% numbers", sprintf("%d 1 %d", nt, nt), sprintf("%d 1 %s", seq_len(nt), toks)), f)
  A <- readMM(f)
  stopifnot(identical(A@i, 0:(nt - 1L)))
  for (k in seq_len(nt)) emit("readmm", sprintf("r t=%s", toks[k]), bits(A@x[k]))

  # ---- pipe.txt: a file through readMM and SAIGE's lines
  id <- 0
  for (n in c(2, 5, 12, 40, 200, 1500)) for (s in seq_len(5 * scale)) {
    id <- id + 1
    seed <- 17 * n + s
    t <- gen("fam", n, seed, c(1000, 400)[s %% 2 + 1], 20)
    k <- rnd(seed + 8, length(t$i))
    off <- t$i != t$j
    txt <- ifelse(off, paste0("0.", formatC(k %% 600000, width = 6, flag = "0", format = "d")),
                  paste0(c("1", "1.0", "0.9", "1.1")[k %% 4 + 1], formatC(k %% 997, width = 3, flag = "0", format = "d")))
    if (s %% 5 == 3 && sum(off) > 0) txt[which(off)[1]] <- "0"
    ii <- t$i; jj <- t$j
    if (s %% 5 == 2 && sum(off) > 0) {    # a few entries twice
      du <- which(off)[seq(1, sum(off), by = 3)]
      ii <- c(ii, ii[du]); jj <- c(jj, jj[du]); txt <- c(txt, txt[rev(du)])
    }
    o <- if (s %% 2 == 1) order(rnd(seed + 9, length(ii)), seq_along(ii)) else seq_along(ii)
    lines <- c("%%MatrixMarket matrix coordinate real symmetric", if (s %% 3 == 0) c("% written for a test", "%"), sprintf("%d %d %d", n, n, length(ii)),
               paste(ii[o] + 1, jj[o] + 1, txt[o]))
    f <- tempfile(fileext = ".mtx"); writeLines(lines, f)
    grm <- att(readMM(f))
    extra <- sprintf(" dup=%d shuf=%d cm=%d zero=%d", as.integer(s %% 5 == 2), s %% 2, as.integer(s %% 3 == 0), as.integer(s %% 5 == 3))
    solve_case("pipe", id, "fam", n, seed, c(1000, 400)[s %% 2 + 1], 20, s %% 5, 0, 1, 0.371826171875, 100, 1, grm = grm, extra = extra)
  }
  # what readMM and the classes refuse
  bad <- list(
    upper = c("%%MatrixMarket matrix coordinate real symmetric", "3 3 4", "1 1 1", "2 2 1", "3 3 1", "1 2 0.5"),
    range = c("%%MatrixMarket matrix coordinate real symmetric", "3 3 2", "1 1 1", "4 1 1"),
    zero = c("%%MatrixMarket matrix coordinate real symmetric", "3 3 2", "1 1 1", "2 0 1"),
    banner = c("%MatrixMarket matrix coordinate real symmetric", "1 1 1", "1 1 1"),
    array = c("%%MatrixMarket matrix array real general", "1 1", "1"),
    pattern = c("%%MatrixMarket matrix coordinate pattern symmetric", "1 1 1", "1 1"),
    skew = c("%%MatrixMarket matrix coordinate real skew-symmetric", "2 2 1", "2 1 1"),
    word = c("%%MatrixMarket matrix coordinate real symmetric", "1 1 1", "1 1 x"),
    notint = c("%%MatrixMarket matrix coordinate real symmetric", "1 1 1", "1.5 1 1"),
    general = c("%%MatrixMarket matrix coordinate real general", "2 2 2", "1 1 1", "2 2 1"),
    integer = c("%%MatrixMarket matrix coordinate integer symmetric", "2 2 2", "1 1 1", "2 2 3"),
    caps = c("%%MatrixMarket MATRIX Coordinate Real Symmetric", "2 2 2", "1 1 1", "2 2 3"),
    short = c("%%MatrixMarket matrix coordinate real symmetric", "2 2 3", "1 1 1", "2 2 3"),
    long = c("%%MatrixMarket matrix coordinate real symmetric", "2 2 1", "1 1 1", "2 2 3"),
    oneline = c("%%MatrixMarket matrix coordinate real symmetric", "2 2 2 1 1 1", "2 2", "3"),
    rect = c("%%MatrixMarket matrix coordinate real symmetric", "2 3 1", "1 1 1"))
  for (nm in names(bad)) {
    f <- tempfile(fileext = ".mtx"); writeLines(bad[[nm]], f)
    A <- att(readMM(f))
    emit("readmm_bad", sprintf("b name=%s text=%s", nm, paste(bad[[nm]], collapse = "\\n") |> gsub(pattern = " ", replacement = "_")),
         if (is.err(A)) E(A) else c(cls(A), words(A@i), words(A@j), if (.hasSlot(A, "x")) words(A@x) else "nox"))
  }
} else {
  # ---- timing.txt
  for (n in c(50000, 200000, 800000)) for (dens in c(300, 1000)) {
    seed <- 77000 + dens
    t <- gen("fam", n, seed, dens, 20)
    grm <- new("dsTMatrix", uplo = "L", Dim = c(as.integer(n), as.integer(n)), i = as.integer(t$i), j = as.integer(t$j), x = t$x)
    idx <- index(1, n, seed)
    W <- (rnd(seed + 4, n) %% 1000 + 1) / 4000
    S <- sigma(grm, idx, 1, 0.371826171875, W)$S
    g <- rhs(100, n, seed, 1)
    tm <- function(f, reps) { tt <- numeric(reps); for (r in seq_len(reps)) tt[r] <- system.time(f())[["elapsed"]]; min(tt) }
    S2 <- S; S2@factors <- list()
    t_first <- system.time(X <- solve(S2, g, sparse = TRUE))[["elapsed"]]     # as SAIGE's first marker: analysis, factorisation, solve
    t_chol <- tm(function() { S3 <- S; S3@factors <- list(); Cholesky(S3, perm = TRUE, LDL = TRUE, super = FALSE) }, 3)
    trf <- Cholesky(S, perm = TRUE, LDL = TRUE, super = FALSE)
    t_solve_cached <- tm(function() solve(S2, g, sparse = TRUE), 10)          # the later markers: the factor is kept in the matrix
    t_trf_solve <- tm(function() solve(trf, as(g, "CsparseMatrix")), 10)
    t_prod <- tm(function() t(g) %*% X, 10)
    gd <- rhs(1000, n, seed, 1)
    t_dense <- tm(function() solve(S2, gd, sparse = TRUE), 10)
    emit("timing", sprintf("n=%d dens=%d nnz=%d lnz=%d cached=%d", n, dens, length(S@x), length(trf@x), length(S2@factors)),
         sprintf("first_solve_s=%.4f cholesky_s=%.4f solve_again_s=%.5f trf_solve_s=%.5f product_s=%.5f solve_dense_rhs_s=%.5f", t_first, t_chol, t_solve_cached, t_trf_solve, t_prod, t_dense))
  }
}
for (f in con) close(f)
