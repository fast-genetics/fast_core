# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_cholmod::matrix176::read_mm_scan (crates/cholmod/tests/fixtures/
# readmm_scan.txt): what Matrix 1.7-6's readMM() returns under R 4.5.2, in the image of SAIGE
# 1.5.3, for files of a coordinate matrix that are whole, cut short, longer than they say, or
# hold NA, NaN, Inf, comments and other words where numbers belong; and the warnings it gives
# on the way. Run with
#   Rscript make_key_scan.R <output directory>
#
# A line is "s" (a file written in the line) or "g" (a file of the generator below, cut to its
# first `cut` bytes, -1 for all of it, then `extra` appended); after the bar: "W", the number of
# warnings and each warning (spaces as "_"), then the class of the result ("dsTMatrixL" or
# "dgTMatrix"; for a pattern file "nsTMatrixL" or "ngTMatrix" and no values), the rows, the columns and the values (64 bits in hexadecimal, NA and NaN with
# their own bits; more than 8 numbers as "h:" and a hash, and the last value again after
# "last"), or "E" and R's message where readMM stops. In the text of a file a space is "_", a
# line feed "\n", a carriage return "\r" and a tab "\t".
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
suppressPackageStartupMessages(library(Matrix))
stopifnot(getRversion() == "4.5.2", packageVersion("Matrix") == "1.7.6")

M <- 67108859
rnd <- function(seed, n) {
  i <- seq_len(n)
  v <- (i * 7919 + seed * 104729) %% M
  w <- (v * v + 12345) %% M
  (w * 48271 + i) %% M
}
M1 <- 2147483647; M2 <- 2147483629
pw <- function(b, m, n) { w <- numeric(n); w[1] <- 1; for (k in seq_len(n - 1)) w[k + 1] <- (w[k] * b) %% m; w }
W1 <- pw(65599, M1, 40000); W2 <- pw(65537, M2, 40000)
hash <- function(x) {
  x <- as.double(x)
  x[is.nan(x)] <- 0; x[is.na(x)] <- 1
  b <- as.integer(writeBin(x, raw(), endian = "big"))
  ch <- b[c(TRUE, FALSE)] * 256 + b[c(FALSE, TRUE)]
  n <- length(ch)
  stopifnot(n <= length(W1))
  h1 <- sum((ch * W1[seq_len(n)]) %% M1) %% M1
  h2 <- sum(((ch + 1) * W2[seq_len(n)]) %% M2) %% M2
  sprintf("h:%08x%08x", as.integer(h1), as.integer(h2))
}
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
words <- function(x) if (length(x) == 0) "-" else if (length(x) <= 8) paste(bits(x), collapse = " ") else hash(x)
esc <- function(t) { t <- gsub("\t", "\\t", gsub("\r", "\\r", gsub("\n", "\\n", t, fixed = TRUE), fixed = TRUE), fixed = TRUE); gsub(" ", "_", t, fixed = TRUE) }

con <- file(file.path(out, "readmm_scan.txt"), "w")
f <- tempfile(fileext = ".mtx")
one <- function(head, text) {
  stopifnot(!grepl("[_|]", text))
  writeBin(charToRaw(text), f)
  w <- character()
  r <- withCallingHandlers(tryCatch(readMM(f), error = function(e) structure(list(msg = gsub("[\n|]", " ", conditionMessage(e))), class = "err")),
                           warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  body <- c("W", length(w), gsub(" ", "_", w, fixed = TRUE))
  body <- c(body, if (inherits(r, "err")) c("E", r$msg) else {
    c(paste0(class(r), if (.hasSlot(r, "uplo")) r@uplo), words(r@i), words(r@j),
      if (.hasSlot(r, "x")) c(words(r@x), if (length(r@x) > 8) c("last", bits(r@x[length(r@x)]))) else "nox")
  })
  writeLines(paste(head, "|", paste(body, collapse = " ")), con)
}

# ---- the generator: a lower triangle, each sample with relatives among the three before it
gtext <- function(n, seed, sym) {
  r <- rnd(seed, 3 * n)
  e <- character()
  for (a in seq_len(n)) {
    for (d in 3:1) if (a - d >= 1 && r[3 * (a - 1) + d] %% 3 == 0) e <- c(e, sprintf("%d %d 0.%06d", a, a - d, r[3 * (a - 1) + d] %% 1000000))
    e <- c(e, sprintf("%d %d 1.%03d", a, a, r[3 * (a - 1) + 1] %% 1000))
  }
  paste0("%%MatrixMarket matrix coordinate real ", if (sym) "symmetric" else "general", "\n", n, " ", n, " ", length(e), "\n", paste0(e, "\n", collapse = ""))
}
id <- 0
g <- function(n, seed, sym, cut, extra = "") {
  t <- gtext(n, seed, sym)
  t2 <- paste0(if (cut >= 0) substr(t, 1, cut) else t, extra)
  id <<- id + 1
  one(sprintf("g id=%d n=%d seed=%d sym=%d cut=%d extra=%s", id, n, seed, as.integer(sym), cut, if (nzchar(extra)) esc(extra) else "-"), t2)
}
# every cut of small files, also within the header
for (s in list(c(5, 11, 1), c(4, 12, 0), c(3, 13, 1))) {
  t <- gtext(s[1], s[2], s[3] == 1)
  for (cut in 0:nchar(t)) g(s[1], s[2], s[3] == 1, cut)
}
# the cuts of saige_fast's damaged files, on larger matrices: the first entry off (or on) the
# diagonal from the middle of the entries on, cut after its column, after its row, before it, in
# its value; the whole file without its last line feed; entries beyond those counted
for (s in list(c(240, 21, 1), c(240, 22, 0), c(1000, 23, 1))) {
  t <- gtext(s[1], s[2], s[3] == 1)
  lines <- strsplit(t, "\n", fixed = TRUE)[[1]]
  body <- lines[-(1:2)]
  start <- nchar(lines[1]) + nchar(lines[2]) + 2                  # bytes before the first entry
  ends <- start + cumsum(nchar(body) + 1)                          # bytes up to the end of each entry's line
  half <- length(body) %/% 2
  ij <- do.call(rbind, lapply(strsplit(body, " "), function(v) as.integer(v[1:2])))
  for (diag in c(FALSE, TRUE)) {
    k <- which(seq_along(body) >= half & (ij[, 1] == ij[, 2]) == diag)[1]
    at <- if (k == 1) start else ends[k - 1]
    p <- strsplit(body[k], " ")[[1]]
    for (keep in c(nchar(p[1]) + nchar(p[2]) + 2, nchar(p[1]) + nchar(p[2]) + 1, nchar(p[1]) + 1, nchar(p[1]), 0, nchar(body[k]) - 2))
      g(s[1], s[2], s[3] == 1, at + keep)
  }
  g(s[1], s[2], s[3] == 1, nchar(t) - 1)
  g(s[1], s[2], s[3] == 1, -1, "2 1 0.9\n5 5 7\n")
  g(s[1], s[2], s[3] == 1, -1, "3 1")
  g(s[1], s[2], s[3] == 1, -1, "NA 1 1\n")
}

# ---- files written out
h <- "%%MatrixMarket matrix coordinate real symmetric\n3 3 3\n"
k <- 0
S <- function(text) { k <<- k + 1; one(sprintf("s id=%d text=%s", k, esc(text)), text) }
for (b in c("1 1 1\n2 2 1\n3 3 1\n", "NA 1 1\n2 2 1\n3 3 1\n", "1 NA 1\n2 2 1\n3 3 1\n", "1 1 NA\n2 2 1\n3 3 1\n", "2 1 NA\n2 2 NA\n3 3 1\n",
            "1 1 NaN\n2 2 Inf\n3 3 -Inf\n", "1 1 -NaN\n2 2 +Inf\n3 3 infinity\n", "1 1 nan\n2 2 INF\n3 3 -Infinity\n", "1 1 NAN\n2 2 inF\n3 3 +nAn\n",
            "1 1 -NA\n2 2 1\n3 3 1\n", "1 1 NaNa\n2 2 1\n3 3 1\n", "1 1 Infinite\n2 2 1\n3 3 1\n", "1 1 1\n2 2 1\n3 3 NA1\n",
            "1 1 1\n% c\n2 2 1\n3 3 1\n", "1 1 1\n\n2 2 1\n3 3 1\n", "1 1 1 2 2 1 3 3 1", "1 1 1\n2 2 1\n3 3", "1 1 1\n2 2 1\n3", "1 1 1\n2 2 1\n",
            "1 1 1\n2 2 1\n3 3 1e", "1 1 1\n2 2 1\n3 3 0x1p-2\n", "1 1 1\n2 2 1\n3 3 1.5e+\n", "1 1 1\n2 2 1\n3 3 1%c\n", "1 1 1\n2 2 1\n3 3 -0\n",
            "1 1 1\n2 2 1\n1 3 1\n", "1 1 1\n2 2 1\n4 3", "1 1 1\n2 2 1\n2 3", "1 1 1\n2 2 1\n3 1 nan\n", "+1 1 1\n2 2 1\n3 3 1\n",
            "1 1 .\n2 2 1\n3 3 1\n", "1 1 1.\n2 2 .5\n3 3 1e-2\n", "1 1 1\n2 2 1\n3 3 1E400\n", "1 1 1\n2 2 1\n3 3 -1e400\n", "1 1 1\n2 2 1\n3 3 1e-400\n",
            "1 1 1\n2 2 1\n2 1 1\n3 3 1\n", "1 1 1\n2 2 1\n2147483648 1 1\n", "1 1 1\n2 2 1\n-2147483648 1 1\n", "1 1 1\n2 2 1\n0 1 1\n",
            "1 1 1\n2 2 1\n1.0 1 1\n", "1 1 1\n2 2 1\n0x1 1 1\n", "1 1 1\n2 2 1\n3 3 1\n4 4 1\n", "1 1 1\n\n\n2 2\n1\n3\n3 1\n",
            "1\t1\t1\r\n2\t2\t1\r\n3\t3\t1\r\n", "1 1 1\r2 2 1\r3 3 1\r", "1 1 '1'\n2 2 1\n3 3 1\n", "1 1 \"1\"\n2 2 1\n3 3 1\n",
            "1 NA NA\n2 2 1\n3 3 1\n", "NA NA NA\n2 2 1\n3 3 1\n", "4 NA 1\n2 2 1\n3 3 1\n", "1 4 1\n2 2 1\n3", "1 1 1\n2 2 1\n3 3 NA"))
  S(paste0(h, b))
for (s in c("%%MatrixMarket matrix coordinate real symmetric\n% c\n%\n3 3 1\n1 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 NA\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 NA\n", "%%MatrixMarket matrix coordinate real symmetric\n3 NA 1\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 NA 1\nNA 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\nNA 3 1\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\nNA 3 1\n1 0 1\n", "%%MatrixMarket matrix coordinate real symmetric\nNA NA 0\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 -1\n1 1 1\n2 2 1\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 0\n1 1 1\n2 2 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 0\n", "%%MatrixMarket matrix coordinate real symmetric\n-3 -3 1\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3\n", "%%MatrixMarket matrix coordinate real symmetric\n3\n", "%%MatrixMarket matrix coordinate real symmetric\n",
            "%%MatrixMarket matrix coordinate real symmetric", "%%MatrixMarket matrix coordinate real", "%%MatrixMarket", "", "\n",
            "%%MatrixMarket matrix coordinate real general\n2 3 2\n1 3 NA\n2", "%%MatrixMarket matrix coordinate integer general\n2 3 2\n1 3 2.5\n2 1 4\n",
            "%%MatrixMarket matrix coordinate real symmetric\n0 0 0\n", "%%MatrixMarket matrix coordinate real symmetric 3 3 1 1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3%c\n3 1\n1 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\n3 % c\n3 1\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3\n% c\n3 1\n1 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 1 % c\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1.5\n1 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\nx 3 1\n1 1 1\n",
            "%%matrixmarket matrix coordinate real symmetric\n1 1 1\n1 1 1\n", "%%MatrixMarket MATRIX COORDINATE REAL SYMMETRIC\n1 1 1\n1 1 1\n",
            "%%MatrixMarket matrix coordinate real symmetric\n2 3 1\n1 1 1\n", "%%MatrixMarket matrix coordinate real general\n2 3 3\n1 3 1\n2 1 NA\n2 2 Inf\n",
            "%%MatrixMarket matrix coordinate real skew-symmetric\n2 2 1\n2 1 1\n", "%%MatrixMarket matrix coordinate real hermitian\n2 2 1\n2 1 1\n",
            "%%MatrixMarket matrix coordinate complex general\n1 1 1\n1 1 1 0\n", "%%MatrixMarket matrix array real general\n1 1\n1\n",
            "%%MatrixMarket matrix coordinate pattern symmetric\n2 2 1\n2 1\n", "%%MatrixMarket matrix coordinate real other\n1 1 1\n1 1 1\n",
            "%%MatrixMarket vector coordinate real general\n1 1 1\n1 1 1\n", "%%MatrixMarket matrix coordinate real symmetric\n1 1 1\n1 1 1\n% end\n",
            "%%MatrixMarket matrix coordinate real general\nNA NA 0\n", "%%MatrixMarket matrix coordinate real symmetric\nNA 3 0\n",
            "%%MatrixMarket matrix coordinate real symmetric\n-3 -3 0\n", "%%MatrixMarket matrix coordinate real general\n-2 3 0\n",
            "%%MatrixMarket matrix coordinate real general\n3 3 0\n1 2 1\n3 1 NA\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 NA\n1 1 1\n2",
                        "%%MatrixMarket matrix coordinate real symmetric\n3 3 4\n1 1 1\n2 2 1\n3 3 1\n3 1", "%%MatrixMarket matrix coordinate real symmetric\n3 3 2\n1 1 1\n2 2 1\n3 1",
            # pattern files: two words an entry
            "%%MatrixMarket matrix coordinate pattern general\n3 3 2\n1 2\n3 1\n", "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 3\n1 1\n2 1\n3",
            "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 3\n1 1\n2 1\n", "%%MatrixMarket matrix coordinate pattern general\n2 2 2\n1 NA\n2 2\n",
            "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 1\n1 2\n", "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 0\n1 1\n2 2\n3 3\n",
            "%%MatrixMarket matrix coordinate pattern general\n2 2 2\n1 1.5\n2 2\n", "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 2\n1 1 2 1 3 3\n",
            "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 9\n1 1\n2 1\n2 2\n3 1\n3 2\n3 3\n3 3\n2 1\n1 1\n3 3 1\n",
            "%%MatrixMarket matrix coordinate pattern general\nNA 2 0\n", "%%MatrixMarket matrix coordinate integer general\n2 2 2\n1 1 3\n2 2 -4\n",
            # scan() looks at nmax where a line ends: the rest of the line of the last entry counted is read
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2 2 2\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2 2\n3 3 3\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2\n2 2\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 2\n1 1 1\n2 2 2 3 3 3\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1\n1 1 2 2 2\n3 3 3\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2 2 2 \r\n3 3 3\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2 2 2\r3 3 3\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 1 1 1 1 2 2 2\n3 3 3\n",
            "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n\n1 1 1\n\n2 2 2\n", "%%MatrixMarket matrix coordinate real symmetric\n3 3 1\n1 1 1 2 2 x\n",
            "%%MatrixMarket matrix coordinate pattern symmetric\n3 3 1\n1 1 2 1 3\n3 3\n"))
  S(s)
close(con)
cat("readmm_scan.txt:", id + k, "lines\n")
