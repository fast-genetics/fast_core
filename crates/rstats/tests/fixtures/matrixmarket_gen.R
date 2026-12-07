# The answer key of fast_rstats::matrixmarket: files written by Matrix::writeMM (CHOLMOD's
# cholmod_write_sparse), with the bits of the numbers that went in.
#   Rscript matrixmarket_gen.R <output directory>      (R 4.4.3, Matrix 1.7-4)
# matrixmarket_values.tsv: the bits of a double and the text CHOLMOD writes for it, 6,000 of
# them (doubles of every size, floats widened to double, whole numbers, short decimals).
# matrixmarket_sym_<k>.mtx with matrixmarket_sym_<k>.tsv: symmetric matrices as
# sparseMatrix(i, j, x, symmetric = TRUE) and their triplets (from 1, bits of x), among them
# one of whole numbers and one of ones, whose files have the header "integer" and "pattern".
suppressMessages(library(Matrix))
out <- commandArgs(trailingOnly = TRUE)[1]
set.seed(20261207)
bits <- function(x) vapply(x, function(v) paste(sprintf("%02x", as.integer(rev(writeBin(v, raw(), size = 8, endian = "little")))), collapse = ""), "")
f32 <- function(x) readBin(writeBin(x, raw(), size = 4), "double", n = length(x), size = 4)
x <- c(runif(800), runif(400, -1, 1), rnorm(400) * 10^sample(-12:12, 400, TRUE), 10^(-320:308)[seq(1, 629, 7)], -10^(-30:30),
       f32(runif(1500, 0, 1.2)), f32(rnorm(500)), f32(rnorm(300) * 10^sample(-8:8, 300, TRUE)),
       sample(-1e6:1e6, 300), 2^(0:62), 2^(53:62) + 1024, 1e15 + 0:20, 1e16, 1e17, 123456789012345678, round(runif(400), 1), round(runif(400), 3), round(rnorm(300), 5),
       0.1, 0.5, 1, -1, 1.5, 100, 1e5, 1e-5, 123456, 1234567, 0.000123456, 1e22, 1e23, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308, 9.999999e307, 1e308, .Machine$double.eps)
x <- x[is.finite(x) & x != 0]
x <- x[seq_len(min(length(x), 6000))]
M <- sparseMatrix(i = seq_along(x), j = rep(1L, length(x)), x = x, dims = c(length(x), 1L))
tmp <- tempfile(); writeMM(M, tmp)
l <- readLines(tmp)
stopifnot(length(l) == length(x) + 2L)
txt <- sub("^[0-9]+ 1 ", "", l[-(1:2)])
writeLines(c(paste("# first lines of the file:", l[1], "|", l[2]), paste(bits(x), txt, sep = "\t")), file.path(out, "matrixmarket_values.tsv"))
one <- function(k, n, i, j, x) {
    S <- sparseMatrix(i = i, j = j, x = x, dims = c(n, n), symmetric = TRUE)
    writeMM(S, file.path(out, sprintf("matrixmarket_sym_%d.mtx", k)))
    writeLines(paste(i, j, bits(x), sep = "\t"), file.path(out, sprintf("matrixmarket_sym_%d.tsv", k)))
}
pairs <- function(n, m) { p <- unique(t(apply(cbind(sample(n, m, TRUE), sample(n, m, TRUE)), 1, sort))); p[p[, 1] < p[, 2], , drop = FALSE] }
p <- pairs(40, 120); one(1, 40, c(p[, 1], 1:40), c(p[, 2], 1:40), c(f32(runif(nrow(p), 0.1, 0.6)), f32(runif(40, 0.9, 1.1))))
p <- pairs(25, 60);  one(2, 25, c(p[, 1], 1:25), c(p[, 2], 1:25), c(sample(2:9, nrow(p), TRUE), rep(3, 25)))
one(3, 30, 1:30, 1:30, rep(1, 30))
p <- pairs(12, 30);  one(4, 12, p[, 1], p[, 2], rnorm(nrow(p)))
one(5, 7, c(1, 2, 7), c(7, 2, 7), c(-0.5, 1e-7, 2.5e10))
p <- pairs(60, 400); o <- sample(nrow(p)); one(6, 60, c(1:60, p[o, 1]), c(1:60, p[o, 2]), c(rep(1, 60), f32(runif(nrow(p)))))
cat(R.version.string, "Matrix", as.character(packageVersion("Matrix")), "\n")
