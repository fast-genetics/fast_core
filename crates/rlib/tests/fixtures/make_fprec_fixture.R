# The answer key of fast_rlib::nmath::fprec: signif(x, digits) of R 4.3.3.
#   Rscript make_fprec_fixture.R > nmath_fprec.tsv
# A line: x, digits and the result, each as the 16 hexadecimal digits of its bits.
bits <- function(x) vapply(x, function(v) paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""), "")
set.seed(4333)
x <- c(runif(3000), runif(1500, -3, 3), rnorm(2500) * 10^sample(-30:30, 2500, TRUE), rnorm(800) * 10^sample(-320:305, 800, TRUE),
       (sample(1e6, 1500) + 0.5) / 10^sample(1:6, 1500, TRUE), sample(1e5, 800) * 10^sample(-8:8, 800, TRUE), -runif(300) * 1e-5,
       0.15, 2.675, 0.5, 1.5, 2.5, -0.5, 1e-300, 5e-324, 2.5e-310, 1e300, 1.7e308, .Machine$double.xmax, .Machine$double.xmin, 0, -0, Inf, -Inf, NaN, NA,
       123456.789, 0.00005, 0.99995, 0.12345, 0.123450000000001, 99999.5, 999999.5, 0.0009999995, 1e22, 1e23, 123456789012345678)
d <- c(rep(6, 3000), sample(1:15, length(x) - 3000 - 37, TRUE), sample(c(6, 2, 1, 7, 15, 16, 17, 22), 37, TRUE))
extra <- expand.grid(x = c(0.12345, 2.5e-310, 1234.5678, -0.00015, 15.5, 1e305, 3e-306, NaN, NA, Inf, 0, -7.25e-320),
                     d = c(-3, 0, 0.4, 0.5, 1, 1.5, 2.5, 3, 6, 15, 21, 22, 22.4, 22.5, 23, 300, Inf, -Inf, NaN, NA))
x <- c(x, extra$x); d <- c(d, extra$d)
cat(paste(bits(x), bits(as.double(d)), bits(signif(x, d)), sep = "\t"), sep = "\n")
