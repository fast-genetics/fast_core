# The answer key of fast_rlib::nmath::fround: round(x, digits) of R 4.3.3.
#   Rscript make_fround_fixture.R > nmath_fround.tsv
# A line: x and the result as the 16 hexadecimal digits of their bits, digits in between.
bits <- function(x) vapply(x, function(v) paste(rev(as.character(writeBin(v, raw(), endian = "little"))), collapse = ""), "")
set.seed(433)
x <- c(runif(4000), runif(1500, -3, 3), rnorm(1500) * 10^sample(-12:12, 1500, TRUE), (sample(1e6, 1500) + 0.5) / 10^sample(1:6, 1500, TRUE),
       sample(1e5, 800) / 1e4, 0.15, 2.675, 0.5, 1.5, 2.5, -0.5, 1e-300, 5e-324, 1e300, 0, -0, Inf, -Inf, NaN, NA, 123456.789, 0.00005, 0.99995, 0.12345, 0.123450000000001)
d <- c(rep(4, 4000), sample(0:8, length(x) - 4000 - 25, TRUE), sample(c(4, 2, 1, 0, -2, 300, 310, 320, 330, -400), 25, TRUE))
extra <- expand.grid(x = c(0.12345, 2.5e-310, 1234.5678, -0.00015, 15.5), d = c(-3, -1, 0, 1, 3, 4, 5, 10, 16, 308, 309, 315, 323, 324))
x <- c(x, extra$x); d <- c(d, extra$d)
cat(paste(bits(x), format(d, scientific = FALSE, trim = TRUE), bits(round(x, d)), sep = "\t"), sep = "\n")
