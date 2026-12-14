# The fixture of fast_rstats::text::as_numeric: as.numeric() of a character string under R
# 4.5.2 (RealFromString, R_strtod of src/main/util.c: the digits gathered in a long double and
# scaled by powers of ten or two, also in long double; NaN, Inf, infinity in any case;
# hexadecimal numbers; spaces before and after), and whether R warns "NAs introduced by
# coercion". Made in the image of SAIGE 1.5.3 (R 4.5.2, glibc 2.31 on x86-64), in this
# directory, with `Rscript text_as_numeric_gen.R`.
#   text_as_numeric.tsv   per line: the bytes of the text in hexadecimal, the result as the 64
#                         bits of the double in hexadecimal, W where R warns (else -)
stopifnot(getRversion() == "4.5.2")
set.seed(20261221)
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
hexs <- function(s) vapply(s, function(t) paste(as.character(charToRaw(t)), collapse = ""), "", USE.NAMES = FALSE)
digits <- function(n) paste(sample(0:9, n, TRUE), collapse = "")
r1 <- function() {
  w <- digits(sample(0:12, 1)); f <- digits(sample(0:22, 1))
  s <- paste0(sample(c("", "", "-", "+"), 1), sample(c("", "", "", "0", "000"), 1), w, if (nchar(f) || runif(1) < 0.2) "." else "", f)
  if (runif(1) < 0.4) s <- paste0(s, sample(c("e", "E"), 1), sample(c("", "-", "+"), 1), sample(c(0:30, 290:330, 4930:4960, 9990:10010, 100000), 1))
  if (runif(1) < 0.1) s <- paste0(sample(c(" ", "\t", "  ", "\n"), 1), s)
  if (runif(1) < 0.1) s <- paste0(s, sample(c(" ", "\t", "\r\n", "  "), 1))
  s
}
r2 <- function() {
  s <- paste0(sample(c("", "-"), 1), "0", sample(c("x", "X"), 1), paste(sample(c(0:9, letters[1:6], LETTERS[1:6]), sample(1:18, 1), TRUE), collapse = ""))
  if (runif(1) < 0.3) s <- paste0(s, ".", paste(sample(c(0:9, letters[1:6]), sample(0:8, 1), TRUE), collapse = ""))
  if (runif(1) < 0.6) s <- paste0(s, sample(c("p", "P"), 1), sample(c("", "-", "+"), 1), sample(c(0:70, 1000:1100, 16380:16450), 1))
  s
}
fixed <- c("0", "-0", "+0", "1", "-1", "0.5", ".5", "5.", ".", "-.", "+", "-", "", " ", "  1  ", "\t2\n", "1 2", "1e", "1e+", "1e-", "1E5", "1e5x",
           "NA", "na", "NaN", "nan", "-NaN", "+nan", "NAN", "NaNa", "Inf", "-Inf", "inf", "INF", "+Inf", "infinity", "-Infinity", "INFINITY", "Infinit",
           "infinityx", "1d5", "1,5", "0x", "0x1", "0X1A", "0xg", "0x.", "0x.8", "0x1p", "0x1p-", "0x1p3", "0x1P+3", "0x1.8p1", "0xffffffffffffffffff",
           "0x1p-1074", "0x1p-1022", "0x1p1023", "0x1p1024", "0x1p-1075", "0x.1p-1070", "0x10p1020", "0x1.fffffffffffffp1023", "-0x1p-2",
           "1e308", "1.7976931348623157e308", "1.7976931348623159e308", "1e309", "2e-308", "2.2250738585072014e-308", "4.9406564584124654e-324",
           "2.4703282292062327e-324", "2.4703282292062328e-324", "1e-323", "1e-324", "1e-400", "0e9999", "0.0000e-99999", "1e99999", "123456789012345678901234567890",
           "0.000000000000000000000000000001", "9007199254740993", "9007199254740992.5", "18446744073709551617", "0.1", "0.2", "0.3", "1.1", "3.14159265358979323846",
           "4.887444", "1.000000", "9.999999", "-01", "+00", "-320", "3.2", "0.0072", "1e-5", "0.0001", "100000000000000000000000",
           "1234567890123456789", "12345678901234567890", "0.12345678901234567890123", "5e-324", "1.5e-323", "TRUE", "T", "1L", "1i", "--1", "+-1", " +1e3 ")
x <- c(fixed, replicate(2600, r1()), replicate(500, r2()))
x <- unique(x)
res <- numeric(length(x)); warned <- logical(length(x))
for (i in seq_along(x)) {
  w <- FALSE
  res[i] <- withCallingHandlers(as.numeric(x[i]), warning = function(e) { w <<- TRUE; invokeRestart("muffleWarning") })
  warned[i] <- w
}
writeLines(paste(hexs(x), bits(res), ifelse(warned, "W", "-"), sep = "\t"), "text_as_numeric.tsv")
cat(length(x), "lines\n")
