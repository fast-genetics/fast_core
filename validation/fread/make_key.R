# The answer key of fast_base::fread: what data.table's fread returns for 8,300 decimal numbers,
# in version 1.14.10 and in version 1.18.6.1, on the pinned platform (R 4.3.3, Ubuntu 24.04,
# x86-64; data.table 1.14.10 from Ubuntu's package r-cran-data.table, 1.18.6.1 built from CRAN's
# source into the library named by DT18_LIB):
#   DT18_LIB=/path/to/lib Rscript make_key.R ../../crates/base/tests/fixtures/fread_double.tsv
# Each line: the text, then the double of 1.14.10 and of 1.18.6.1 as 64-bit patterns. Only text
# that fread's regular parser reads whole is in the key (anything else turns the column into
# text): at most 18 digits before a missing decimal point, exponents of at most three digits,
# and a total exponent within +-350.
args <- commandArgs(TRUE)
set.seed(20261202)
digits <- function(n) if (n == 0) "" else paste(sample(0:9, n, TRUE), collapse = "")
nz <- function(n) if (n == 0) "" else paste0(sample(1:9, 1), digits(n - 1))
one <- function() {
  sg <- sample(c("", "", "-", "+"), 1)
  kind <- sample(8, 1)
  m <- switch(kind,
    nz(sample(1:18, 1)),                                                     # an integer
    paste0(nz(sample(1:20, 1)), ".", digits(sample(0:25, 1))),               # a decimal, maybe more than 18 digits
    paste0("0.", strrep("0", sample(0:340, 1)), nz(sample(1:19, 1))),        # leading zeros after the point
    paste0(".", digits(sample(1:20, 1))),
    paste0(nz(sample(1:6, 1)), "."),
    paste0(strrep("0", sample(1:5, 1)), nz(sample(1:8, 1)), ".", digits(sample(0:8, 1))),
    paste0(sample(c("0", "0.0", "00", ".0"), 1)),
    paste0(nz(1), ".", digits(sample(0:17, 1))))
  if (kind != 1 && runif(1) < 0.6 || kind == 1 && runif(1) < 0.4) {
    E <- sample(c(0:20, 280:330, sample(0:999, 1)), 1)
    m <- paste0(m, sample(c("e", "E"), 1), sample(c("", "-", "+"), 1), formatC(E, width = sample(1:3, 1), flag = "0"))
  }
  paste0(sg, m)
}
# fread's total exponent: the digits beyond 18 count before the point, after it they do not
ok <- function(s) {
  t <- sub("^[-+]", "", s); mant <- sub("[eE].*$", "", t); ex <- if (grepl("[eE]", t)) as.integer(sub("^.*[eE]", "", t)) else 0L
  if (nchar(sub("^.*[eE][-+]?", "", t)) > 3 && grepl("[eE]", t)) return(FALSE)
  ip <- sub("^0*", "", sub("\\..*$", "", mant)); fp <- if (grepl("\\.", mant)) sub("^.*\\.", "", mant) else ""
  if (!grepl("\\.", mant) && nchar(ip) > 18) return(FALSE)
  e <- ex + max(0, nchar(ip) - 18)
  if (nchar(ip) == 0) { lz <- nchar(fp) - nchar(sub("^0*", "", fp)); e <- e - lz - min(18, nchar(fp) - lz) }
  else e <- e - min(max(0, 18 - nchar(ip)), nchar(fp))
  e >= -350 && e <= 350
}
s <- character(0)
while (length(s) < 8000) { x <- one(); if (ok(x)) s <- c(s, x) }
s <- c(s[1:7980], "1e308", "1.8e308", "9e308", "4.9e-324", "2.5e-324", "1e-330", "123456789012345678.9", "0.1", "0.3", "1e-300",
       "1e-301", "1e300", "1e301", "123456789012345678e-350", "1e-350", "1e350", "999999999999999999e332", "-0", "7.", ".7")
# and 300 numbers that the two versions read differently (found by searching with the port;
# the key holds what fread itself returns for them)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
s <- c(s, readLines(file.path(here, "versions_differ.txt")))
bits <- function(x) { m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8); do.call(paste0, lapply(1:8, function(i) m[i, ])) }
read <- function() {
  library(data.table)
  d <- fread(text = c("x", s), sep = "\t", colClasses = "numeric", header = TRUE, quote = "", strip.white = FALSE)
  stopifnot(is.double(d$x), nrow(d) == length(s), !anyNA(d$x))
  list(version = as.character(packageVersion("data.table")), x = d$x)
}
r14 <- read()
lib18 <- Sys.getenv("DT18_LIB")
r18 <- local({ f <- tempfile(); saveRDS(s, f); o <- tempfile()
  system2("Rscript", c("-e", shQuote(sprintf(".libPaths(c('%s', .libPaths())); library(data.table); s <- readRDS('%s'); d <- fread(text = c('x', s), sep = '\\t', colClasses = 'numeric', header = TRUE, quote = '', strip.white = FALSE); stopifnot(is.double(d$x), !anyNA(d$x)); saveRDS(list(version = as.character(packageVersion('data.table')), x = d$x), '%s')", lib18, f, o))))
  readRDS(o) })
stopifnot(r14$version == "1.14.10", r18$version == "1.18.6.1")
writeLines(c("text\tdt_1.14.10\tdt_1.18.6.1", paste(s, bits(r14$x), bits(r18$x), sep = "\t")), args[1])
cat(sum(r14$x != r18$x), "of", length(s), "numbers differ between the two versions\n")
