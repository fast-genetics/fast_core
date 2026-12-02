# The fixtures of crates/rstats/src/text.rs: what R 4.3.3 does with text on the way to a
# result. Run with `Rscript text_gen.R` in this directory, on the pinned platform, in a UTF-8
# locale (R then orders text with ICU; LC_ALL=C.UTF-8 is what the containers of the tools set).
#   text_names.txt, text_names_order.txt   names, and order() of them (from 1)
#   text_numbers.tsv                       doubles with all their bits, as.character() of them,
#                                          and format() with 5 and with 7 significant digits
#   text_merge.txt                         merge() of two data frames by one and by two columns:
#                                          the rows of each that the result holds, in its order
stopifnot(capabilities("ICU"), grepl("UTF-8", Sys.getlocale("LC_COLLATE")), getRversion() == "4.3.3")
set.seed(20261202)
ch <- rawToChar(as.raw(32:126), multiple = TRUE)
pool <- c(ch, rep(c(letters, LETTERS, 0:9), 3), rep(c("_", ":", "-", ".", " "), 4))
word <- function(k) vapply(seq_len(k), function(i) paste(sample(pool, sample(1:10, 1), TRUE), collapse = ""), "")
al <- c("A", "C", "G", "T")
ids <- c(paste0("rs", sample.int(1e7, 1500)), paste0("RS", sample.int(1e4, 200)), paste0("chr", sample(c(1:22, "X"), 1500, TRUE), ":", sample.int(2e8, 1500), ":", sample(al, 1500, TRUE), ":", sample(al, 1500, TRUE)),
         paste0(sample(1:22, 800, TRUE), "_", sample.int(2e8, 800), "_", sample(al, 800, TRUE), "_", sample(al, 800, TRUE)), paste0("ENSG", sprintf("%011d", sample.int(3e5, 500))))
x <- unique(c(ch, word(8000), ids, tolower(ids[1:300]), toupper(ids[1701:2000])))
x <- x[!grepl("^ | $", x) | nchar(x) == 1]                 # a line cannot begin or end with a blank and survive readLines + trimming
writeLines(x, "text_names.txt")
writeLines(as.character(order(x)), "text_names_order.txt")

num <- c(0, 1, -1, 0.1, 0.5, 100000, 1e5 + 0.5, 123456, 99999, 1e6, 2e5, 1e15, 1e16, 1e-5, 1e-4, 0.0001234, 0.1 + 0.2, 1/3, 2/3, 123456789012, 1e22, 1e23, 5e-324, .Machine$double.xmax, .Machine$double.eps,
         10^(-20:25), 3 * 10^(-20:25), 1 - 2^-(1:53), 1 + 2^-(1:52), sample.int(2e9, 3000), sample.int(1e6, 2000) / 1000, round(runif(3000, 0, 1e6), 2), signif(rnorm(3000), 6), signif(rnorm(3000) * 10^sample(-30:30, 3000, TRUE), sample(1:17, 3000, TRUE)),
         (sample.int(99999, 4000, TRUE) + 0.5) * 10^sample(-320:300, 4000, TRUE), (sample.int(9999999, 4000, TRUE) + 0.5) * 10^sample(-320:300, 4000, TRUE), (sample.int(99999, 3000, TRUE) + 0.5) * 10^sample(-30:30, 3000, TRUE),
         signif(runif(3000), 5) * (1 + sample(c(-1, 1), 3000, TRUE) * 2^-52), 10^(-323:308), 9.9999 * 10^(-320:300), 9.99995 * 10^(-320:300), 99999.5 * 10^(-320:300),
         runif(3000), rnorm(3000) * 10^sample(-300:300, 3000, TRUE), runif(2000) * 10^sample(-8:8, 2000, TRUE), -signif(runif(1000), 3), 2^(-60:60), as.numeric(sample.int(2e9, 2000)) * 1e5, NA, NaN, Inf, -Inf)
writeLines(paste(sprintf("%a", num), as.character(num), vapply(num, format, "", digits = 5), vapply(num, format, "", digits = 7), sep = "\t"), "text_numbers.tsv")

con <- file("text_merge.txt", "w")
for (k in 1:60) {
  n <- sample(c(1, 2, 5, 40, 300), 1); pool2 <- sample(x, n + 20)
  a <- data.frame(snp = sample(pool2, n), u = seq_len(n), stringsAsFactors = FALSE)
  b <- data.frame(snp = sample(pool2, sample(n + 20, 1)), v = 1, stringsAsFactors = FALSE); b$v <- seq_len(nrow(b))
  kind <- k %% 4
  if (kind > 0) {                                        # a second key: integers, doubles, or integers on one side and doubles on the other
    pos <- function(s) { p <- (nchar(s) * 7919L + utf8ToInt(substr(s, 1, 1)) * 100000L) %% 1000000L; p }
    a$position <- vapply(a$snp, pos, 0L); b$position <- vapply(b$snp, pos, 0L)
    if (nrow(b) > 3) b$position[2] <- b$position[2] + 1L
    if (kind == 2) { a$position <- a$position * 100000; b$position <- b$position * 100000 }
    if (kind == 3) b$position <- as.numeric(b$position) * 1
  }
  m <- merge(a, b)
  wr <- function(tag, v) writeLines(paste(c(tag, v), collapse = "\t"), con)
  wr("CASE", c(k, kind)); wr("A.snp", a$snp); wr("B.snp", b$snp)
  if (kind > 0) { wr("A.position", c(class(a$position), sprintf("%a", as.numeric(a$position)))); wr("B.position", c(class(b$position), sprintf("%a", as.numeric(b$position)))) }
  wr("A.rows", m$u); wr("B.rows", m$v)
}
close(con)
