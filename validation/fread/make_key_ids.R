# SPDX-License-Identifier: GPL-3.0-or-later
# Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
#
# The answer key of fast_base::fread::one_character_column (crates/base/tests/fixtures/
# fread_ids.tsv): what data.table 1.18.6.1's fread(file, header = FALSE, colClasses = "character")
# returns for a file of one name per line (the file of sample IDs of a sparse relationship
# matrix, as SAIGE 1.5.3 reads it), with blank lines, lines of spaces, NA, the three kinds of line
# ends, and lines that fread may split into columns. Made under R 4.5.2 in the image of SAIGE
# 1.5.3 (data.table 1.18.6.1), with
#   Rscript make_key_ids.R <output file>
# A line: the text of the file (a line feed as \n, a carriage return as \r, a tab as \t, a
# backslash as \\), then "E" and fread's message where it stops, or the number of columns and the
# values of the first one (NA as \N, escaped as the text).
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "fread_ids.tsv"
stopifnot(getRversion() == "4.5.2", packageVersion("data.table") == "1.18.6.1")
esc <- function(t) gsub("\t", "\\t", gsub("\r", "\\r", gsub("\n", "\\n", gsub("\\", "\\\\", t, fixed = TRUE), fixed = TRUE), fixed = TRUE), fixed = TRUE)
f <- tempfile(fileext = ".txt")
rows <- character()
one <- function(text) {
  writeBin(charToRaw(text), f)
  r <- tryCatch(suppressWarnings(data.frame(data.table::fread(f, header = FALSE, stringsAsFactors = FALSE, colClasses = c("character")))),
                error = function(e) structure(list(msg = gsub("[\t\n]", " ", conditionMessage(e))), class = "err"))
  rows <<- c(rows, paste(c(esc(text), if (inherits(r, "err")) c("E", r$msg) else c(ncol(r), if (ncol(r) > 0) ifelse(is.na(r[[1]]), "\\N", esc(r[[1]]))) ), collapse = "\t"))
}
fixed <- c("", "\n", "\n\n\n", "  \n", "\t\n", "a", "a\n", "a\nb\n\nc\n", "\n\na\nb\n", "a\nb\n\n\n", "a\n\n\nb\n", "a\n  \nb\n", "  \na\nb\n", "\t\na\nb\n",
           "a\n\t\nb\n", "a\n \t \nb\n", "a \nb\n", " a\nb\n", "a\nb \n", " a \nb\t\n", "a \nb \nc \n", " a\n b\n c\n", "1:2\n3:4\n", "a:b\nc\n", "a,b\nc,d\n",
           "a,b\nc\n", "a|b\nc|d\n", "a;b\nc\n", "a;b\nc;d\n", "a b\nc d\n", "a b\nc\n", "a\tb\nc\n", "\"a\"\n\"b\"\n", "'a'\nb\n", "a\"b\nc\n", "NA\nb\n",
           " NA \nb\n", "na\nN/A\nNULL\n", "a\r\nb\r\n", "a\rb\r", "a\r\n\r\nb", "a\n\rb\n", "a\r\rb\r", "a\r\n\nb\r\n", "#c\na\n", "a\n#c\n", "x\n1\n2\n",
           "1\n2\n3\n", "a\n\n\n\nb\n\n", "\xc3\xa9\nb\n", "a\n\nb\n\nc\n", "a\n\nb\n\n", "a\n\n\n", "\n\n\na\n\n", "a\n\n", "a\nb\n\nc", "a\\b\nc\n",
           "NA\n", "NA\nNA\n", "\nNA\n\n", "s1\ns2\n  NA\n", "0001\n2\n", "1e5\nTRUE\n", "a\n\f\nb\n", "a\n\v\nb\n",
           "\r\ra\rb\r", "  \ra\rb\r", "a\r\r\r", "a\rb\r\r", "a\r\r", "a\r", "a\r\n\r\n", "a\r\n\r\n\r\n", "a\n\r\n", "a\nb\r",
           "a\rb\n", "a\r\rb\r\n", "\xef\xbb\xbfa\nb\n", "\xef\xbb\xbf", "\xef\xbb\xbf\n", "a\nb\n\x1a", "a\nb\n\x1a\x1a", "a\nb\n  ", "a\n\n  ",
           "a\nb\n\n \n", "\n \na\n", "a\n\n\r\n", "NA\n\n", "a\n\n\n\n\n")
for (t in fixed) one(t)
# random files: names of letters, digits and _ . - : # ' (a few of them NA), blank lines, lines of
# spaces, the three line ends, now and then a line with a space, comma, tab, semicolon, bar or quote
set.seed(20261211)
nm <- function() {
  k <- sample(10, 1)
  if (k == 1) return("NA")
  ch <- c(letters, LETTERS, 0:9, "_", ".", "-", ":", "#", "'")
  paste(sample(ch, sample(1:12, 1), TRUE), collapse = "")
}
for (r in 1:1200) {
  n <- sample(c(1:12, 40, 150, 300), 1)
  lines <- vapply(seq_len(n), function(i) {
    u <- runif(1)
    if (u < 0.08) "" else if (u < 0.12) strrep(" ", sample(1:3, 1)) else if (u < 0.15 && r %% 5 == 0) {
      s <- nm(); paste0(s, sample(c(" ", ",", "\t", ";", "|", "\""), 1), nm())
    } else if (u < 0.18 && r %% 3 == 0) paste0(strrep(" ", sample(0:2, 1)), nm(), strrep(" ", sample(0:2, 1))) else nm()
  }, "")
  if (r %% 4 == 0) lines <- c(rep("", sample(1:3, 1)), lines)
  if (r %% 6 == 0) lines <- c(lines, rep("", sample(1:3, 1)))
  eol <- c("\n", "\n", "\r\n", "\r")[r %% 4 + 1]
  text <- paste0(paste(lines, collapse = eol), if (r %% 7 == 0) "" else eol)
  one(text)
}
writeLines(rows, out, useBytes = TRUE)
cat(out, ":", length(rows), "lines\n")
