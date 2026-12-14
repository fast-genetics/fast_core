# The fixture of fast_rstats::text::merge_rows_unsorted: merge() of two data frames by one
# character column whose values may occur more than once on either side and may be NA, as R
# 4.5.2 does it (do_merge pairs the runs of equal matches after R's Shell sort of them,
# isort_with_index, which does not keep the order of equal values from 9 values on). Made in the
# image of SAIGE 1.5.3 (R 4.5.2), in this directory, with `Rscript text_merge_dup_gen.R`.
#   text_merge_dup.txt   per case: the keys of the two tables (NA as \N), the rows of each that
#                        merge(sort = FALSE) holds, in its order, and the rows of the result as
#                        SAIGE 1.5.3 orders it (merge() with sort = TRUE, then order() of the row
#                        of the first table)
stopifnot(getRversion() == "4.5.2")
set.seed(20261211)
con <- file("text_merge_dup.txt", "w")
wr <- function(tag, v) writeLines(paste(c(tag, v), collapse = "\t"), con)
for (k in 1:400) {
  nx <- sample(c(1:8, 9:40, 100, 500, 2000), 1, prob = c(rep(0.2, 8), rep(1, 32), 2, 2, 1))
  ny <- max(1, nx + sample(-5:10, 1))
  pool <- c(paste0("s", sample(3 * max(nx, ny) + 10, max(nx, ny) + 5)), "", NA)
  x <- sample(pool, nx, replace = k %% 3 == 0)                    # the first table: names once each, or with repeats
  if (k %% 3 != 0 && k %% 2 == 0) x <- sample(c(x[-1], NA))
  y <- sample(pool, ny, replace = TRUE)                           # the second: with repeats
  if (k %% 4 == 0) y[sample(ny, max(1, ny %/% 5))] <- x[sample(nx, max(1, ny %/% 5), replace = TRUE)]
  a <- data.frame(id = x, u = seq_len(nx), stringsAsFactors = FALSE)
  b <- data.frame(id = y, v = seq_len(ny), stringsAsFactors = FALSE)
  m <- merge(a, b, by = "id", sort = FALSE)
  s <- merge(a, b, by = "id")
  s <- s[order(s$u), ]
  na <- function(v) ifelse(is.na(v), "\\N", v)
  wr("CASE", k); wr("X", na(x)); wr("Y", na(y))
  wr("X.rows", m$u); wr("Y.rows", m$v); wr("X.saige", s$u); wr("Y.saige", s$v)
}
close(con)
