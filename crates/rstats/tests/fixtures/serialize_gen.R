# The answer key of fast_rstats::serialize: objects as R 4.5.2 serializes them.
#   Rscript serialize_gen.R <directory>      (R 4.5.2, in a UTF-8 locale)
# serialize_<name>.bin is serialize(x, NULL) (version 3, XDR); serialize_model.rda is a file
# of save() and serialize_model.rds one of saveRDS(), both gzip-compressed.
# tests/serialize.rs reads each one and writes it back (the same bytes), and builds the
# objects marked "built" below from nothing (the same bytes again).
d <- commandArgs(trailingOnly = TRUE)[1]
put <- function(name, x) writeBin(serialize(x, NULL), file.path(d, sprintf("serialize_%s.bin", name)))

# built in the test: keep in step with tests/serialize.rs
X <- matrix(c(1, 1, 1, 0.5, -2, 3.25), 3, 2, dimnames = list(c("1", "2", "3"), c("minus1", "x1")))
attr(X, "assign") <- c(0L, 1L)
model <- list(theta = c(1, 0.30859375), coefficients = matrix(-2.5, 1, 1), converged = TRUE,
              sampleID = c("1a1", "1a2", "sé"), X = X, traitType = "binary", LOCO = FALSE,
              obj = structure(list(V = c(0.25, 0.125), S_a = c(minus1 = 0.5, x1 = -1)), class = "SA_NULL"),
              nothing = NULL, na = c(NA_real_, NaN, Inf, -0), ints = c(3L, NA_integer_, -7L), lg = c(TRUE, NA, FALSE),
              chr_na = c("a", NA_character_), empty = data.frame())
put("model", model)
modglmm <- model
save(modglmm, file = file.path(d, "serialize_model.rda"))
saveRDS(model, file.path(d, "serialize_model.rds"))
two <- 1; three <- "x"
save(two, three, file = file.path(d, "serialize_two.rda"))

# read and written back only
put("seq", list(a = 1:10, b = seq_len(1e5), c = 5:2, d = as.numeric(1:4), e = seq(2, 20, by = 3)))
s <- sort(c(3.5, 1, 2)); put("wrapped", list(sorted = s, also = sort(c(5L, 1L)), chr = sort(c("b", "a"))))
put("frame", data.frame(id = c("a", "b", "c"), x = c(1.5, NA, 3), f = factor(c("u", "v", "u")), n = 1:3))
put("rownames", data.frame(x = 1:3, row.names = c("r1", "r2", "r3")))
put("nested", list(list(1, "a", list(NULL, TRUE)), pairlist(a = 1, 2, b = "z"), quote(sym), structure(1:3, class = c("a", "b"), note = "n")))
put("long_names", structure(as.list(1:300), names = sprintf("name_%03d", 1:300)))
put("empty", list(numeric(0), character(0), integer(0), logical(0), list(), NULL, ""))
set.seed(1); put("random", list(rnorm(1000), matrix(runif(600), 200, 3), sample(1e6, 500), as.character(rnorm(50))))
cat(R.version.string, "\n")
