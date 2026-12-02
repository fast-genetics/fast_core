# Makes the fixture rng_state.tsv: .Random.seed of R 4.3.3 in its default configuration
# (Mersenne-Twister, Inversion, Rejection), as R writes it and as R reads it back.
#
#   Rscript make_rng_state_fixtures.R <output directory>
#
# Each case is three lines with the same id: "in", the state given to R (after set.seed and k
# draws, or an edited state); "draws", the runif(30) that follow (doubles as their 64 bits in
# hexadecimal); "out", .Random.seed after them. Integers are written in decimal.
args <- commandArgs(TRUE)
out <- if (length(args) >= 1) args[1] else "."
stopifnot(identical(RNGkind(), c("Mersenne-Twister", "Inversion", "Rejection")))
bits <- function(x) {
  m <- matrix(as.character(writeBin(as.double(x), raw(), endian = "big")), nrow = 8)
  do.call(paste0, lapply(1:8, function(i) m[i, ]))
}
lines <- character(0); id <- 0
put <- function(state) {
  id <<- id + 1
  .Random.seed <<- state
  d <- runif(30)
  lines <<- c(lines, paste(c(id, "in", state), collapse = "\t"), paste(c(id, "draws", bits(d)), collapse = "\t"),
              paste(c(id, "out", .Random.seed), collapse = "\t"))
}
for (s in c(1L, -7L)) for (k in c(0, 1, 30, 623, 624, 625, 1000)) {
  set.seed(s); if (k > 0) runif(k)
  put(.Random.seed)
}
set.seed(99); base <- .Random.seed
# (a negative position makes R read outside its state: not in the key)
for (pos in c(0L, 1L, 624L, 625L, 900L, 300L)) { st <- base; st[2] <- pos; put(st) }
set.seed(5); for (r in 1:4) { st <- c(10403L, 624L, sample(.Machine$integer.max, 624, TRUE) * sample(c(-1L, 1L), 624, TRUE)); st[3 + r] <- NA_integer_; put(st) }
writeLines(lines, file.path(out, "rng_state.tsv"))
