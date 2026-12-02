# Fixture of prod: R multiplies in long double (80 bits on the pinned platform), so a long
# product of doubles can leave the range of the 80-bit format: above it the x87 unit gives
# Inf (and Inf * 0 is NaN), below 2^-16382 it rounds to denormals and to zero.
# Rscript stats_gen_prod.R   (writes stats_prod.txt)
source("stats_lib.R")
pcase <- function(x) for (narm in c(FALSE, TRUE)) case("prod", na.rm = narm, inputs = list(x = x), expr = prod(x, na.rm = narm))
seed <- 7000
for (kind in c("sym", "bell", "mid", "wide")) for (n in c(0, 1, 2, 3, 5, 10, 40, 200)) {
  seed <- seed + 1
  x <- gen(kind, seed, n) * if (kind %in% c("sym", "bell")) 3 else 1
  pcase(x)
  if (n >= 3) { y <- x; y[2] <- NA; pcase(y); y[n] <- NaN; pcase(y); y <- x; y[1] <- NaN; y[n] <- NA; pcase(y)
                y <- x; y[2] <- Inf; pcase(y); y[3] <- 0; pcase(y); y <- x; y[n] <- -Inf; pcase(y) }
}
# leaving the 80-bit range and coming back
big <- 1e300; small <- 1e-300
pcase(rep(big, 16)); pcase(rep(big, 17)); pcase(c(rep(big, 17), 0)); pcase(c(rep(big, 17), rep(small, 17)))
pcase(c(rep(big, 16), rep(small, 16))); pcase(c(rep(small, 16), rep(big, 16))); pcase(c(rep(small, 17), rep(big, 17)))
pcase(c(rep(small, 16), 1e-100)); pcase(c(rep(small, 16), 3e-182, 2^200)); pcase(c(rep(small, 16), 3e-189, 2^300))
pcase(c(rep(2^-1000, 16), 2^-380, 2^1000)); pcase(c(rep(2^-1000, 16), 2^-382, 3, 2^1000)); pcase(c(rep(2^-1000, 16), 2^-445, 1.5, 2^1000))
pcase(c(rep(2^-1000, 16), 2^-446, 1.5, 2^1000)); pcase(c(rep(2^-1000, 16), 2^-447, 1.75, 2^1000)); pcase(c(rep(-2^-1074, 16), 2^1000))
pcase(c(rep(1.7976931348623157e308, 4), 2^-3000)); pcase(c(1.7976931348623157e308, 1 + 2^-52)); pcase(c(1.7976931348623157e308, 1 + 2^-60))
for (r in 1:30) { seed <- seed + 1; pcase(c(gen("wide", seed, 30), gen("wide", seed + 1, 30))) }
finish("stats_prod")
