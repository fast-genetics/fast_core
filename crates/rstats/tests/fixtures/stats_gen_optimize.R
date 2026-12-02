# Fixture of optimize and optim(method = "Brent"). The objective functions are written twice,
# here and in tests/stats_optimize.rs, with the same operations in the same order. Each case
# also counts the calls of the objective.
# Rscript stats_gen_optimize.R   (writes stats_optimize.txt)
source("stats_lib.R")
h <- function(x) sprintf("%a", x)
fns <- list(
  parab = function(x, z) (x - 0.3)^2 + 1,
  quartic = function(x, z) (x * x - 2)^2 + 0.5 * x,
  cosx = function(x, z) cos(x) + 0.1 * x,
  absx = function(x, z) abs(x - 1.25) + 0.25 * abs(x + 2),
  flat = function(x, z) 7,
  steps = function(x, z) floor(4 * x)^2,
  expq = function(x, z) exp(x) - 3 * x,
  logq = function(x, z) x - 2 * log(x),
  nanwall = function(x, z) if (x < 0.5) NaN else (x - 0.75)^2,
  infwall = function(x, z) if (x > 2) Inf else (x - 1.5)^2,
  neginf = function(x, z) if (abs(x) < 1e-3) -Inf else x^2,
  tiny = function(x, z) 2^-1000 * ((x - 0.1)^2 + 1),
  huge = function(x, z) 2^1000 * ((x + 0.2)^2 + 1),
  # the shape of susieR's optimisation of the prior variance on the log scale
  lse = function(x, z) { V <- exp(x); -log(sum(exp(0.5 * z^2 * V / (1 + V) - 0.5 * log(1 + V))) / length(z)) })
ncall <- 0
wrap <- function(name, z) { f <- fns[[name]]; function(x) { ncall <<- ncall + 1; f(x, z) } }
ocase <- function(name, lower, upper, maximum = FALSE, tol = NULL, z = 0) {
  a <- list(obj = name, lower = h(lower), upper = h(upper), maximum = maximum)
  if (!is.null(tol)) a$tol <- h(tol)
  f <- wrap(name, z)
  do.call(case, c(list("optimize"), a, list(inputs = list(z = z), expr = quote({
    ncall <<- 0
    o <- if (is.null(tol)) optimize(f, lower = lower, upper = upper, maximum = maximum) else optimize(f, lower = lower, upper = upper, maximum = maximum, tol = tol)
    list(x = o[[1]], objective = o$objective, calls = ncall) }))), envir = environment())
}
bcase <- function(name, par, lower, upper, fnscale = NULL, reltol = NULL, z = 0) {
  a <- list(obj = name, lower = h(lower), upper = h(upper)); con <- list()
  if (!is.null(fnscale)) { a$fnscale <- h(fnscale); con$fnscale <- fnscale }
  if (!is.null(reltol)) { a$reltol <- h(reltol); con$reltol <- reltol }
  f <- wrap(name, z)
  do.call(case, c(list("optim_brent"), a, list(inputs = list(par = par, z = z), expr = quote({
    ncall <<- 0
    o <- optim(par, f, method = "Brent", lower = lower, upper = upper, control = con)
    list(par = o$par, value = o$value, calls = ncall) }))), envir = environment())
}
seed <- 5000
for (name in setdiff(names(fns), "lse")) for (r in 1:8) {
  seed <- seed + 1
  ab <- sort(gen("sym", seed, 2) * c(2, 8)[1 + (r > 4)])
  if (name == "logq") ab <- sort(abs(ab) + 0.01)
  if (ab[1] == ab[2]) ab[2] <- ab[2] + 1
  ocase(name, ab[1], ab[2])
  ocase(name, ab[1], ab[2], maximum = TRUE)
  ocase(name, ab[1], ab[2], tol = c(1e-3, 1e-10, 2^-40, 0.5)[1 + r %% 4])
}
for (r in 1:40) {
  seed <- seed + 1
  z <- gen("bell", seed, 1 + r %% 17) * (1 + r %% 5)
  ocase("lse", -30, 15, z = z); bcase("lse", 0, -30, 15, z = z)
  bcase("lse", 0, -30, 15, reltol = 1e-12, z = z)
}
for (name in c("parab", "quartic", "cosx", "expq", "nanwall", "infwall", "neginf", "tiny", "huge")) {
  bcase(name, 0, -3, 3); bcase(name, 0, -3, 3, fnscale = -1); bcase(name, 0, -3, 3, fnscale = 4, reltol = 1e-6)
}
# what stops optimize and optim
ocase("parab", 1, 1); ocase("parab", 2, 1); ocase("parab", -Inf, 1); ocase("parab", 0, NaN); ocase("parab", 0, 1, tol = 0); ocase("parab", 0, 1, tol = -1)
bcase("parab", 0, -Inf, 1); bcase("parab", c(0, 1), -1, 1)
ocase("parab", 0, 1e-300); ocase("parab", -1e300, 1e300); ocase("parab", 0.3, 0.3 + 2^-50)
finish("stats_optimize")
