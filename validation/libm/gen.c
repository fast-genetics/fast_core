/* The answer key of crates/libm: what glibc 2.39 returns on x86-64 with FMA and AVX2 (the
   variants glibc chooses on such a processor), on fixed inputs. Run on the pinned platform
   (Ubuntu 24.04, glibc 2.39, a processor with FMA and AVX2):
     cc -O0 -o gen gen.c -lm && ./gen 3000 > ../../crates/libm/tests/libm_fixture.tsv
   Each line: the function, its argument(s) and its result, as bit patterns in hexadecimal.
   Inputs: special values (zeros, infinities, NaNs with payloads, R's NA, subnormals, the
   boundaries between the code paths of each function), then n values per function from a
   fixed sequence: random bit patterns, values with a random exponent, and uniform values over
   the ranges where the function's code paths change. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <gnu/libc-version.h>

static uint64_t s = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static double unit(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static double from(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }

static const uint64_t special[] = {
  0x0000000000000000ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
  0x7ff8000000000000ULL, 0xfff8000000000000ULL, 0x7ff00000000007a2ULL, 0x7ff80000000007a2ULL,
  0x7ff4000000000001ULL, 0xfff0000000000123ULL, 0x0000000000000001ULL, 0x800fffffffffffffULL,
  0x0010000000000000ULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL, 0x4000000000000000ULL,
  0x7fefffffffffffffULL, 0xffefffffffffffffULL, 0x3fe0000000000000ULL, 0x3c90000000000000ULL,
  0x3e20000000000000ULL, 0x3e50000000000000ULL, 0x3e40000000000000ULL, 0x3feb600000000000ULL,
  0x400368fd00000000ULL, 0x419921fb00000000ULL, 0x3feea4af00000000ULL, 0x3ff0b55900000000ULL,
  0x3fee000000000000ULL, 0x3ff1090000000000ULL, 0x40862e42fefa39efULL, 0x40862e42fefa39f0ULL,
  0xc0874910d52d3051ULL, 0xc0874385446d71c3ULL, 0x4043687a00000000ULL, 0x3fd62e4200000000ULL,
  0x3ff0a2b200000000ULL, 0x3fda827a00000000ULL, 0xbfd2bec300000000ULL, 0x4340000000000000ULL,
  0x3b90000000000000ULL, 0x3feccccc00000000ULL, 0x401fffffffffffffULL, 0x4390000000000000ULL,
};

struct fn { const char *name; double (*f)(double); double lo[3], hi[3]; };
static const struct fn fns[] = {
  {"exp", exp, {-746, -1, -1e-3}, {710, 1, 1e-3}},
  {"log", log, {0, 0.9, 0}, {4, 1.1, 1e-300}},
  {"log2", log2, {0, 0.9, 0}, {4, 1.1, 1e-300}},
  {"log1p", log1p, {-1, -1e-3, 0}, {4, 1e-3, 1e20}},
  {"expm1", expm1, {-40, -1, -1e-3}, {710, 1, 1e-3}},
  {"sin", sin, {-10, -1e5, -1e22}, {10, 1e5, 1e22}},
  {"cos", cos, {-10, -1e5, -1e22}, {10, 1e5, 1e22}},
  {"lgamma", lgamma, {0, 0, 8}, {3, 10, 1e6}},
};

static double draw(const double *lo, const double *hi) {
  int r = rnd() % 3;
  switch (rnd() % 6) {
    case 0: return from(rnd());
    case 1: return from((rnd() & 0x800fffffffffffffULL) | ((rnd() % 2047) << 52));
    case 2: { double x = lo[r] + (hi[r] - lo[r]) * unit(); return from(bits(x) + rnd() % 64 - 32); }
    default: return lo[r] + (hi[r] - lo[r]) * unit();
  }
}

int main(int argc, char **argv) {
  int n = argc > 1 ? atoi(argv[1]) : 3000;
  if (strcmp(gnu_get_libc_version(), "2.39") != 0 || !__builtin_cpu_supports("fma") || !__builtin_cpu_supports("avx2")) {
    fprintf(stderr, "not the pinned platform (glibc %s)\n", gnu_get_libc_version()); return 1;
  }
  size_t ns = sizeof special / sizeof special[0];
  for (size_t k = 0; k < sizeof fns / sizeof fns[0]; k++) {
    const struct fn *f = &fns[k];
    for (size_t i = 0; i < ns; i++) {
      double x = from(special[i]);
      for (int sign = 0; sign < 2; sign++) {
        double y = sign ? -x : x;
        if (!strcmp(f->name, "lgamma") && y < 0 && fabs(y) >= 0x1p-70) continue; /* not ported */
        printf("%s\t%016llx\t%016llx\n", f->name, (unsigned long long)bits(y), (unsigned long long)bits(f->f(y)));
      }
    }
    for (int i = 0; i < n; i++) {
      double x = draw(f->lo, f->hi);
      if (!strcmp(f->name, "lgamma") && x < 0 && fabs(x) >= 0x1p-70) x = -x;
      printf("%s\t%016llx\t%016llx\n", f->name, (unsigned long long)bits(x), (unsigned long long)bits(f->f(x)));
    }
  }
  /* pow: special pairs, then n random pairs */
  double ys[] = {0.0, -0.0, 1.0, -1.0, 2.0, 3.0, -3.0, 0.5, -0.5, 1e-300, 0x1p-66, 0x1p63, 1e300, INFINITY, -INFINITY, NAN, from(0x7ff00000000007a2ULL), 1075.0, -1075.0};
  for (size_t i = 0; i < ns; i++)
    for (size_t j = 0; j < sizeof ys / sizeof ys[0]; j++)
      for (int sign = 0; sign < 2; sign++) {
        double x = sign ? -from(special[i]) : from(special[i]);
        printf("pow\t%016llx\t%016llx\t%016llx\n", (unsigned long long)bits(x), (unsigned long long)bits(ys[j]), (unsigned long long)bits(pow(x, ys[j])));
      }
  double plo[3] = {0, -4, 0.99}, phi[3] = {4, 4, 1.01}, ylo[3] = {-4, -1100, -1e-3}, yhi[3] = {4, 1100, 1e-3};
  for (int i = 0; i < 4 * n; i++) {
    double x = draw(plo, phi);
    double y = (rnd() % 4 == 0) ? (double)((int)(rnd() % 41) - 20) * 0.5 : draw(ylo, yhi);
    printf("pow\t%016llx\t%016llx\t%016llx\n", (unsigned long long)bits(x), (unsigned long long)bits(y), (unsigned long long)bits(pow(x, y)));
  }
  /* log10, added in 0.3.0 after everything else so that the lines above stay as they were */
  {
    const double lo[3] = {0, 0.9, 0}, hi[3] = {4, 1.1, 1e-300};
    for (size_t i = 0; i < ns; i++)
      for (int sign = 0; sign < 2; sign++) {
        double y = sign ? -from(special[i]) : from(special[i]);
        printf("log10\t%016llx\t%016llx\n", (unsigned long long)bits(y), (unsigned long long)bits(log10(y)));
      }
    for (int i = 0; i < n; i++) {
      double x = draw(lo, hi);
      printf("log10\t%016llx\t%016llx\n", (unsigned long long)bits(x), (unsigned long long)bits(log10(x)));
    }
  }
  /* acos, added in 0.5.0 after everything else so that the lines above stay as they were: the
     special values, the boundaries between its code paths with their neighbours, then n values */
  {
    const double lo[3] = {-1, -0.125, 0.96875}, hi[3] = {1, 0.125, 1};
    const uint64_t edge[] = {
      0x3c88000000000000ULL, 0x3fc0000000000000ULL, 0x3fd0000000000000ULL, 0x3fe0000000000000ULL,
      0x3fe8000000000000ULL, 0x3fed800000000000ULL, 0x3fee800000000000ULL, 0x3fef000000000000ULL,
      0x3ff0000000000000ULL,
    };
    for (size_t i = 0; i < ns; i++)
      for (int sign = 0; sign < 2; sign++) {
        double y = sign ? -from(special[i]) : from(special[i]);
        printf("acos\t%016llx\t%016llx\n", (unsigned long long)bits(y), (unsigned long long)bits(acos(y)));
      }
    for (size_t i = 0; i < sizeof edge / sizeof edge[0]; i++)
      for (int d = -2; d <= 2; d++)
        for (int sign = 0; sign < 2; sign++) {
          uint64_t b = (edge[i] + (uint64_t)(int64_t)d) | ((uint64_t)sign << 63);
          printf("acos\t%016llx\t%016llx\n", (unsigned long long)b, (unsigned long long)bits(acos(from(b))));
        }
    for (int i = 0; i < n; i++) {
      double x = draw(lo, hi);
      if (rnd() % 2) x = -x;
      printf("acos\t%016llx\t%016llx\n", (unsigned long long)bits(x), (unsigned long long)bits(acos(x)));
    }
  }
  return 0;
}
