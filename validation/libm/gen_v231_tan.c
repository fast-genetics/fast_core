// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_libm::v231::tan and atan2 (crates/libm/tests/v231_tan_fixture.tsv):
// glibc 2.31 as a program linked to the shared library calls it on x86-64. Run where the C
// library is glibc 2.31 (the image of SAIGE 1.5.3 is Ubuntu 20.04):
//   cc -O1 -fno-builtin gen_v231_tan.c -o gen -lm && ./gen [scale] > v231_tan_fixture.tsv
// A line is the function, its arguments and its result, as the bits of doubles. "cct" is
// tan((0.5 - p) * pi) with p in the first column, the argument of tan in the second: the
// term of the Cauchy combination of p-values; "cdf" is atan2(1, x), the numerator of the
// upper tail of the Cauchy distribution as Boost computes it.
#include <gnu/libc-version.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
static u64 st;
static u64 next(void) {
    u64 z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double bits_d(u64 b) { double d; memcpy(&d, &b, 8); return d; }
static u64 d_bits(double d) { u64 b; memcpy(&b, &d, 8); return b; }
static double ru(void) { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
// a double with random mantissa and sign and a binary exponent from lo to hi
static double re(int lo, int hi) {
    u64 u = next(), v = next();
    int e = lo + (int)(v % (u64)(hi - lo + 1));
    return bits_d((u & 0x800FFFFFFFFFFFFFULL) | ((u64)(e + 1023) << 52));
}
static void t1(double x) { printf("tan\t%016llx\t%016llx\n", d_bits(x), d_bits(tan(x))); }
static void a2(const char *name, double y, double x) { printf("%s\t%016llx\t%016llx\t%016llx\n", name, d_bits(y), d_bits(x), d_bits(atan2(y, x))); }
static void cct(double p) { double a = (0.5 - p) * M_PI; printf("cct\t%016llx\t%016llx\t%016llx\n", d_bits(p), d_bits(a), d_bits(tan(a))); }
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 100;
    if (strcmp(gnu_get_libc_version(), "2.31") != 0) { fprintf(stderr, "this is glibc %s, not 2.31\n", gnu_get_libc_version()); return 1; }
    st = 0x7A2311ULL;
    static const u64 SP[] = {0, 0x8000000000000000ULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000000ULL,
                             1, 0x000fffffffffffffULL, 0x0010000000000000ULL, 0x7fefffffffffffffULL, 0xffefffffffffffffULL, 0x3e40000000000000ULL, 0x3e3fffffffffffffULL,
                             0x3e4b0a3d70a3d70aULL, 0x3ff921fb54442d18ULL, 0x3ff921fb54442d17ULL, 0x3ff921fb54442d19ULL, 0x400921fb54442d18ULL, 0x3fe921fb54442d18ULL,
                             0x7506ac5b262ca1ffULL /* 6381956970095103 * 2^797, the double nearest to a multiple of pi/2 */, 0x4002d97c7f3321d2ULL, 0x4340000000000000ULL};
    unsigned ns = sizeof(SP) / 8;
    for (unsigned i = 0; i < ns; i++) t1(bits_d(SP[i]));
    for (long i = 0; i < 6 * n; i++) t1(re(-4, 4));
    for (long i = 0; i < 3 * n; i++) t1(re(-30, -5));
    for (long i = 0; i < 4 * n; i++) t1(re(5, 70));
    for (long i = 0; i < 4 * n; i++) t1(re(71, 1023));
    for (long i = 0; i < 1 * n; i++) t1(re(-1074 + 52, -31));
    // near the multiples of pi/2, where the tangent is near zero or huge
    for (long i = 0; i < 3 * n; i++) { double k = (double)(long)(next() % 2000) - 1000.0; t1(k * M_PI_2 + (ru() - 0.5) * 0x1p-20); t1(k * M_PI_2 * (1.0 + (double)(long)(next() % 5 - 2) * 0x1p-52)); }
    for (long i = 0; i < 1 * n; i++) { double k = (double)(next() % 1000000000ULL); t1(k * M_PI_2); }
    // the terms of the Cauchy combination: p from 1e-300 to 1 - 1e-16
    static const double PS[] = {1e-300, 1e-200, 1e-100, 1e-50, 1e-20, 1e-17, 1e-16, 1.1e-16, 1e-15, 1e-12, 1e-8, 1e-4, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999999, 1.0 - 1e-10, 1.0 - 1e-15, 1.0 - 1e-16, 0x1.fffffffffffffp-1, 0.0, 1.0};
    for (unsigned i = 0; i < sizeof(PS) / 8; i++) cct(PS[i]);
    for (long i = 0; i < 6 * n; i++) cct(ru());
    for (long i = 0; i < 6 * n; i++) { double p = re(-1000, -1); cct(p < 0 ? -p : p); }
    for (long i = 0; i < 3 * n; i++) { double p = re(-60, -1); cct(1.0 - (p < 0 ? -p : p)); }
    for (long i = 0; i < 2 * n; i++) { double p = re(-60, -2); cct(0.5 + p); }
    // atan2
    for (unsigned i = 0; i < ns; i++) for (unsigned j = 0; j < ns; j++) a2("atan2", bits_d(SP[i]), bits_d(SP[j]));
    for (long i = 0; i < 6 * n; i++) a2("atan2", re(-4, 4), re(-4, 4));
    for (long i = 0; i < 4 * n; i++) a2("atan2", re(-40, 40), re(-40, 40));
    for (long i = 0; i < 4 * n; i++) a2("atan2", re(-1022, 1023), re(-1022, 1023));
    for (long i = 0; i < 2 * n; i++) a2("atan2", re(-1022, -900), re(100, 1023));
    for (long i = 0; i < 2 * n; i++) { double x = re(-3, 3); a2("atan2", x * (1.0 + (double)(long)(next() % 5 - 2) * 0x1p-52), x); }
    for (long i = 0; i < 2 * n; i++) { double x = re(20, 200), k = (double)(1 + next() % 4096); a2("atan2", k, x < 0 ? -x * k : x * k); }
    // the upper tail of the Cauchy distribution: atan2(1, x), for x up to 1e15 and beyond
    static const double XS[] = {0.0, 1.0, -1.0, 1e15, 1e16, -1e15, -1e16, 1e-300, 1e300, 0x1p27, 0x1p28, 0x1p30, 0x1p31, 0x1p52, 0x1p53, 3.0, 134217729.0};
    for (unsigned i = 0; i < sizeof(XS) / 8; i++) a2("cdf", 1.0, XS[i]);
    for (long i = 0; i < 8 * n; i++) a2("cdf", 1.0, re(-10, 50));
    for (long i = 0; i < 3 * n; i++) a2("cdf", 1.0, re(-60, 60));
    for (long i = 0; i < 3 * n; i++) { double x = (double)(1 + next() % 100000000ULL); a2("cdf", 1.0, i % 4 ? x : -x); }
    for (long i = 0; i < 2 * n; i++) a2("cdf", 1.0, re(-1022, 1023));
    return 0;
}
