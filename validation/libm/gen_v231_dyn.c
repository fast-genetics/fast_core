// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of the functions of glibc 2.31 as a program linked to the shared library
// calls them on x86-64 with FMA (crates/libm/tests/v231_dyn_fixture.tsv): atan, and log1p,
// expm1, exp, log, pow, sin, cos, lgamma, which the test compares with the functions the crate
// already has. Run where the C library is glibc 2.31 (the image of SAIGE 1.5.3 is Ubuntu
// 20.04):
//   cc -O1 -fno-builtin gen_v231_dyn.c -o gen -lm && ./gen [number of atan lines] > v231_dyn_fixture.tsv
// A line is the function, its arguments and its result, as the bits of doubles.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <gnu/libc-version.h>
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
static void f1(const char *name, double (*f)(double), double x) { printf("%s\t%016llx\t%016llx\n", name, d_bits(x), d_bits(f(x))); }
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 3000;
    if (strcmp(gnu_get_libc_version(), "2.31") != 0) { fprintf(stderr, "this is glibc %s, not 2.31\n", gnu_get_libc_version()); return 1; }
    st = 0x2311ULL;
    static const u64 SP[] = {0, 0x8000000000000000ULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000000ULL,
                             1, 0x000fffffffffffffULL, 0x0010000000000000ULL, 0x7fefffffffffffffULL, 0x3e40000000000000ULL, 0x3e3fffffffffffffULL, 0x3e52b5e34c5e3e9cULL,
                             0x3fb0000000000000ULL, 0x3fafffffffffffffULL, 0x3ff0000000000001ULL, 0x3fefffffffffffffULL, 0x43b0000000000000ULL, 0x43afffffffffffffULL, 0x4340000000000000ULL};
    for (unsigned i = 0; i < sizeof(SP) / 8; i++) f1("atan", atan, bits_d(SP[i]));
    for (long i = 0; i < n * 3 / 10; i++) f1("atan", atan, re(-4, 4));
    for (long i = 0; i < n * 2 / 10; i++) f1("atan", atan, re(-30, -5));
    for (long i = 0; i < n * 2 / 10; i++) f1("atan", atan, re(5, 62));
    for (long i = 0; i < n * 1 / 10; i++) f1("atan", atan, ru() * 2.0);
    for (long i = 0; i < n * 1 / 10; i++) f1("atan", atan, (double)(long)(next() % 512) / 256.0 + (ru() - 0.5) * 0x1p-30);
    for (long i = 0; i < n * 1 / 10; i++) f1("atan", atan, re(-1074 + 52, 1023));
    long m = n > 3000 ? n / 6 : 500;
    for (long i = 0; i < m; i++) f1("log1p", log1p, i % 3 == 0 ? -ru() : re(-40, 6));
    for (long i = 0; i < m; i++) f1("expm1", expm1, i % 3 == 0 ? re(-40, -1) : re(-3, 9));
    for (long i = 0; i < m; i++) f1("exp", exp, re(-10, 9));
    for (long i = 0; i < m; i++) { double x = re(-300, 300); f1("log", log, x < 0 ? -x : x); }
    for (long i = 0; i < m; i++) f1("sin", sin, re(-10, 20));
    for (long i = 0; i < m; i++) f1("cos", cos, re(-10, 20));
    for (long i = 0; i < m; i++) f1("lgamma", lgamma, i % 2 ? 1.0 + ru() * 4.25 : fabs(re(-8, 8)));
    for (long i = 0; i < m; i++) { double x = re(-20, 20), y = re(-3, 5); if (x < 0) x = -x; printf("pow\t%016llx\t%016llx\t%016llx\n", d_bits(x), d_bits(y), d_bits(pow(x, y))); }
    return 0;
}
