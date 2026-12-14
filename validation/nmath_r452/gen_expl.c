// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_rlib::nmath::r452::expl (crates/rlib/tests/fixtures/r452_expl.tsv):
// expl of glibc 2.31 on x86-64, on the processor this runs on (the routine is x87 code around
// the instruction f2xm1). Run where the C library is glibc 2.31:
//   cc -O1 -fno-builtin gen_expl.c -o gen -lm && ./gen [lines] > r452_expl.tsv
// A line is the argument and the result, each as the 64-bit significand and the sign with the
// exponent of the x87 format, in hexadecimal.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gnu/libc-version.h>
typedef unsigned long long u64;
static u64 st = 0xE8B1ULL;
static u64 next(void) {
    u64 z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void put(long double x) {
    u64 m; unsigned short e;
    memcpy(&m, &x, 8); memcpy(&e, (char *)&x + 8, 2);
    printf("%016llx\t%04x", m, e);
}
static void one(long double x) { put(x); putchar('\t'); put(expl(x)); putchar('\n'); }
// a long double with a random 64-bit significand and sign and a binary exponent from lo to hi
static long double re(int lo, int hi, int dbl) {
    u64 m = next() | 0x8000000000000000ULL, v = next();
    if (dbl) m &= ~0x7ffULL;
    unsigned short e = (unsigned short)(16383 + lo + (int)(v % (u64)(hi - lo + 1))) | (unsigned short)((v >> 40 & 1) << 15);
    long double x = 0; memcpy(&x, &m, 8); memcpy((char *)&x + 8, &e, 2);
    return x;
}
int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 4000;
    if (strcmp(gnu_get_libc_version(), "2.31") != 0) { fprintf(stderr, "this is glibc %s, not 2.31\n", gnu_get_libc_version()); return 1; }
    long double sp[] = {0.0L, -0.0L, 1.0L, -1.0L, 0.5L, -40.0L, 40.0L, -708.0L, 709.0L, 11356.0L, -11355.0L, -11400.0L, 11400.0L, 1e-20L, -1e-20L, 1e-25L, 40000.0L, -40000.0L, INFINITY, -INFINITY};
    for (unsigned i = 0; i < sizeof sp / sizeof *sp; i++) one(sp[i]);
    for (long i = 0; i < n * 4 / 10; i++) { long double x = re(-30, 5, 1); one(x < 0 ? x : -x); }   // exp(-lambda), lambda a double below 40
    for (long i = 0; i < n * 2 / 10; i++) one(re(-10, 9, 0));
    for (long i = 0; i < n * 2 / 10; i++) one(re(-10, 9, 1));
    for (long i = 0; i < n * 1 / 10; i++) one(re(-70, -10, 0));
    for (long i = 0; i < n * 1 / 10; i++) one(re(9, 13, 0));
    return 0;
}
