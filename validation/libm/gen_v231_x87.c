// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_libm::v231::x87 (crates/libm/tests/v231_x87_<processor>.tsv): the
// long double functions of glibc 2.31 on x86-64 (expl, expm1l, logl, log1pl, powl), and the
// three x87 instructions under them (f2xm1, fyl2x, fyl2xp1), as the processor this runs on
// computes them. Those instructions are the processor's: two processors can return
// neighbouring values for the same argument, so the key is made on each kind of processor and
// its file is named after it. Run where the C library is glibc 2.31 (the image of SAIGE 1.5.3,
// container/original/saige_1.5.3.def):
//   cc -O1 -fno-builtin gen_v231_x87.c -o gen -lm && ./gen [random arguments per function] > v231_x87_<processor>.tsv
// A line is the function, its two arguments (the second 0 for a function of one) and the
// result, each as the 64-bit significand and the sign with the exponent of the x87 format, in
// hexadecimal. The arguments are the same on every processor (a fixed seed).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <gnu/libc-version.h>
typedef unsigned long long u64;
static u64 st = 0x5A1E87ULL;
static u64 next(void) {
    u64 z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static void put(long double x) {
    u64 m; unsigned short e;
    memcpy(&m, &x, 8); memcpy(&e, (char *)&x + 8, 2);
    printf("\t%016llx\t%04x", m, e);
}
static long double mk(u64 m, unsigned short se) { long double x = 0; memcpy(&x, &m, 8); memcpy((char *)&x + 8, &se, 2); return x; }
// a long double with a random 64-bit significand (or that of a double), a random sign or the
// one given (sg 0 random, 1 positive, -1 negative), and a binary exponent from lo to hi
static long double re(int lo, int hi, int dbl, int sg) {
    u64 m = next() | 0x8000000000000000ULL, v = next();
    if (dbl) m &= ~0x7ffULL;
    unsigned neg = sg == 0 ? (unsigned)(v >> 40 & 1) : sg < 0;
    unsigned short e = (unsigned short)(16383 + lo + (int)(v % (u64)(hi - lo + 1))) | (unsigned short)(neg << 15);
    return mk(m, e);
}
static long double f2xm1_(long double x) { long double r; __asm__("f2xm1" : "=t"(r) : "0"(x)); return r; }
static long double fyl2x_(long double x, long double y) { long double r; __asm__("fyl2x" : "=t"(r) : "0"(x), "u"(y) : "st(1)"); return r; }
static long double fyl2xp1_(long double x, long double y) { long double r; __asm__("fyl2xp1" : "=t"(r) : "0"(x), "u"(y) : "st(1)"); return r; }
static long double ln2(void) { long double r; __asm__("fldln2" : "=t"(r)); return r; }

static void one(const char *f, long double x, long double y) {
    long double r;
    if (!strcmp(f, "f2xm1")) r = f2xm1_(x);
    else if (!strcmp(f, "fyl2x")) r = fyl2x_(x, y);
    else if (!strcmp(f, "fyl2xp1")) r = fyl2xp1_(x, y);
    else if (!strcmp(f, "expl")) r = expl(x);
    else if (!strcmp(f, "expm1l")) r = expm1l(x);
    else if (!strcmp(f, "logl")) r = logl(x);
    else if (!strcmp(f, "log1pl")) r = log1pl(x);
    else r = powl(x, y);
    printf("%s", f); put(x); put(y); put(r); putchar('\n');
}

int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 600;
    if (strcmp(gnu_get_libc_version(), "2.31") != 0) { fprintf(stderr, "this is glibc %s, not 2.31\n", gnu_get_libc_version()); return 1; }
    const long double inf = INFINITY, nan = mk(0xC000000000000000ULL, 0x7fff), snan = mk(0xA000000000000000ULL, 0x7fff);
    const long double l2 = ln2(), lim = 0.29L, dlim = 0.29;
    long double up = 1.0L + 0x1p-63L, dn = 1.0L - 0x1p-64L;

    // the instructions, on arguments of their range
    for (int k = 1; k <= 80; k++) { one("f2xm1", ldexpl(1.0L, -k), 0); one("f2xm1", -ldexpl(1.0L, -k), 0); }
    one("f2xm1", 0.0L, 0); one("f2xm1", -0.0L, 0); one("f2xm1", 1.0L - 0x1p-64L, 0); one("f2xm1", -1.0L + 0x1p-64L, 0);
    for (long i = 0; i < n; i++) one("f2xm1", re(-12, -1, 0, 0), 0);
    for (long i = 0; i < n / 4; i++) one("f2xm1", re(-70, -13, 0, 0), 0);
    long double ys[] = {l2, 1.0L};
    for (int j = 0; j < 2; j++) {
        long double y = ys[j];
        long double xs[] = {1.0L, 2.0L, 0.5L, up, dn, 3.0L, 10.0L, 1e-300L, 1e300L, 0x1p-16000L, 0x1p16000L};
        for (unsigned i = 0; i < sizeof xs / sizeof *xs; i++) one("fyl2x", xs[i], y);
        for (long i = 0; i < n; i++) one("fyl2x", re(-3, 3, 0, 1), y);
        for (long i = 0; i < n / 4; i++) one("fyl2x", re(-1100, 1100, 1, 1), y);
        for (int k = 2; k <= 70; k++) { one("fyl2xp1", ldexpl(1.0L, -k), y); one("fyl2xp1", -ldexpl(1.0L, -k), y); }
        one("fyl2xp1", 0.0L, y); one("fyl2xp1", -0.0L, y); one("fyl2xp1", lim, y); one("fyl2xp1", -lim, y);
        for (long i = 0; i < n; i++) { long double x = re(-12, -2, 0, 0); if (fabsl(x) <= lim) one("fyl2xp1", x, y); }
        for (long i = 0; i < n / 4; i++) one("fyl2xp1", re(-80, -13, 0, 0), y);
    }
    for (long i = 0; i < n / 4; i++) one("fyl2x", re(-3, 3, 0, 1), re(-5, 5, 0, 0));

    // the functions: special arguments, then random ones
    long double sp[] = {0.0L, -0.0L, 1.0L, -1.0L, 2.0L, -2.0L, 0.5L, -0.5L, 3.0L, -3.0L, inf, -inf, nan, up, dn, -up,
        1.0L + dlim, 1.0L - dlim, 1.0L + lim, 1.0L - lim, nextafterl(1.0L + (long double)dlim, 0), nextafterl(1.0L - (long double)dlim, 2),
        lim, -lim, nextafterl(lim, 1), nextafterl(-lim, -1), 0x1p-64L, -0x1p-64L, 0x1p-65L, -0x1p-65L, 0x1p-80L, 0x1p64L, 0x1p65L, 0x1p66L,
        127.5L, -127.5L, 128.0L, -128.0L, 129.0L, -129.0L, 64.0L, -64.0L, 40.0L, -40.0L, 11356.0L, -11355.0L, 11400.0L, -11400.0L,
        0x1p-16000L, -0x1p-16000L, 0x1p16000L, mk(0x4000000000000000ULL, 0), 1e-20L, -1e-20L, 0.1L, -0.1L, 0.99L, -0.99L, -1.0L - 0x1p-63L};
    unsigned nsp = sizeof sp / sizeof *sp;
    for (unsigned i = 0; i < nsp; i++) { one("logl", sp[i], 0); one("log1pl", sp[i], 0); one("expl", sp[i], 0); one("expm1l", sp[i], 0); }
    for (long i = 0; i < n; i++) one("logl", re(-4, 4, 0, 1), 0);
    for (long i = 0; i < n / 2; i++) one("logl", 1.0L + re(-40, -2, 0, 0), 0);
    for (long i = 0; i < n / 4; i++) one("logl", re(-1100, 1100, 1, 1), 0);
    for (long i = 0; i < n; i++) one("log1pl", re(-12, -1, 0, 0), 0);
    for (long i = 0; i < n / 2; i++) one("log1pl", re(-2, 8, 0, 1), 0);
    for (long i = 0; i < n / 4; i++) one("log1pl", re(-70, -13, 0, 0), 0);
    for (long i = 0; i < n; i++) one("expl", re(-10, 6, 0, 0), 0);
    for (long i = 0; i < n / 4; i++) one("expl", re(-70, 13, 0, 0), 0);
    for (long i = 0; i < n; i++) one("expm1l", re(-12, 2, 0, 0), 0);
    for (long i = 0; i < n / 4; i++) one("expm1l", re(-66, 7, 0, 0), 0);
    long double px[] = {0.0L, -0.0L, 1.0L, -1.0L, 2.0L, -2.0L, 0.5L, -0.5L, 3.0L, inf, -inf, nan, snan, 1e-300L, 1e300L, up, dn};
    long double py[] = {0.0L, -0.0L, 1.0L, -1.0L, 2.0L, -2.0L, 3.0L, -3.0L, 4.0L, -4.0L, 0.5L, -0.5L, 1.5L, -1.5L, 25.0L, -7.0L,
        inf, -inf, nan, snan, 0x1p63L, -0x1p63L, 0x1p63L + 1.0L, 0x1p64L, -0x1p64L, 0x1p64L + 2.0L, 0x1p78L, -0x1p78L, 0x1p79L, -0x1p80L,
        0x1p-79L, -0x1p-79L, 0x1p-80L, -0x1p-90L, 1e5L, 12345.5L};
    for (unsigned i = 0; i < sizeof px / sizeof *px; i++)
        for (unsigned j = 0; j < sizeof py / sizeof *py; j++) one("powl", px[i], py[j]);
    for (long i = 0; i < n; i++) one("powl", re(-3, 3, 0, 1), re(-6, 6, 0, 0));
    for (long i = 0; i < n / 2; i++) one("powl", re(-3, 3, 0, 1), (long double)(long)(next() % 81) - 40.0L);
    for (long i = 0; i < n / 4; i++) one("powl", re(-1000, 1000, 1, 1), re(-12, 4, 1, 0));
    for (long i = 0; i < n / 4; i++) one("powl", re(-6, 6, 0, -1), (long double)(long)(next() % 41) - 20.0L);
    for (long i = 0; i < n / 8; i++) one("powl", re(-6, 6, 0, -1), re(-4, 4, 0, 0));
    return 0;
}
