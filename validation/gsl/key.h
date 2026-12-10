// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// Shared by the key generators of fast_gsl::v26 (gen_*.c, run inside the pinned GEMMA binary
// by validation/pinned_gemma/inject.sh): the argument, the output of a case, and the inputs.
// crates/gsl/tests/common/mod.rs repeats the input generators.
//
// The argument is `<part>` or `<part>:full`. A case is one line,
//   <routine> <name=value ...> seed=<n> | <output words in hexadecimal>
// and without `:full` an output of more than 8 words is written as h:<FNV-1a hash of the words>,
// unless the generator wants the case whole (the grids of special values, where a result can be
// a NaN: the tests compare the sign of a NaN on x86-64 only).
#ifndef GSL_KEY_H
#define GSL_KEY_H
#include "../pinned_gemma/inj.h"
static int FULL = 0;
// set by a generator before emit() for a case that is written in full in every key
static int WHOLE = 0;
static char PART[64];
static void key_open(void) {
    const char *a = inj_open();
    int i = 0;
    while (a[i] && a[i] != ':' && i < 63) { PART[i] = a[i]; i++; }
    PART[i] = 0;
    FULL = a[i] == ':';
}
// the output words of a case
static u64 *W; static long NW = 0, CAPW = 0;
static void w(u64 x) {
    if (NW == CAPW) { long c = CAPW ? 2 * CAPW : 4096; u64 *n = malloc(c * 8); for (long i = 0; i < NW; i++) n[i] = W[i]; if (W) free(W); W = n; CAPW = c; }
    W[NW++] = x;
}
static void wd(double x) { w(d_bits(x)); }
static void wi(long x) { w((u64)x); }
static void emit(void) {
    if (!FULL && !WHOLE && NW > 8) {
        u64 h = 0xcbf29ce484222325ULL, c = 0xcbf29ce484222325ULL; int nan = 0;
        for (long i = 0; i < NW; i++) {
            u64 x = W[i];
            // a word that is a NaN as a double: its sign is the processor's (a negative whole
            // number is such a word too, and stays apart from every other one)
            u64 y = ((x >> 52) & 0x7ff) == 0x7ff && (x & 0xfffffffffffffULL) ? (nan = 1, x & 0x7fffffffffffffffULL) : x;
            for (int k = 0; k < 8; k++) { h ^= (x >> (8 * k)) & 0xff; h *= 0x100000001b3ULL; c ^= (y >> (8 * k)) & 0xff; c *= 0x100000001b3ULL; }
        }
        if (nan) fprintf(OUT, " h:%016llx n:%016llx\n", h, c); else fprintf(OUT, " h:%016llx\n", h);
    } else {
        for (long i = 0; i < NW; i++) fprintf(OUT, " %016llx", W[i]);
        fprintf(OUT, "\n");
    }
    NW = 0;
}
// a double with a random mantissa, a binary exponent drawn from lo..hi (-1074 gives the
// subnormals) and, with sign = 1, a random sign
static double rde(int lo, int hi, int sign) {
    u64 u = next(), v = next();
    int e = lo + (int)(v % (u64)(hi - lo + 1));
    u64 m = u & 0x000FFFFFFFFFFFFFULL, s = sign ? (u & 0x8000000000000000ULL) : 0;
    if (e < -1022) { int sh = -1022 - e; return bits_d(s | ((m | 0x0010000000000000ULL) >> sh)); }
    return bits_d(s | m | ((u64)(e + 1023) << 52));
}
// 2^k
static double p2(int k) { return bits_d((u64)(k + 1023) << 52); }
// rd() times 2^-(base + k), k drawn from 0..span-1 after the value
static double scaled(int base, int span) { double a = rd(); int k = (int)(next() % (u64)span); return a * p2(-k - base); }
// v or -v
static double pm(double v) { return (next() & 1) ? v : -v; }
// any 64 bits as a double
static double rany(void) { return bits_d(next()); }
#endif
