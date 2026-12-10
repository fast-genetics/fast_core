// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The maths functions of glibc 2.31 as the pinned GEMMA binary holds them, on seeded inputs:
// the key that shows that fast_libm (glibc 2.39) gives their bits, which fast_gsl::v26 rests
// on. Parts: libm_exp, libm_log, libm_pow, libm_log1p, libm_expm1, libm_sin, libm_sin_sse2.
// Each case is 2,048 inputs of one range.
#include "key.h"
extern double exp(double), log(double), pow(double, double), log1p(double), expm1(double);
// `sin` is an indirect function in the static binary: the processor chooses between
// __sin_fma (AVX2 and FMA, what inject.sh's machine runs), __sin_avx, __sin_fma4 and
// __sin_sse2. Two of them are keyed here by their own names.
extern double __sin_fma(double), __sin_sse2(double);
#define N 2048
// the input of range k, for the functions of one argument
static double in1(int k) {
    switch (k) {
    case 0: return rany();
    case 1: return rd();
    case 2: return rde(-1074, -1000, 1);
    case 3: return rde(900, 1023, 1);
    case 4: return 1.0 + scaled(4, 53);
    case 5: return rde(-60, 10, 1);
    case 6: return rde(-1022, 1023, 1);
    case 7: return scaled(4, 53);
    case 8: return rde(-1022, 1023, 0);
    default: { double a = (double)(long)(next() % 2001) - 1000.0; if (next() & 1) return a; return a + ru(); }
    }
}
static void one(const char *name, double (*f)(double)) {
    for (int k = 0; k < 10; k++) for (int rep = 0; rep < 16; rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) wd(f(in1(k)));
        fprintf(OUT, "%s range=%d n=%d seed=%llu |", name, k, N, s); emit();
    }
}
static void two(void) {
    for (int k = 0; k < 10; k++) for (int rep = 0; rep < 32; rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) {
            double x, y;
            switch (k) {
            case 0: x = rany(); y = rany(); break;
            case 1: x = rd(); y = rd(); break;
            case 2: x = rde(-8, 8, 0); y = rde(-8, 8, 1); break;
            case 3: x = 1.0 + scaled(4, 53); y = rde(0, 60, 1); break;
            case 4: x = rde(-1074, 1023, 0); y = rde(-10, 4, 1); break;
            case 5: x = rde(-8, 8, 1); y = (double)((long)(next() % 41) - 20); break;
            case 6: x = rde(-1074, 1023, 0); y = (next() & 1) ? -1.0 : (next() & 1 ? 0.5 : 2.0); break;
            case 7: x = rde(-300, 300, 0); y = rde(-3, 3, 1); break;
            case 8: x = ru(); y = rde(-6, 9, 0); break;
            default: x = rde(-3, 3, 0); y = rde(5, 11, 1); break;
            }
            wd(pow(x, y));
        }
        fprintf(OUT, "pow range=%d n=%d seed=%llu |", k, N, s); emit();
    }
}
void entry(void) {
    key_open();
    fprintf(OUT, "# glibc 2.31 in GEMMA 0.98.5 (static): %s\n", PART);
    if (streq(PART, "libm_exp")) one("exp", exp);
    if (streq(PART, "libm_log")) one("log", log);
    if (streq(PART, "libm_log1p")) one("log1p", log1p);
    if (streq(PART, "libm_expm1")) one("expm1", expm1);
    if (streq(PART, "libm_pow")) two();
    if (streq(PART, "libm_sin")) one("sin", __sin_fma);
    if (streq(PART, "libm_sin_sse2")) one("sin_sse2", __sin_sse2);
    inj_close();
}
