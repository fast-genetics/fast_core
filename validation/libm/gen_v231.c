// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_libm::v231 (crates/libm/tests/v231_fixture.tsv): log1p and hypot
// of glibc 2.31 as a static executable holds them, here the pinned executable of GEMMA
// 0.98.5. Run inside it:
//   bash validation/pinned_gemma/inject.sh validation/libm/gen_v231.c crates/libm/tests/v231_fixture.tsv
// A line is the function, its arguments and its result, as the bits of doubles.
#include "../pinned_gemma/inj.h"
extern double log1p(double), hypot(double, double);
// a double with random mantissa and sign and a binary exponent from lo to hi
static double re(int lo, int hi) {
    u64 u = next(), v = next();
    int e = lo + (int)(v % (u64)(hi - lo + 1));
    return bits_d((u & 0x800FFFFFFFFFFFFFULL) | ((u64)(e + 1023) << 52));
}
static void l1(double x) { fprintf(OUT, "log1p\t%016llx\t%016llx\n", d_bits(x), d_bits(log1p(x))); }
static void hy(double x, double y) { fprintf(OUT, "hypot\t%016llx\t%016llx\t%016llx\n", d_bits(x), d_bits(y), d_bits(hypot(x, y))); }
void entry(void) __attribute__((section(".text.entry")));
void entry(void) {
    inj_open();
    st = 0x2310ULL;
    static const u64 SP[] = {0, 0x8000000000000000ULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL, 0x7ff8000000000000ULL, 0x7ff4000000000000ULL,
                             1, 0x000fffffffffffffULL, 0x0010000000000000ULL, 0x7fefffffffffffffULL, 0xc000000000000000ULL, 0x3fda827a00000000ULL, 0xbfd2bec400000000ULL, 0x4340000000000000ULL};
    for (int i = 0; i < 16; i++) { l1(bits_d(SP[i])); for (int j = 0; j < 16; j++) hy(bits_d(SP[i]), bits_d(SP[j])); }
    for (int i = 0; i < 3000; i++) l1(re(-3, 1));
    for (int i = 0; i < 1500; i++) l1(-ru());
    for (int i = 0; i < 1500; i++) l1(re(-60, 60));
    for (int i = 0; i < 1000; i++) l1(re(-1074 + 52, 1023));
    for (int i = 0; i < 1000; i++) l1(bits_d(next()));
    for (int i = 0; i < 3000; i++) hy(re(-3, 3), re(-3, 3));
    for (int i = 0; i < 1500; i++) { double a = re(-900, 900); int e = (int)(next() % 131) - 65; hy(a, a * bits_d((u64)(e + 1023) << 52) * (1.0 + ru())); }
    for (int i = 0; i < 1500; i++) hy(re(-1022, 1023), re(-1022, 1023));
    for (int i = 0; i < 1000; i++) hy(bits_d(next() & 0x800fffffffffffffULL), re(-1074 + 52, -960));
    for (int i = 0; i < 1000; i++) hy(bits_d(next()), bits_d(next()));
    inj_close();
}
