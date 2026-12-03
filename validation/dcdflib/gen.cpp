/* The answer key of crates/dcdflib: the upper tail of the chi-square distribution with one
   degree of freedom, as GCTA 1.95.4 computes it (StatFunc::pchisq(x, 1), which calls
   DCDFLIB's cdfchi). make_key.sh fetches GCTA's own copy of DCDFLIB, checks it, builds this
   file with it as GCTA's release is built (-O3 -DNDEBUG, no -march: SSE2, no fused
   multiply-add) and writes the key. exp() is glibc 2.39's on a processor with FMA.
   Each line: x and the result, as bit patterns in hexadecimal.
   Inputs: special values, the boundaries between the code paths with their neighbours, then
   n values of each of several kinds from a fixed sequence. */
#include "dcdflib.cpp"
#include <stdint.h>
#include <string.h>

/* StatFunc::pchisq of GCTA's main/StatFunc.cpp, unchanged but for the class name. */
double pchisq(double x, double df) {
    if (x < 0) return -9;

    double p, q;
    int st = 0; // error variable
    int w = 1; // function variable
    double bnd = 1; // boundary function

    // NCP is set to 0
    cdfchi(&w, &p, &q, &x, &df, &st, &bnd);

    // Check status
    if (st != 0) return -9;

    // Return p-value
    return q;
}

static uint64_t s = 0x9e3779b97f4a7c15ULL;
static uint64_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
static double unit(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }
static double from(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static void out(double x) {
    volatile double v = x;
    printf("%016llx\t%016llx\n", (unsigned long long)bits(x), (unsigned long long)bits(pchisq(v, 1)));
}

static const uint64_t special[] = {
  0x0000000000000000ULL, 0x8000000000000000ULL, 0x7ff0000000000000ULL, 0xfff0000000000000ULL,
  0x7ff8000000000000ULL, 0xfff8000000000000ULL, 0x7ff00000000007a2ULL, 0x7ff80000000007a2ULL,
  0x0000000000000001ULL, 0x8000000000000001ULL, 0x000fffffffffffffULL, 0x0010000000000000ULL,
  0x7fefffffffffffffULL, 0xffefffffffffffffULL, 0x3ff0000000000000ULL, 0xbff0000000000000ULL,
};
/* x = 2 * a * a for the a where erf1 and erfc1 change path (0.5, 4, 5.6, 5.8, 100), where
   gratio changes from erf1 to erfc1 (x = 0.5), where exp(-x/2) underflows and where erfc1
   stops (x/2 > -exparg(1) = 708.38...), and some usual thresholds. */
static const double edge[] = {
  0.5, 32.0, 62.72, 67.28, 20000.0, 1416.0, 1416.7, 1416.76, 1416.77, 1416.78, 1417.0, 1418.0,
  1420.0, 1440.0, 1450.0, 1489.0, 1490.0, 1491.0, 1500.0, 1e-300, 1e-16, 1e-8, 1.0, 2.0, 3.841458820694124,
  6.634896601021213, 10.827566170662733, 29.716785, 100.0, 1000.0,
};

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 3000;
    for (unsigned i = 0; i < sizeof special / 8; i++) out(from(special[i]));
    for (unsigned i = 0; i < sizeof edge / 8; i++)
        for (int d = -8; d <= 8; d++) out(from(bits(edge[i]) + d));
    /* every x where the result is about to become 0: a fine grid over the last binade */
    for (int i = 0; i < n; i++) out(1400.0 + 100.0 * unit());
    for (int i = 0; i < n; i++) out(0.5 * unit());                 /* erf1, a <= 0.5 */
    for (int i = 0; i < n; i++) out(0.5 + 31.5 * unit());          /* erfc1, 0.5 < a <= 4 */
    for (int i = 0; i < n; i++) out(32.0 + 1400.0 * unit());       /* erfc1, a > 4 */
    for (int i = 0; i < n; i++) out(2000.0 * unit());
    for (int i = 0; i < n; i++) { double z = 40.0 * unit(); out(z * z); }     /* squared z */
    for (int i = 0; i < n; i++) out(from(rnd() % 0x4097700000000000ULL));     /* any exponent up to 1500 */
    for (int i = 0; i < n; i++) out(from(rnd() & 0x7fffffffffffffffULL));     /* any positive pattern */
    for (int i = 0; i < n / 10; i++) out(from(rnd()));                         /* any pattern */
    return 0;
}
