// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039::stemr: LAPACK 3.9.0's symmetric tridiagonal
// eigensolvers (dstemr with its call tree, dsterf, dstebz, dstein) as the pinned GEMMA
// binary holds them (validation/pinned_gemma/inject.sh runs this file inside it).
//
//   <routine> <name=value ...> | <output words in hexadecimal>     or     | h:<hash> for long outputs
//
// The argument is the routine, or full:<routine> for a key with every word. The inputs
// are made from the seed by the generators below, which crates/openblas/tests/v039_stemr.rs
// repeats operation for operation (they use +, -, *, / and the square root only).
#include "../pinned_gemma/inj.h"
extern double sqrt(double);
extern double log(double);
extern double dlamch_(char *, int);
extern int ilaenv_(int *, char *, char *, int *, int *, int *, int *, int, int);
extern void dlasrt_(char *, int *, double *, int *, int);
extern void dlae2_(double *, double *, double *, double *, double *);
extern void dlaev2_(double *, double *, double *, double *, double *, double *, double *);
extern double dlapy2_(double *, double *);
extern double dlanst_(char *, int *, double *, double *, int);
extern void dlarnv_(int *, int *, int *, double *);
extern void dlasq2_(int *, double *, int *);
extern void dlarra_(int *, double *, double *, double *, double *, double *, int *, int *, int *);
extern void dlarrc_(char *, int *, double *, double *, double *, double *, double *, int *, int *, int *, int *, int);
extern void dlarrk_(int *, int *, double *, double *, double *, double *, double *, double *, double *, double *, int *);
extern void dlarrr_(int *, double *, double *, int *);
extern int dlaneg_(int *, double *, double *, double *, double *, int *);
extern void dlarre_(char *, int *, double *, double *, int *, int *, double *, double *, double *, double *, double *, double *, int *, int *, int *, double *, double *, double *, int *, int *, double *, double *, double *, int *, int *, int);
extern void dlarrb_(int *, double *, double *, int *, int *, double *, double *, int *, double *, double *, double *, double *, int *, double *, double *, int *, int *);
extern void dlarrj_(int *, double *, double *, int *, int *, double *, int *, double *, double *, double *, int *, double *, double *, int *);
extern void dlarrf_(int *, double *, double *, double *, int *, int *, double *, double *, double *, double *, double *, double *, double *, double *, double *, double *, double *, int *);
extern void dlar1v_(int *, int *, int *, double *, double *, double *, double *, double *, double *, double *, double *, int *, int *, double *, double *, int *, int *, double *, double *, double *, double *);
extern void dlarrv_(int *, double *, double *, double *, double *, double *, int *, int *, int *, int *, double *, double *, double *, double *, double *, double *, int *, int *, double *, double *, int *, int *, double *, int *, int *);
extern void dstemr_(char *, char *, int *, double *, double *, double *, double *, int *, int *, int *, double *, double *, int *, int *, int *, int *, double *, int *, int *, int *, int *, int, int);
extern void dsterf_(int *, double *, double *, int *);
extern void dstebz_(char *, char *, int *, double *, double *, int *, int *, double *, double *, double *, int *, int *, double *, int *, int *, double *, int *, int *, int, int);
extern void dstein_(int *, double *, double *, int *, double *, int *, int *, double *, int *, double *, int *, int *, int *);
extern void dlaebz_(int *, int *, int *, int *, int *, int *, double *, double *, double *, double *, double *, double *, int *, double *, double *, int *, int *, double *, int *, int *);
extern void dlagtf_(int *, double *, double *, double *, double *, double *, double *, int *, int *);
extern void dlagts_(int *, int *, double *, double *, double *, double *, int *, double *, double *, int *);
extern double cblas_dasum(int, const double *, int);
extern size_t cblas_idamax(int, const double *, int);

static int full = 0;
// the output of a case: words, written in full or as a hash
static u64 *ob; static long on, ocap;
static void o_reset(void) { on = 0; }
static void o_w(u64 w) { if (on == ocap) { long nc = ocap ? 2 * ocap : 1024; u64 *nb = malloc(nc * 8); for (long i = 0; i < on; i++) nb[i] = ob[i]; if (ob) free(ob); ob = nb; ocap = nc; } ob[on++] = w; }
static void o_d(const double *x, long n) { for (long i = 0; i < n; i++) o_w(d_bits(x[i])); }
static void o_i(const int *x, long n) { for (long i = 0; i < n; i++) o_w((u64)(long long)x[i]); }
static void o_1(double x) { o_w(d_bits(x)); }
static void o_n(long x) { o_w((u64)x); }
static void o_end(void) {
    if (!full && on > 6) {
        u64 h = 0xcbf29ce484222325ULL, c = 0xcbf29ce484222325ULL; int nan = 0;
        for (long i = 0; i < on; i++) {
            u64 x = ob[i];
            // a word that is a NaN as a double: its sign is the processor's (a negative whole
            // number is such a word too, and stays apart from every other one)
            u64 y = ((x >> 52) & 0x7ff) == 0x7ff && (x & 0xfffffffffffffULL) ? (nan = 1, x & 0x7fffffffffffffffULL) : x;
            for (int k = 0; k < 8; k++) { h ^= (x >> (8 * k)) & 0xff; h *= 0x100000001b3ULL; c ^= (y >> (8 * k)) & 0xff; c *= 0x100000001b3ULL; }
        }
        if (nan) fprintf(OUT, " h:%016llx n:%016llx\n", h, c); else fprintf(OUT, " h:%016llx\n", h);
    } else { for (long i = 0; i < on; i++) fprintf(OUT, " %016llx", ob[i]); fprintf(OUT, "\n"); }
}
static double *al(long n) { double *p = malloc((n > 0 ? n : 1) * 8); for (long i = 0; i < n; i++) p[i] = 0.0; return p; }
static int *ali(long n) { int *p = malloc((n > 0 ? n : 1) * 4); for (long i = 0; i < n; i++) p[i] = 0; return p; }
static double dabs(double x) { return x < 0 ? -x : x; }
static double pw2(int k) { double x = 1.0; while (k > 0) { x *= 2.0; k--; } while (k < 0) { x *= 0.5; k++; } return x; }

// Householder reduction of the symmetric matrix a (n by n, both triangles) to tridiagonal form
static void tridiag(double *a, int n, double *d, double *e) {
    double *v = al(n), *p = al(n);
    for (int k = 0; k < n - 1; k++) {
        double s = 0.0;
        for (int i = k + 1; i < n; i++) s += a[(long)i * n + k] * a[(long)i * n + k];
        double x0 = a[(long)(k + 1) * n + k];
        double alpha = x0 > 0.0 ? -sqrt(s) : sqrt(s);
        d[k] = a[(long)k * n + k];
        e[k] = alpha;
        if (s == 0.0) continue;
        for (int i = k + 1; i < n; i++) v[i] = a[(long)i * n + k];
        v[k + 1] = x0 - alpha;
        double beta = 0.0;
        for (int i = k + 1; i < n; i++) beta += v[i] * v[i];
        if (beta == 0.0) continue;
        double c = 2.0 / beta;
        for (int i = k + 1; i < n; i++) { double t = 0.0; for (int j = k + 1; j < n; j++) t += a[(long)i * n + j] * v[j]; p[i] = c * t; }
        double kk = 0.0;
        for (int i = k + 1; i < n; i++) kk += v[i] * p[i];
        kk = kk / beta;
        for (int i = k + 1; i < n; i++) p[i] = p[i] - kk * v[i];
        for (int i = k + 1; i < n; i++) for (int j = k + 1; j < n; j++) a[(long)i * n + j] = a[(long)i * n + j] - v[i] * p[j] - p[i] * v[j];
    }
    d[n - 1] = a[(long)(n - 1) * n + (n - 1)];
    e[n - 1] = 0.0;
    free(v); free(p);
}

// a genetic relationship matrix: p variants with allele frequencies between 0.05 and 0.95,
// genotypes 0, 1, 2, each variant centred; K = X X' / p
static void grm(double *a, int n, int p) {
    double *x = al((long)n * p);
    for (int j = 0; j < p; j++) {
        double f = 0.05 + 0.9 * ru(), s = 0.0;
        for (int i = 0; i < n; i++) { double g = (ru() < f ? 1.0 : 0.0) + (ru() < f ? 1.0 : 0.0); x[(long)i * p + j] = g; s += g; }
        double mean = s / (double)n;
        for (int i = 0; i < n; i++) x[(long)i * p + j] -= mean;
    }
    for (int i = 0; i < n; i++) for (int k = 0; k <= i; k++) {
        double s = 0.0;
        for (int j = 0; j < p; j++) s += x[(long)i * p + j] * x[(long)k * p + j];
        s = s / (double)p;
        a[(long)i * n + k] = s; a[(long)k * n + i] = s;
    }
    free(x);
}

// shift * I + a sum of r terms c u u' with c = 100, 25, 6.25, ...
static void lowrank(double *a, int n, int r, double shift) {
    double *u = al(n);
    for (long i = 0; i < (long)n * n; i++) a[i] = 0.0;
    for (int i = 0; i < n; i++) a[(long)i * n + i] = shift;
    double c = 100.0;
    for (int t = 0; t < r; t++) {
        for (int i = 0; i < n; i++) u[i] = ru() - 0.5;
        for (int i = 0; i < n; i++) for (int k = 0; k <= i; k++) { double s = a[(long)i * n + k] + c * u[i] * u[k]; a[(long)i * n + k] = s; a[(long)k * n + i] = s; }
        c = c * 0.25;
    }
    free(u);
}

#define NKIND 23
#define DENSE(k) ((k) >= 11 && (k) <= 14)
// the tridiagonal matrix of a kind: d[0..n), e[0..n) with e[n-1] = 0
static void tri(int kind, int n, double *d, double *e) {
    int i;
    if (kind == 0 || kind == 9 || kind == 10) {
        double sc = kind == 9 ? pw2(600) : (kind == 10 ? pw2(-600) : 1.0);
        for (i = 0; i < n; i++) d[i] = rd() * sc;
        for (i = 0; i < n; i++) e[i] = rd() * sc;
    } else if (kind == 1) {
        for (i = 0; i < n; i++) d[i] = ru();
        for (i = 0; i < n; i++) e[i] = ru() * 0.25;
    } else if (kind == 2 || kind == 3) {
        double x = 1.0;
        for (i = 0; i < n; i++) { d[i] = x; x = x * 0.6; }
        for (i = 0; i + 1 < n; i++) e[i] = sqrt(d[i] * d[i + 1]) * 0.3 * ru();
        if (kind == 3) {
            for (i = 0; i < n / 2; i++) { double t = d[i]; d[i] = d[n - 1 - i]; d[n - 1 - i] = t; }
            for (i = 0; i < (n - 1) / 2; i++) { double t = e[i]; e[i] = e[n - 2 - i]; e[n - 2 - i] = t; }
        }
    } else if (kind == 4) {
        for (i = 0; i < n; i++) { d[i] = dabs((double)i - 0.5 * (double)(n - 1)); e[i] = 1.0; }
    } else if (kind == 5) {
        static const int G[4] = {-10, -26, -40, -52};
        double glue = pw2(G[next() % 4]);
        for (i = 0; i < n; i++) { int r = i % 21; d[i] = dabs((double)r - 10.0); e[i] = r == 20 ? glue : 1.0; }
    } else if (kind == 6) {
        for (i = 0; i < n; i++) { d[i] = 2.0; e[i] = 1.0; }
    } else if (kind == 7) {
        static const int G[4] = {-20, -30, -45, -60};
        double c = 1.0 + ru(), t = pw2(G[next() % 4]);
        for (i = 0; i < n; i++) { d[i] = c; e[i] = ru() * t; }
    } else if (kind == 8) {
        for (i = 0; i < n; i++) d[i] = rd();
        for (i = 0; i < n; i++) { e[i] = rd(); if (next() % 4 == 0) e[i] = 0.0; }
    } else if (DENSE(kind)) {
        double *a = al((long)n * n);
        if (kind == 11) grm(a, n, 3 * n);
        else if (kind == 12) grm(a, n, n / 2 + 1);
        else if (kind == 13) lowrank(a, n, 3, 1.0);
        else lowrank(a, n, 4, 0.0);
        tridiag(a, n, d, e);
        free(a);
    } else if (kind == 15) {
        int rep = (int)(next() % 2);
        for (i = 0; i < n; i++) { d[i] = rep ? (double)(next() % 3) : rd(); e[i] = 0.0; }
    } else if (kind == 16) {
        for (i = 0; i < n; i++) { d[i] = 1.0 + (double)i * pw2(-50) * (double)(next() % 8); e[i] = ru() * pw2(-17); }
    } else if (kind == 17) {
        for (i = 0; i < n; i++) { d[i] = 1.0 + ru(); e[i] = 0.2 * ru(); }
    } else if (kind == 18) {
        for (i = 0; i < n; i++) { d[i] = -(1.0 + ru()); e[i] = 0.2 * (ru() - 0.5); }
    } else if (kind == 19) {
        for (i = 0; i < n; i++) { d[i] = (double)(next() % 3); e[i] = (double)(next() % 2); }
    } else if (kind == 20) {
        for (i = 0; i < n; i++) { d[i] = 0.0; e[i] = 0.0; }
    } else if (kind == 21) {
        // a few large eigenvalues, a bulk near 1 and a cluster at zero, in blocks
        for (i = 0; i < n; i++) { int w = i % 3; d[i] = w == 0 ? 1.0 + pw2(-30) * ru() : (w == 1 ? pw2(-45) * ru() : 50.0 * ru()); e[i] = pw2(-12) * ru(); }
    } else {
        // 22: the 1-2-1 matrix scaled down, and a block of zeros in the middle
        for (i = 0; i < n; i++) { d[i] = (i > n / 3 && i < n / 2) ? 0.0 : 2.0 * pw2(-8); e[i] = (i > n / 3 && i < n / 2) ? 0.0 : pw2(-8); }
    }
    if (n > 0) e[n - 1] = 0.0;
}

static const int SIZES[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 40, 47, 50, 63, 64, 65, 77, 100, 127, 128, 129, 130, 150, 200, 256, 257, 300, 400, 513, 1000, 2000};
#define NSIZES (int)(sizeof(SIZES) / sizeof(SIZES[0]))
// sizes left out of the cases of the leaf routines, to keep the committed key small
#define THIN(n) ((n) > 8 && (n) < 34 && (n) % 4)
// whether a kind is run at a size, and how often
static int reps(int kind, int n) {
    if (DENSE(kind) && n > 300) return (kind == 12 && n == 400) ? 1 : 0;
    if (n >= 1000) return (kind == 0 || kind == 5 || kind == 6 || kind == 17 || kind == 21) ? 1 : 0;
    return n <= 34 ? 2 : 1;
}

static void consts(void) {
    const char *c = "ESPBOUNRML";
    for (int i = 0; c[i]; i++) { char ch = c[i]; double v = dlamch_(&ch, 1); fprintf(OUT, "dlamch c=%c |", ch); pd(&v, 1); fprintf(OUT, "\n"); }
    int i10 = 10, i11 = 11, a = 1, b = 2, cc = 3, dd = 4;
    int r10 = ilaenv_(&i10, "DLASQ2", "N", &a, &b, &cc, &dd, 6, 1), r11 = ilaenv_(&i11, "DLASQ2", "N", &a, &b, &cc, &dd, 6, 1);
    fprintf(OUT, "ilaenv ispec=10 | %016llx\nilaenv ispec=11 | %016llx\n", (u64)r10, (u64)r11);
    int i1 = 1, m1 = -1, nn = 100, nb = ilaenv_(&i1, "DSTEBZ", " ", &nn, &m1, &m1, &m1, 6, 1);
    fprintf(OUT, "ilaenv ispec=1 | %016llx\n", (u64)nb);
    for (int n = 1; n <= 300; n++) { double v = log((double)n); fprintf(OUT, "log kind=int n=%d |", n); pd(&v, 1); fprintf(OUT, "\n"); }
    fresh();
    for (int i = 0; i < 2000; i++) {
        // the arguments of the bisection routines: a pivot threshold, and a spectral diameter plus it
        u64 u = next(); double x = bits_d((u & 0x000FFFFFFFFFFFFFULL) | ((u64)(1 + (u >> 53) % 2045) << 52));
        if (i % 3 == 0) x = bits_d(d_bits(2.2250738585072014e-308) + (u >> 40) % 4096 * (i % 2 ? 1 : 1ULL << 40));
        double v = log(x);
        fprintf(OUT, "log kind=bits x=%016llx |", d_bits(x)); pd(&v, 1); fprintf(OUT, "\n");
    }
}

static void small(const char *w) {
    if (streq(w, "dlasrt")) for (int n = 0; n <= 130; n++) for (int v = 0; v < 4; v++) {
        if (n > 70 && n % 7) continue;
        u64 s = fresh(); double *x = al(n); int info;
        for (int i = 0; i < n; i++) x[i] = v < 2 ? rd() : (double)((long)(next() % 7) - 3);
        char id = v % 2 ? 'I' : 'D';
        dlasrt_(&id, &n, x, &info, 1);
        fprintf(OUT, "dlasrt id=%c n=%d variant=%d seed=%llu |", id, n, v, s); o_reset(); o_d(x, n); o_end(); free(x);
    }
    if (streq(w, "dlae2")) for (int v = 0; v < 12; v++) for (int r = 0; r < 60; r++) {
        u64 s = fresh(); double a = rd(), b = rd(), c = rd(), rt1, rt2, cs, sn;
        if (v == 1) b = 0.0; if (v == 2) c = a; if (v == 3) c = -a; if (v == 4) { a = 0.0; c = 0.0; } if (v == 5) b = b * pw2(-60);
        if (v == 6) { a = a * pw2(500); c = c * pw2(500); } if (v == 7) { b = b * pw2(-600); a = a * pw2(-600); c = c * pw2(-600); } if (v == 8) { a = 0.0; b = 0.0; c = 0.0; }
        if (v == 9) { c = a; b = b * pw2(-30); } if (v == 10) a = 0.0; if (v == 11) { c = a + b + b; }
        dlae2_(&a, &b, &c, &rt1, &rt2);
        fprintf(OUT, "dlae2 variant=%d seed=%llu |", v, s); o_reset(); o_1(rt1); o_1(rt2); o_end();
        dlaev2_(&a, &b, &c, &rt1, &rt2, &cs, &sn);
        fprintf(OUT, "dlaev2 variant=%d seed=%llu |", v, s); o_reset(); o_1(rt1); o_1(rt2); o_1(cs); o_1(sn); o_end();
    }
    if (streq(w, "dlapy2")) for (int v = 0; v < 8; v++) for (int r = 0; r < 40; r++) {
        u64 s = fresh(); double x = rd(), y = rd();
        if (v == 1) y = 0.0; if (v == 2) x = 0.0; if (v == 3) y = 1.0; if (v == 4) x = x * pw2(600); if (v == 5) { x = x * pw2(-700); y = y * pw2(-700); }
        if (v == 6) x = bits_d(0x7ff8000000000000ULL); if (v == 7) y = bits_d(0x7ff0000000000000ULL);
        double p = dlapy2_(&x, &y);
        fprintf(OUT, "dlapy2 variant=%d seed=%llu |", v, s); pd(&p, 1); fprintf(OUT, "\n");
    }
    if (streq(w, "dlanst")) for (int k = 0; k < NKIND; k++) for (int a = 0; a < 44; a += 3) {
        if (DENSE(k)) continue;
        int n = SIZES[a]; u64 s = fresh(); double *d = al(n), *e = al(n); tri(k, n, d, e);
        if (a % 2 && n > 2) d[n / 2] = bits_d(0x7ff8000000000000ULL);
        char nm = 'M'; double p = dlanst_(&nm, &n, d, e, 1);
        fprintf(OUT, "dlanst kind=%d n=%d nan=%d seed=%llu |", k, n, a % 2, s); pd(&p, 1); fprintf(OUT, "\n"); free(d); free(e);
    }
    if (streq(w, "dlarnv")) for (int n = 1; n <= 700; n += (n < 140 ? 1 : 37)) for (int v = 0; v < 3; v++) {
        u64 s = fresh(); int is[4] = {1, 1, 1, 1}, idist = 1 + v % 2;
        if (v == 2) { is[0] = (int)(next() % 4096); is[1] = (int)(next() % 4096); is[2] = (int)(next() % 4096); is[3] = (int)(next() % 2048) * 2 + 1; }
        double *x = al(n); dlarnv_(&idist, is, &n, x);
        fprintf(OUT, "dlarnv idist=%d n=%d variant=%d seed=%llu |", idist, n, v, s); o_reset(); o_i(is, 4); o_d(x, n); o_end(); free(x);
    }
}

// a qd array for dlasq2: 2n-1 numbers that are not negative
static void lasq2(void) {
    for (int v = 0; v < 9; v++) for (int a = 0; a < NSIZES; a++) for (int r = 0; r < 3; r++) {
        int n = SIZES[a]; if (n > 513 || (n > 34 && r > 0)) continue;
        u64 s = fresh(); double *z = al(4L * n + 8); int info;
        for (int i = 0; i < 2 * n - 1; i++) {
            double x = dabs(rd());
            if (v == 1) x = ru();
            if (v == 2) x = (i % 2) ? x * pw2(-40) : x;
            if (v == 3) x = (i % 2) ? x * pw2(-110) : 1.0 + ru() * pw2(-20);
            if (v == 4) x = (i % 2) ? ((next() % 5 == 0) ? 0.0 : x) : x;
            if (v == 5) x = (i % 2) ? 0.0 : x;
            if (v == 6) x = x * pw2(-300) * ((i / 2) % 7 == 3 ? pw2(-200) : 1.0);
            if (v == 7) x = (i % 2) ? x : ((next() % 6 == 0) ? 0.0 : x);
            if (v == 8) x = (double)(next() % 3);
            z[i] = x;
        }
        dlasq2_(&n, z, &info);
        fprintf(OUT, "dlasq2 variant=%d n=%d seed=%llu |", v, n, s); o_reset(); o_n(info);
        if (info == 0) { o_d(z, n); if (n > 2) o_d(z + 2 * n, 5); } else o_d(z, 2 * n);
        o_end(); free(z);
    }
}

// the state after dlarre on a tridiagonal matrix
typedef struct { int n, info, nsplit, m; double vl, vu, pivmin, *d, *e, *e2, *w, *werr, *wgap, *gers, *work; int *isplit, *iblock, *indexw, *iwork; } Rep;
static void rep_make(Rep *q, int kind, int n, int neg) {
    q->n = n; q->d = al(n); q->e = al(n); q->e2 = al(n); q->w = al(n); q->werr = al(n); q->wgap = al(n); q->gers = al(2L * n); q->work = al(12L * n);
    q->isplit = ali(n); q->iblock = ali(n); q->indexw = ali(n); q->iwork = ali(7L * n);
    tri(kind, n, q->d, q->e);
    for (int i = 0; i + 1 < n; i++) q->e2[i] = q->e[i] * q->e[i];
    double eps = 2.220446049250313e-16, rtol1 = sqrt(eps), rtol2 = sqrt(eps) * 5.0e-3, spltol = neg ? -eps : eps; int il = 0, iu = 0; char range = 'A';
    q->vl = 0.0; q->vu = 0.0; q->nsplit = 0; q->m = 0; q->pivmin = 0.0;
    dlarre_(&range, &n, &q->vl, &q->vu, &il, &iu, q->d, q->e, q->e2, &rtol1, &rtol2, &spltol, &q->nsplit, q->isplit, &q->m, q->w, q->werr, q->wgap, q->iblock, q->indexw, q->gers, &q->pivmin, q->work, q->iwork, &q->info, 1);
}
static void rep_free(Rep *q) { free(q->d); free(q->e); free(q->e2); free(q->w); free(q->werr); free(q->wgap); free(q->gers); free(q->work); free(q->isplit); free(q->iblock); free(q->indexw); free(q->iwork); }
static int leaf_kind(int k) { return k != 9 && k != 10; }

static void larre(const char *w) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) for (int neg = 0; neg < 2; neg++) {
        int n = SIZES[a]; if (!leaf_kind(k) || !reps(k, n) || n > 513) continue;
        if (!streq(w, "dlarre") && (n < 3 || n > 300)) continue;
        if (!streq(w, "dlarre") && !streq(w, "dlarrv") && THIN(n)) continue;
        u64 s = fresh(); Rep q; rep_make(&q, k, n, neg);
        if (streq(w, "dlarre")) {
            fprintf(OUT, "dlarre kind=%d n=%d neg=%d seed=%llu |", k, n, neg, s); o_reset(); o_n(q.info);
            if (q.info == 0) { o_n(q.nsplit); o_n(q.m); o_1(q.vl); o_1(q.vu); o_1(q.pivmin); o_i(q.isplit, q.nsplit); o_d(q.w, q.m); o_d(q.werr, q.m); o_d(q.wgap, q.m); o_i(q.iblock, q.m); o_i(q.indexw, q.m); o_d(q.gers, 2L * n); o_d(q.d, n); o_d(q.e, n); o_d(q.e2, n - 1); }
            o_end();
        } else if (q.info == 0 && streq(w, "dlarrv")) {
            double minrgp = 1.0e-3, eps = 2.220446049250313e-16, rtol1 = sqrt(eps), rtol2 = sqrt(eps) * 5.0e-3; int one = 1, info, ldz = n;
            double *z = al((long)n * n), *work = al(12L * n); int *isuppz = ali(2L * n), *iwork = ali(7L * n);
            dlarrv_(&n, &q.vl, &q.vu, q.d, q.e, &q.pivmin, q.isplit, &q.m, &one, &q.m, &minrgp, &rtol1, &rtol2, q.w, q.werr, q.wgap, q.iblock, q.indexw, q.gers, z, &ldz, isuppz, work, iwork, &info);
            fprintf(OUT, "dlarrv kind=%d n=%d neg=%d seed=%llu |", k, n, neg, s); o_reset(); o_n(info);
            if (info == 0) { o_d(q.w, q.m); o_d(q.werr, q.m); o_d(q.wgap, q.m); o_i(isuppz, 2L * q.m); o_d(z, (long)n * q.m); o_d(q.d, n); o_d(q.e, n); }
            o_end(); free(z); free(work); free(isuppz); free(iwork);
        } else if (q.info == 0 && q.isplit[0] >= 2) {
            // the first block, when it has more than one row
            int in = q.isplit[0], info;
            double *ld = al(in), *lld = al(in), gl = q.gers[0], gu = q.gers[1];
            for (int i = 0; i + 1 < in; i++) { ld[i] = q.d[i] * q.e[i]; lld[i] = ld[i] * q.e[i]; }
            for (int i = 1; i < in; i++) { if (q.gers[2 * i] < gl) gl = q.gers[2 * i]; if (q.gers[2 * i + 1] > gu) gu = q.gers[2 * i + 1]; }
            double spdiam = gu - gl;
            // dlarrb with an error bound of 0 would not end in the original
            if (streq(w, "dlarrb")) for (int v = 0; v < 3; v++) {
                double *ww = al(in), *we = al(in), *wg = al(in), *work = al(2L * in); int *iwork = ali(2L * in);
                for (int i = 0; i < in; i++) { ww[i] = q.w[i]; we[i] = q.werr[i]; wg[i] = q.wgap[i]; if (v == 1) we[i] = dabs(ww[i]) * pw2(-12) + pw2(-40) * spdiam; if (we[i] == 0.0) we[i] = q.pivmin; }
                double rtol1 = v == 0 ? pw2(-26) : (v == 1 ? pw2(-20) : 0.0), rtol2 = v == 0 ? pw2(-34) : (v == 1 ? pw2(-30) : pw2(-51));
                int ifirst = v == 2 ? 1 + in / 3 : 1, ilast = v == 2 ? in - in / 4 : in, offset = 0, twist = v == 1 ? 1 + in / 2 : in;
                dlarrb_(&in, q.d, lld, &ifirst, &ilast, &rtol1, &rtol2, &offset, ww, wg, we, work, iwork, &q.pivmin, &spdiam, &twist, &info);
                fprintf(OUT, "dlarrb kind=%d n=%d neg=%d variant=%d seed=%llu |", k, n, neg, v, s); o_reset(); o_d(ww, in); o_d(we, in); o_d(wg, in); o_end();
                free(ww); free(we); free(wg); free(work); free(iwork);
            }
            if (streq(w, "dlarrf")) for (int v = 0; v < 3; v++) {
                int clstrt = v == 0 ? 1 : 1 + in / 3, clend = v == 0 ? in : (v == 1 ? clstrt + 1 : clstrt + in / 4 + 1);
                if (clend > in) clend = in; if (clend <= clstrt) continue;
                double *dplus = al(in), *lplus = al(in), *work = al(2L * in), sigma = 0.0;
                double clgapl = clstrt == 1 ? spdiam * pw2(-10) : q.wgap[clstrt - 2], clgapr = q.wgap[clend - 1];
                dlarrf_(&in, q.d, q.e, ld, &clstrt, &clend, q.w, q.wgap, q.werr, &spdiam, &clgapl, &clgapr, &q.pivmin, &sigma, dplus, lplus, work, &info);
                fprintf(OUT, "dlarrf kind=%d n=%d neg=%d variant=%d seed=%llu |", k, n, neg, v, s); o_reset(); o_n(info);
                if (info == 0) { o_1(sigma); o_d(dplus, in); o_d(lplus, in - 1); }
                o_end(); free(dplus); free(lplus); free(work);
            }
            if (streq(w, "dlar1v")) for (int v = 0; v < 4; v++) {
                int b1 = 1, bn = in, wantnc = v != 3, negcnt, r = v == 2 ? 1 + in / 2 : 0, isz[2], kk = v == 0 ? 0 : (v == 1 ? in - 1 : in / 2);
                double lambda = q.w[kk], gaptol = v == 1 ? q.wgap[kk] * pw2(-52) : (v == 3 ? pw2(-30) * spdiam : 0.0), ztz, mingma, nrminv, resid, rqcorr;
                if (v == 3) lambda = lambda + q.werr[kk] * 3.0;
                double *z = al(in), *work = al(4L * in);
                dlar1v_(&in, &b1, &bn, &lambda, q.d, q.e, ld, lld, &q.pivmin, &gaptol, z, &wantnc, &negcnt, &ztz, &mingma, &r, isz, &nrminv, &resid, &rqcorr, work);
                fprintf(OUT, "dlar1v kind=%d n=%d neg=%d variant=%d seed=%llu |", k, n, neg, v, s); o_reset(); o_n(negcnt); o_n(r); o_i(isz, 2); o_1(ztz); o_1(mingma); o_1(nrminv); o_1(resid); o_1(rqcorr); o_d(z, in); o_end();
                free(z); free(work);
            }
            free(ld); free(lld);
        }
        rep_free(&q);
    }
}

static void leaves(const char *w) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) {
        int n = SIZES[a]; if (!leaf_kind(k) || !reps(k, n) || n > 513 || THIN(n)) continue;
        u64 s = fresh(); double *d = al(n), *e = al(n), *e2 = al(n); tri(k, n, d, e);
        for (int i = 0; i + 1 < n; i++) e2[i] = e[i] * e[i];
        double gl = d[0], gu = d[0], emax = 0.0, eold = 0.0;
        for (int i = 0; i < n; i++) { double ea = dabs(e[i]), t = ea + eold; if (ea > emax) emax = ea; if (d[i] - t < gl) gl = d[i] - t; if (d[i] + t > gu) gu = d[i] + t; eold = ea; }
        double pivmin = 2.2250738585072014e-308 * (emax * emax > 1.0 ? emax * emax : 1.0), eps = 2.220446049250313e-16;
        if (streq(w, "dlarrk")) for (int v = 0; v < 3; v++) {
            int iw = v == 0 ? 1 : (v == 1 ? n : 1 + n / 2), info; double reltol = v == 2 ? 4.0 * eps : sqrt(eps), ww, we;
            dlarrk_(&n, &iw, &gl, &gu, d, e2, &pivmin, &reltol, &ww, &we, &info);
            fprintf(OUT, "dlarrk kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_n(info); o_1(ww); o_1(we); o_end();
        }
        if (streq(w, "dlarrc")) for (int v = 0; v < 2; v++) {
            double vl = gl + (gu - gl) * (v ? 0.25 : 0.4), vu = gu - (gu - gl) * (v ? 0.25 : 0.1); int c0, c1, c2, info; char jt = 'T';
            dlarrc_(&jt, &n, &vl, &vu, d, e, &pivmin, &c0, &c1, &c2, &info, 1);
            fprintf(OUT, "dlarrc kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_n(c0); o_n(c1); o_n(c2); o_end();
        }
        if (streq(w, "dlarra")) for (int v = 0; v < 4; v++) {
            double spl = v == 0 ? eps : (v == 1 ? -eps : (v == 2 ? pw2(-10) : -pw2(-12))), tnrm = gu - gl; int nsplit = 0, info; int *isplit = ali(n);
            double *ee = al(n), *ee2 = al(n); for (int i = 0; i < n; i++) { ee[i] = e[i]; ee2[i] = e2[i]; }
            dlarra_(&n, d, ee, ee2, &spl, &tnrm, &nsplit, isplit, &info);
            fprintf(OUT, "dlarra kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_n(nsplit); o_i(isplit, nsplit); o_d(ee, n - 1); o_d(ee2, n - 1); o_end();
            free(isplit); free(ee); free(ee2);
        }
        if (streq(w, "dlarrr")) { int info; dlarrr_(&n, d, e, &info); fprintf(OUT, "dlarrr kind=%d n=%d seed=%llu | %016llx\n", k, n, s, (u64)info); }
        if (streq(w, "dlaneg")) for (int v = 0; v < 6; v++) {
            if (n > 130 && (v == 1 || v == 3)) continue;
            // d and lld as they are, and with zeros and infinities that make a NaN in the fast loop
            double *dd = al(n), *ll = al(n);
            st = 0x1234567ULL + 7919ULL * s + 1000003ULL * (u64)(v + 1);
            for (int i = 0; i < n; i++) { dd[i] = d[i]; ll[i] = d[i] * e[i] * e[i]; }
            double sigma = v % 2 ? gl + (gu - gl) * ru() : d[(int)(next() % (u64)n)];
            if (v >= 2) for (int i = 0; i < n; i++) { u64 u = next() % 23; if (u == 0) dd[i] = sigma; if (u == 1 && v >= 4) ll[i] = 0.0; if (u == 2 && v == 5) dd[i] = bits_d(0x7ff0000000000000ULL); }
            int r = v == 0 ? n : (v == 1 ? 1 : 1 + (int)(next() % (u64)n));
            int c = dlaneg_(&n, dd, ll, &sigma, &pivmin, &r);
            fprintf(OUT, "dlaneg kind=%d n=%d variant=%d seed=%llu | %016llx\n", k, n, v, s, (u64)(long long)c);
            free(dd); free(ll);
        }
        if (streq(w, "dlarrj") && n >= 2) for (int v = 0; v < 2; v++) {
            // the eigenvalues of dsterf with error bounds that are too wide, refined (a bound of 0
            // would not end in the original)
            double *ww = al(n), *we = al(n), *ee = al(n), *work = al(2L * n); int *iwork = ali(2L * n), info, ifirst = v ? 1 + n / 4 : 1, ilast = v ? n - n / 5 : n, offset = v ? ifirst - 1 : 0;
            for (int i = 0; i < n; i++) { ww[i] = d[i]; ee[i] = e[i]; }
            dsterf_(&n, ww, ee, &info);
            double spdiam = gu - gl, rtol = 4.0 * eps;
            for (int i = 0; i < n; i++) we[i] = dabs(ww[i]) * pw2(-30) + spdiam * pw2(-44) + pivmin;
            int nn = ilast - ifirst + 1;
            dlarrj_(&n, d, e2, &ifirst, &ilast, &rtol, &offset, ww + (v ? ifirst - 1 : 0), we + (v ? ifirst - 1 : 0), work, iwork, &pivmin, &spdiam, &info);
            fprintf(OUT, "dlarrj kind=%d n=%d variant=%d seed=%llu |", k, n, v, s); o_reset(); o_d(ww, n); o_d(we, n); o_end(); (void)nn;
            free(ww); free(we); free(ee); free(work); free(iwork);
        }
        free(d); free(e); free(e2);
    }
}

static void stemr(const char *w) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) {
        int n = SIZES[a];
        for (int r = 0; r < reps(k, n); r++) for (int v = 0; v < 4; v++) {
            int wantz = v < 2, tryrac = v % 2;
            if (n >= 1000 && v != 0 && v != 3) continue;
            if (wantz != streq(w, "dstemr_v")) continue;
            u64 s = fresh(); double *d = al(n), *e = al(n); tri(k, n, d, e);
            double *wv = al(n), *z = al(wantz ? (long)n * n : 1), *work = al(18L * n + 1), vl = 0.0, vu = 0.0;
            int *isuppz = ali(2L * n + 2), *iwork = ali(10L * n + 1), il = 0, iu = 0, m = 0, ldz = n, nzc = n, lwork = 18 * n + 1, liwork = 10 * n + 1, info = 0, tr = tryrac;
            char jobz = wantz ? 'V' : 'N', range = 'A';
            dstemr_(&jobz, &range, &n, d, e, &vl, &vu, &il, &iu, &m, wv, z, &ldz, &nzc, isuppz, &tr, work, &lwork, iwork, &liwork, &info, 1, 1);
            fprintf(OUT, "%s kind=%d n=%d tryrac=%d seed=%llu |", w, k, n, tryrac, s); o_reset(); o_n(info); o_n(m); o_n(tr);
            if (info == 0) { o_d(wv, m); if (wantz) { o_i(isuppz, 2L * m); o_d(z, (long)n * m); } o_d(d, n); o_d(e, n); }
            o_end(); free(d); free(e); free(wv); free(z); free(work); free(isuppz); free(iwork);
        }
    }
}

static void sterf(void) {
    for (int k = 0; k < NKIND; k++) for (int a = 0; a < NSIZES; a++) {
        int n = SIZES[a];
        for (int r = 0; r < reps(k, n); r++) {
            u64 s = fresh(); double *d = al(n), *e = al(n); int info; tri(k, n, d, e);
            dsterf_(&n, d, e, &info);
            fprintf(OUT, "dsterf kind=%d n=%d seed=%llu |", k, n, s); o_reset(); o_n(info); o_d(d, n); o_d(e, n - 1); o_end(); free(d); free(e);
        }
    }
}

#include "gen_v039_stemr_fallback.h"

void entry(void) {
    const char *w = inj_open();
    if (w[0] == 'f' && w[1] == 'u' && w[2] == 'l' && w[3] == 'l' && w[4] == ':') { full = 1; w += 5; }
    fprintf(OUT, "# OpenBLAS core %s, one thread\n", openblas_get_corename());
    if (streq(w, "consts")) consts();
    else if (streq(w, "dlasrt") || streq(w, "dlae2") || streq(w, "dlapy2") || streq(w, "dlanst") || streq(w, "dlarnv")) small(w);
    else if (streq(w, "dlasq2")) lasq2();
    else if (streq(w, "dlarre") || streq(w, "dlarrv") || streq(w, "dlarrb") || streq(w, "dlarrf") || streq(w, "dlar1v")) larre(w);
    else if (streq(w, "dlarrk") || streq(w, "dlarrc") || streq(w, "dlarra") || streq(w, "dlarrr") || streq(w, "dlaneg") || streq(w, "dlarrj")) leaves(w);
    else if (streq(w, "dstemr_v") || streq(w, "dstemr_n")) stemr(w);
    else if (streq(w, "dsterf")) sterf();
    else fallback(w);
    inj_close();
}
