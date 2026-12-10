// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_gsl::v26::roots: the Brent and Newton solvers of GSL 2.6 and its two
// convergence tests, as the pinned GEMMA binary holds them (validation/pinned_gemma/inject.sh
// runs this file inside the binary). The solvers are driven here, on test functions of exact
// arithmetic (polynomials, quotients, comparisons: nothing of the maths library), and every
// step is recorded: the code returned, the calls of the error handler so far, the root, the
// bracket, the solver's whole state, a hash of the points the function was called at, and
// the code of the convergence test. crates/gsl/tests/roots.rs repeats the functions.
//
// Parts: brent, newton, test_interval, test_delta.
#include "key.h"
typedef void handler_t(const char *, const char *, int, int);
extern handler_t *gsl_set_error_handler(handler_t *);
typedef struct { double (*function)(double, void *); void *params; } gsl_function;
typedef struct { double (*f)(double, void *); double (*df)(double, void *); void (*fdf)(double, void *, double *, double *); void *params; } gsl_function_fdf;
typedef struct { const void *type; gsl_function *function; double root, x_lower, x_upper; void *state; } fsolver;
typedef struct { const void *type; gsl_function_fdf *fdf; double root; void *state; } fdfsolver;
extern const void *gsl_root_fsolver_brent, *gsl_root_fdfsolver_newton;
extern fsolver *gsl_root_fsolver_alloc(const void *);
extern int gsl_root_fsolver_set(fsolver *, gsl_function *, double, double), gsl_root_fsolver_iterate(fsolver *);
extern double gsl_root_fsolver_root(const fsolver *), gsl_root_fsolver_x_lower(const fsolver *), gsl_root_fsolver_x_upper(const fsolver *);
extern void gsl_root_fsolver_free(fsolver *);
extern fdfsolver *gsl_root_fdfsolver_alloc(const void *);
extern int gsl_root_fdfsolver_set(fdfsolver *, gsl_function_fdf *, double), gsl_root_fdfsolver_iterate(fdfsolver *);
extern double gsl_root_fdfsolver_root(const fdfsolver *);
extern void gsl_root_fdfsolver_free(fdfsolver *);
extern int gsl_root_test_interval(double, double, double, double), gsl_root_test_delta(double, double, double, double);

static long calls;
static void count(const char *reason, const char *file, int line, int code) { (void)reason; (void)file; (void)line; (void)code; calls++; }
static const double INF = 1.0 / 0.0;
static double absd(double x) { return x < 0 ? -x : x; }

// the hash of the calls: for each, a tag (1 f, 2 df, 3 fdf) and the bits of the point
static u64 acc;
static void seen(u64 tag, double x) {
    u64 v[2] = {tag, d_bits(x)};
    for (int j = 0; j < 2; j++) for (int k = 0; k < 8; k++) { acc ^= (v[j] >> (8 * k)) & 0xff; acc *= 0x100000001b3ULL; }
}
// a tolerance: mostly a power of two, now and then 0, negative or NaN
static double eps(void) {
    u64 u = next() % 16;
    int k = (int)(next() % 60);
    if (u == 0) return 0.0;
    if (u == 1) return -p2(-k);
    if (u == 2) return bits_d(0x7ff8000000000000ULL);
    return p2(-k);
}

// ---- Brent: the test functions, by kind, with parameters p[0..5] ----
#define BKINDS 8
static int KIND; static double P[6];
static double bf(double x, void *params) {
    (void)params;
    seen(1, x);
    const double *p = P;
    switch (KIND) {
    case 0: return ((x + p[0]) * x + p[1]) * x + p[2];
    case 1: return p[0] / (x - p[1]) - p[2];
    case 2: return ((x * x) * (x * x)) * x - p[0];
    case 3: return x < p[0] ? -p[1] : p[1];
    case 4: return p[0] * x + p[1];
    case 5: return p[0] / (x + p[3]) + p[1] / (x + p[4]) + p[2] / (x + p[5]) - 1.0;
    case 6: if (x > p[0]) return p[2] > 0 ? INF : INF - INF; return x - p[1];
    default: return ((x * x) * x - p[0]) * p[1];
    }
}
static void brent(void) {
    gsl_function F = {bf, 0};
    for (int kind = 0; kind < BKINDS; kind++) for (int rep = 0; rep < 256; rep++) {
        u64 s = fresh();
        KIND = kind;
        double lo = rd();
        double t = absd(rd());
        double hi = lo + t;
        double r = lo + t * ru();
        double q[6];
        for (int i = 0; i < 6; i++) q[i] = rd();
        for (int i = 0; i < 6; i++) P[i] = q[i];
        switch (kind) {
        case 0: P[2] = -(((r + P[0]) * r + P[1]) * r); break;
        case 1: P[2] = P[0] / (r - P[1]); break;
        case 2: P[0] = ((r * r) * (r * r)) * r; break;
        case 3: P[0] = r; break;
        case 4: P[1] = -(P[0] * r); break;
        case 5: for (int i = 0; i < 6; i++) P[i] = absd(q[i]); lo = 0.0; hi = t * 64.0; break;
        case 6: P[0] = r + t * 0.25; P[1] = r; break;
        default: { int k = (int)(next() % 1000); P[0] = (r * r) * r; P[1] = p2(k); } break;
        }
        u64 mode = next() % 16;
        if (mode == 0) { double x = lo; lo = hi; hi = x; }
        if (mode == 1) hi = lo;
        if (mode == 2) { lo = r + t; hi = lo + t; }
        int niter = 1 + (int)(next() % 60);
        double epsabs = eps();
        double epsrel = eps();
        fsolver *sv = gsl_root_fsolver_alloc(gsl_root_fsolver_brent);
        double *state = sv->state;
        for (int i = 0; i < 8; i++) state[i] = 0.0;
        sv->root = sv->x_lower = sv->x_upper = 0.0;
        calls = 0; acc = 0xcbf29ce484222325ULL;
        for (int it = 0; it <= niter; it++) {
            int status = it == 0 ? gsl_root_fsolver_set(sv, &F, lo, hi) : gsl_root_fsolver_iterate(sv);
            wi(status); wi(calls);
            double root = gsl_root_fsolver_root(sv), xl = gsl_root_fsolver_x_lower(sv), xu = gsl_root_fsolver_x_upper(sv);
            wd(root); wd(xl); wd(xu);
            for (int i = 0; i < 8; i++) wd(state[i]);
            w(acc);
            wi(gsl_root_test_interval(xl, xu, epsabs, epsrel));
        }
        gsl_root_fsolver_free(sv);
        fprintf(OUT, "brent kind=%d rep=%d seed=%llu |", kind, rep, s); emit();
    }
}

// ---- Newton ----
#define NKINDS 7
static double nf_(double x) {
    const double *p = P;
    switch (KIND) {
    case 0: return ((x + p[0]) * x + p[1]) * x + p[2];
    case 1: return p[0] / (x - p[1]) - p[2];
    case 2: return x * x - p[0];
    case 3: return p[0] / (x + p[3]) + p[1] / (x + p[4]) + p[2] / (x + p[5]) - 1.0;
    case 4: return p[0];
    case 5: return ((x * x) * x - p[0]) * p[1];
    default: return x * x + p[0];
    }
}
static double ndf_(double x) {
    const double *p = P;
    switch (KIND) {
    case 0: return (3.0 * x + 2.0 * p[0]) * x + p[1];
    case 1: return -(p[0] / ((x - p[1]) * (x - p[1])));
    case 2: return 2.0 * x;
    case 3: return -(p[0] / ((x + p[3]) * (x + p[3])) + p[1] / ((x + p[4]) * (x + p[4])) + p[2] / ((x + p[5]) * (x + p[5])));
    case 4: return 0.0;
    case 5: return (3.0 * (x * x)) * p[1];
    default: return 2.0 * x;
    }
}
static double nf(double x, void *params) { (void)params; seen(1, x); return nf_(x); }
static double ndf(double x, void *params) { (void)params; seen(2, x); return ndf_(x); }
static void nfdf(double x, void *params, double *y, double *dy) { (void)params; seen(3, x); *y = nf_(x); *dy = ndf_(x); }
static void newton(void) {
    gsl_function_fdf F = {nf, ndf, nfdf, 0};
    for (int kind = 0; kind < NKINDS; kind++) for (int rep = 0; rep < 256; rep++) {
        u64 s = fresh();
        KIND = kind;
        double x0 = rd();
        double r = rd();
        double q[6];
        for (int i = 0; i < 6; i++) q[i] = rd();
        for (int i = 0; i < 6; i++) P[i] = q[i];
        switch (kind) {
        case 0: P[2] = -(((r + P[0]) * r + P[1]) * r); break;
        case 1: P[2] = P[0] / (r - P[1]); break;
        case 2: P[0] = r * r; if (next() % 8 == 0) x0 = 0.0; break;
        case 3: for (int i = 0; i < 6; i++) P[i] = absd(q[i]); break;
        case 4: break;
        case 5: { int k = (int)(next() % 1000); P[0] = (r * r) * r; P[1] = p2(k); } break;
        default: P[0] = absd(q[0]); break;
        }
        int niter = 1 + (int)(next() % 40);
        double epsabs = eps();
        double epsrel = eps();
        fdfsolver *sv = gsl_root_fdfsolver_alloc(gsl_root_fdfsolver_newton);
        double *state = sv->state;
        state[0] = state[1] = 0.0; sv->root = 0.0;
        calls = 0; acc = 0xcbf29ce484222325ULL;
        double prev = x0;
        for (int it = 0; it <= niter; it++) {
            int status = it == 0 ? gsl_root_fdfsolver_set(sv, &F, x0) : gsl_root_fdfsolver_iterate(sv);
            wi(status); wi(calls);
            double root = gsl_root_fdfsolver_root(sv);
            wd(root); wd(state[0]); wd(state[1]);
            w(acc);
            wi(gsl_root_test_delta(root, prev, epsabs, epsrel));
            prev = root;
        }
        gsl_root_fdfsolver_free(sv);
        fprintf(OUT, "newton kind=%d rep=%d seed=%llu |", kind, rep, s); emit();
    }
}

// ---- the convergence tests: 256 inputs a case, the code of each ----
static double special(u64 i) {
    static const double S[] = {0.0, -0.0, 1.0, -1.0, 5e-324, -5e-324, 1e300, -1e300, 0.5, 2.0};
    i %= 13;
    if (i < 10) return S[i];
    if (i == 10) return INF;
    if (i == 11) return -INF;
    return bits_d(0x7ff8000000000000ULL);
}
static void pair(int k, double *a, double *b) {
    double t;
    switch (k) {
    case 0: *a = rd(); *b = rd(); break;
    case 1: *a = rd(); t = absd(scaled(0, 60)); *b = *a + t; break;
    case 2: *a = special(next()); *b = special(next()); break;
    case 3: *a = rde(-30, 30, 1); t = rde(-60, 30, 0); *b = *a + t; break;
    case 4: *a = rde(-1074, 1023, 1); *b = rde(-1074, 1023, 1); break;
    default: *a = rd(); *b = bits_d(d_bits(*a) + (next() % 5) - 2); break;
    }
}
static void tests(int delta) {
    for (int k = 0; k < 6; k++) for (int rep = 0; rep < 16; rep++) {
        u64 s = fresh();
        for (int i = 0; i < 256; i++) {
            double a, b;
            pair(k, &a, &b);
            double epsabs = eps();
            double epsrel = eps();
            long before = calls;
            int status = delta ? gsl_root_test_delta(a, b, epsabs, epsrel) : gsl_root_test_interval(a, b, epsabs, epsrel);
            wi(status); wi(calls - before);
        }
        fprintf(OUT, "%s range=%d rep=%d seed=%llu |", delta ? "test_delta" : "test_interval", k, rep, s); emit();
    }
}

void entry(void) {
    key_open();
    fprintf(OUT, "# GSL 2.6 in GEMMA 0.98.5 (static): %s\n", PART);
    handler_t *old = gsl_set_error_handler(count);
    if (streq(PART, "brent")) brent();
    if (streq(PART, "newton")) newton();
    if (streq(PART, "test_interval")) tests(0);
    if (streq(PART, "test_delta")) tests(1);
    gsl_set_error_handler(old);
    inj_close();
}
