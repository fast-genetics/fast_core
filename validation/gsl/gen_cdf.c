// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_gsl::v26::cdf and ::sf: the distribution functions and special
// functions of GSL 2.6 as the pinned GEMMA binary holds them, on seeded inputs
// (validation/pinned_gemma/inject.sh runs this file inside the binary). The error handler is
// replaced by one that counts its calls and keeps the first code, so that a case records the
// value returned, the number of calls and the first code.
//
// Parts: chisq_q, chisq_qinv, chisq_qinv_hi (Q above 0.95, where the library calls log1p),
// fdist_q, gaussian_p, ugaussian_qinv, and sf_<function> for the special functions. A case
// is 256 inputs of one range; crates/gsl/tests/cdf.rs repeats the ranges.
#include "key.h"
typedef struct { double val; double err; } sfr;
typedef void handler_t(const char *, const char *, int, int);
extern handler_t *gsl_set_error_handler(handler_t *);
extern double gsl_cdf_chisq_Q(double, double), gsl_cdf_chisq_Qinv(double, double), gsl_cdf_fdist_Q(double, double, double);
extern double gsl_cdf_gaussian_P(double, double), gsl_cdf_ugaussian_Qinv(double);
extern int gsl_sf_erfc_e(double, sfr *), gsl_sf_lngamma_e(double, sfr *), gsl_sf_lngamma_sgn_e(double, sfr *, double *);
extern int gsl_sf_lnbeta_e(double, double, sfr *), gsl_sf_gammastar_e(double, sfr *), gsl_sf_log_1plusx_e(double, sfr *), gsl_sf_log_1plusx_mx_e(double, sfr *);
extern int gsl_sf_gamma_inc_Q_e(double, double, sfr *), gsl_sf_gamma_inc_P_e(double, double, sfr *), gsl_sf_exprel_n_CF_e(double, double, sfr *), gsl_sf_exp_err_e(double, double, sfr *);
extern double gsl_sf_lngamma(double), gsl_sf_lnbeta(double, double), gsl_sf_gamma_inc_Q(double, double), gsl_sf_gamma_inc_P(double, double);

static long calls; static int first;
static void count(const char *reason, const char *file, int line, int code) { (void)reason; (void)file; (void)line; if (!calls) first = code; calls++; }
static void clear(void) { calls = 0; first = 0; }
static void werr(void) { wi(calls); wi(first); }

#define N 256
#define REPS 12
static const double INF = 1.0 / 0.0;
// an integer from lo to hi
static double ri(long lo, long hi) { return (double)(lo + (long)(next() % (u64)(hi - lo + 1))); }
// a value next to c: c with its bits moved by -8..8
static double near(double c) { return bits_d(d_bits(c) + (next() % 17) - 8); }
// the special values that every function is given
static double special(int i) {
    static const double S[] = {0.0, -0.0, 1.0, -1.0, 0.5, 2.0, 1e-300, 1e300, 5e-324, 1.7976931348623157e308, 0.05, 0.95, 20.0, 1e6, 1e5, 10.0};
    if (i < 16) return S[i];
    if (i == 16) return INF;
    if (i == 17) return -INF;
    return bits_d(0x7ff8000000000000ULL);
}
#define NSPECIAL 19

// ---- the inputs of each part and range (repeated in crates/gsl/tests/cdf.rs) ----
// Each returns 0 past the last range, 1 for a range of seeded inputs (REPS cases, hashed in the
// committed key), and for a grid of special values the number of cases, which are written whole.
static int chisq_q_in(int k, int i, double *x, double *nu) {
    switch (k) {
    case 0: *nu = 1.0; *x = rde(-20, 11, 0); break;
    case 1: *nu = ri(1, 40); *x = ru() * 4.0 * *nu; break;
    case 2: *nu = rde(-6, 12, 0); *x = *nu * (0.2 + ru() * 3.0); break;
    case 3: *nu = rde(15, 30, 0); *x = *nu * (1.0 + scaled(4, 30)); break;
    case 4: *nu = rde(-30, -2, 0); *x = rde(-30, 4, 0); break;
    case 5: *nu = ri(1, 10); *x = ru() * 3000.0; break;
    case 6: *nu = special(i % NSPECIAL); *x = special((i / NSPECIAL) % NSPECIAL); return 2;
    case 7: *nu = rde(-2, 20, 0); *x = rde(20, 40, 0); break;
    case 8: *nu = rde(-1000, 1000, 0); *x = rde(-1000, 1000, 0); break;
    case 9: *nu = rde(0, 24, 0); *x = *nu * ru(); break;
    case 10: *nu = rde(0, 24, 0); *x = *nu * (1.0 + 8.0 * ru()); break;
    case 11: *nu = ri(1, 4); *x = rde(-1074, 12, 1); break;
    default: return 0;
    }
    return 1;
}
static int chisq_qinv_in(int k, int i, double *q, double *nu) {
    switch (k) {
    case 0: *nu = 1.0; *q = ru() * 0.95; break;
    case 1: *nu = 1.0; *q = rde(-1074, -5, 0); break;
    case 2: *nu = ri(1, 30); *q = ru() * 0.95; break;
    case 3: *nu = rde(-5, 10, 0); *q = ru() * 0.95; break;
    case 4: *nu = ri(1, 30); *q = rde(-300, -5, 0); break;
    case 5: *nu = special(i % NSPECIAL); *q = special((i / NSPECIAL) % NSPECIAL); if (*nu < 0.0) *nu = 3.0; if (*q > 0.95 && *q < 1.0) *q = 0.25; return 2;
    case 6: *nu = rde(-5, 20, 0); *q = rde(-40, -5, 0); break;
    case 7: *nu = ri(1, 3); *q = near(next() & 1 ? 0.05 : 0.925); break;
    case 8: *nu = rde(-40, -6, 0); *q = ru() * 0.95; break;
    default: return 0;
    }
    return 1;
}
static int chisq_qinv_hi_in(int k, int i, double *q, double *nu) {
    (void)i;
    switch (k) {
    case 0: *nu = 1.0; *q = 0.95 + ru() * 0.05; break;
    case 1: *nu = 1.0; *q = 1.0 - rde(-53, -5, 0); break;
    case 2: *nu = ri(1, 30); *q = 0.95 + ru() * 0.05; break;
    case 3: *nu = rde(-5, 10, 0); *q = 1.0 - rde(-53, -5, 0); break;
    default: return 0;
    }
    if (!(*q > 0.95)) *q = 0.96;
    return 1;
}
static int fdist_q_in(int k, int i, double *x, double *n1, double *n2) {
    switch (k) {
    case 0: *n1 = 1.0; *n2 = ri(1, 2000); *x = rde(-10, 8, 0); break;
    case 1: *n1 = 1.0; *n2 = ri(50, 100000); *x = ru() * 50.0; break;
    case 2: *n1 = ri(1, 60); *n2 = ri(1, 60); *x = ru() * 10.0; break;
    case 3: *n1 = rde(-4, 12, 0); *n2 = rde(-4, 12, 0); *x = rde(-6, 6, 0); break;
    case 4: *n1 = ri(1, 19); *n2 = rde(18, 26, 0); *x = rde(-8, 8, 0); break;
    case 5: *n1 = rde(18, 26, 0); *n2 = ri(1, 19); *x = rde(-8, 8, 0); break;
    case 6: *n1 = special(i % NSPECIAL); *n2 = special((i / NSPECIAL) % NSPECIAL); *x = special((i / NSPECIAL / NSPECIAL + i) % NSPECIAL); if (*n1 < 0.0) *n1 = 1.0; if (*n2 < 0.0) *n2 = 7.0; return 8;
    case 7: *n1 = 1.0; *n2 = ri(5, 5000); *x = rde(5, 40, 0); break;
    case 8: *n1 = 1.0; *n2 = ri(200000, 4000000); *x = ru() * 30.0; break;
    case 9: *n1 = ri(1, 8); *n2 = ri(1, 300000); *x = rde(-1074, 1023, 0); break;
    default: return 0;
    }
    return 1;
}
static int gaussian_p_in(int k, int i, double *x, double *s) {
    static const double T[] = {0.66291, 5.656854249492380195206754896838, 8.572, 37.519, 1.1102230246251565e-16};
    switch (k) {
    case 0: *s = 1.0; *x = rde(-60, 6, 1); break;
    case 1: *s = 1.0; *x = ru() * 50.0 - 40.0; break;
    case 2: *s = 1.0; *x = near(T[next() % 5]); if (next() & 1) *x = -*x; break;
    case 3: *s = rde(-8, 8, 1); *x = rde(-8, 8, 1); break;
    case 4: *s = special(i % NSPECIAL); *x = special((i / NSPECIAL) % NSPECIAL); return 2;
    case 5: *s = 1.0; *x = ri(-640, 160) / 16.0; if (next() & 1) *x += rd() * p2(-30); break;
    case 6: *s = 1.0; *x = bits_d(next() | 0x7ff0000000000001ULL); return 2;
    default: return 0;
    }
    return 1;
}
static int qinv_in(int k, int i, double *q) {
    switch (k) {
    case 0: *q = ru(); break;
    case 1: *q = rde(-1074, -1, 0); break;
    case 2: *q = 1.0 - rde(-53, -1, 0); break;
    case 3: *q = near(next() & 1 ? 0.075 : 0.925); break;
    case 4: *q = special(i % NSPECIAL); return 2;
    default: return 0;
    }
    return 1;
}
// the special functions: one or two arguments
static int sf_in(const char *f, int k, int i, double *a, double *b) {
    *b = 0.0;
    if (streq(f, "erfc")) {
        switch (k) {
        case 0: *a = rde(-40, 0, 1); break;
        case 1: *a = pm(1.0 + ru() * 4.0); break;
        case 2: *a = pm(5.0 + ru() * 5.0); break;
        case 3: *a = pm(10.0 + ru() * 20.0); break;
        case 4: *a = special(i % NSPECIAL); return 2;
        case 5: *a = rde(4, 12, 1); break;
        case 6: *a = near(next() & 1 ? 1.0 : (next() & 1 ? 5.0 : 10.0)); if (next() & 1) *a = -*a; break;
        default: return 0;
        }
    } else if (streq(f, "lngamma") || streq(f, "lngamma_sgn") || streq(f, "gammastar")) {
        switch (k) {
        case 0: *a = rde(-30, 30, 0); break;
        case 1: *a = ru() * 3.0; break;
        case 2: *a = 1.0 + scaled(12, 20); if (next() & 1) *a += 1.0; break;
        case 3: *a = ru() * 0.5; break;
        case 4: *a = rde(-1074, 1023, 0); break;
        case 5: *a = special(i % NSPECIAL); if (*a < 0.0) *a = 0.25; return 2;
        case 6: *a = ri(0, 40); *a = -(*a + 0.1 + 0.8 * ru()); break;
        case 7: *a = near(next() & 1 ? 0.5 : (next() & 1 ? 0.02 : (next() & 1 ? 10.0 : 0.99))); break;
        case 8: *a = ri(1, 400) / 2.0; break;
        case 9: *a = rd() * p2(-14); break;
        case 10: *a = -1.0 + rd() * p2(-14); break;
        default: return 0;
        }
    } else if (streq(f, "lnbeta")) {
        switch (k) {
        case 0: *a = rde(-10, 14, 0); *b = rde(-10, 14, 0); break;
        case 1: *a = ri(1, 200) / 2.0; *b = ri(1, 200) / 2.0; break;
        case 2: *a = 0.5; *b = ri(1, 100000) / 2.0; break;
        case 3: *a = ru(); *b = ru(); break;
        case 4: *a = special(i % NSPECIAL); *b = special((i / NSPECIAL) % NSPECIAL); if (*a < 0.0) *a = 0.25; if (*b < 0.0) *b = 3.0; return 2;
        case 5: *a = rde(-300, 300, 0); *b = rde(-300, 300, 0); break;
        default: return 0;
        }
    } else if (streq(f, "log_1plusx") || streq(f, "log_1plusx_mx")) {
        switch (k) {
        case 0: *a = rde(-60, -1, 1); break;
        case 1: *a = ru() * 1.5 - 1.0; break;
        case 2: *a = rde(-2, 60, 0); break;
        case 3: *a = special(i % NSPECIAL); return 2;
        case 4: *a = near(next() & 1 ? 0.5 : (next() & 1 ? 7.4009597974140505e-04 : 2.4607833005759251e-03)); if (next() & 1) *a = -*a; break;
        default: return 0;
        }
    } else if (streq(f, "gamma_inc_q") || streq(f, "gamma_inc_p")) {
        switch (k) {
        case 0: *a = rde(-10, 12, 0); *b = *a * (ru() * 3.0); break;
        case 1: *a = ri(1, 60) / 2.0; *b = ru() * 80.0; break;
        case 2: *a = rde(19, 32, 0); *b = rd() * p2(-4); *b = *a + *b * (double)(1L << (next() % 16)); if (*b < 0.0) *b = *a; break;
        case 3: *a = rde(-40, -2, 0); *b = rde(-40, 3, 0); break;
        case 4: *a = special(i % NSPECIAL); *b = special((i / NSPECIAL) % NSPECIAL); return 2;
        case 5: *a = rde(-3, 18, 0); *b = rde(19, 30, 0); break;
        case 6: *a = rde(-1000, 1000, 0); *b = rde(-1000, 1000, 0); break;
        case 7: *a = rde(16, 24, 0); *b = *a * (0.99 + 0.02 * ru()); break;
        case 8: *a = rde(0, 16, 0); *b = ru() * 2.0; *b = *a - *b * (double)(1L << (next() % 9)); if (*b < 0.0) *b = *a * 0.75; break;
        case 9: *a = rde(-3, 4, 0); *b = 15.0 + ru() * 10.0; break;
        default: return 0;
        }
    } else if (streq(f, "exprel_n_cf")) {
        switch (k) {
        case 0: *a = rde(16, 30, 0); *b = *a * (0.99 + 0.02 * ru()); break;
        case 1: *a = rde(-4, 12, 0); *b = rde(-4, 12, 1); break;
        case 2: *a = ri(1, 50); *b = ru() * 100.0 - 50.0; break;
        case 3: *a = rde(0, 10, 0); *b = *a * (10.0 + 100.0 * ru()); break;
        default: return 0;
        }
    } else if (streq(f, "exp_err")) {
        switch (k) {
        case 0: *a = ru() * 1500.0 - 750.0; *b = rde(-60, 3, 1); break;
        case 1: *a = near(next() & 1 ? 7.0978271289338397e+02 : -7.0839641853226408e+02); *b = next() & 1 ? 0.0 : rde(-60, -40, 1); break;
        case 2: *a = special(i % NSPECIAL); *b = special((i / NSPECIAL) % NSPECIAL); return 2;
        default: return 0;
        }
    } else return 0;
    return 1;
}

void entry(void) {
    key_open();
    gsl_set_error_handler(count);
    fprintf(OUT, "# GSL 2.6 in GEMMA 0.98.5 (static): %s; a case is n inputs, for each the value(s), the calls of the error handler and the first code\n", PART);
    if (streq(PART, "chisq_q")) for (int k = 0;; k++) { double x, nu; int w = chisq_q_in(k, 0, &x, &nu); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) { chisq_q_in(k, i + N * rep, &x, &nu); clear(); wd(gsl_cdf_chisq_Q(x, nu)); werr(); }
        fprintf(OUT, "chisq_q range=%d rep=%d n=%d seed=%llu |", k, rep, N, s); emit(); } }
    if (streq(PART, "chisq_qinv") || streq(PART, "chisq_qinv_hi")) { int hi = streq(PART, "chisq_qinv_hi"); for (int k = 0;; k++) { double q, nu; int w = (hi ? chisq_qinv_hi_in : chisq_qinv_in)(k, 0, &q, &nu); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) { (hi ? chisq_qinv_hi_in : chisq_qinv_in)(k, i + N * rep, &q, &nu); clear(); wd(gsl_cdf_chisq_Qinv(q, nu)); werr(); }
        fprintf(OUT, "%s range=%d rep=%d n=%d seed=%llu |", PART, k, rep, N, s); emit(); } } }
    if (streq(PART, "fdist_q")) for (int k = 0;; k++) { double x, n1, n2; int w = fdist_q_in(k, 0, &x, &n1, &n2); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : 2 * REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) { fdist_q_in(k, i + N * rep, &x, &n1, &n2); clear(); wd(gsl_cdf_fdist_Q(x, n1, n2)); werr(); }
        fprintf(OUT, "fdist_q range=%d rep=%d n=%d seed=%llu |", k, rep, N, s); emit(); } }
    if (streq(PART, "gaussian_p")) for (int k = 0;; k++) { double x, sg; int w = gaussian_p_in(k, 0, &x, &sg); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : 2 * REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) { gaussian_p_in(k, i + N * rep, &x, &sg); clear(); wd(gsl_cdf_gaussian_P(x, sg)); werr(); }
        fprintf(OUT, "gaussian_p range=%d rep=%d n=%d seed=%llu |", k, rep, N, s); emit(); } }
    if (streq(PART, "ugaussian_qinv")) for (int k = 0;; k++) { double q; int w = qinv_in(k, 0, &q); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : 2 * REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) { qinv_in(k, i + N * rep, &q); clear(); wd(gsl_cdf_ugaussian_Qinv(q)); werr(); }
        fprintf(OUT, "ugaussian_qinv range=%d rep=%d n=%d seed=%llu |", k, rep, N, s); emit(); } }
    if (PART[0] == 's' && PART[1] == 'f' && PART[2] == '_') { const char *f = PART + 3; for (int k = 0;; k++) { double a, b; int w = sf_in(f, k, 0, &a, &b); if (!w) break; WHOLE = w > 1; for (int rep = 0; rep < (w > 1 ? w : REPS); rep++) {
        u64 s = fresh();
        for (int i = 0; i < N; i++) {
            sf_in(f, k, i + N * rep, &a, &b);
            sfr r; r.val = 0.0; r.err = 0.0; int st = 0; double sgn = 0.0, plain = 0.0; int has_sgn = 0, has_plain = 0;
            clear();
            if (streq(f, "erfc")) st = gsl_sf_erfc_e(a, &r);
            if (streq(f, "lngamma")) { st = gsl_sf_lngamma_e(a, &r); long c = calls; int f1 = first; plain = gsl_sf_lngamma(a); has_plain = 1; calls = c; first = f1; }
            if (streq(f, "lngamma_sgn")) { st = gsl_sf_lngamma_sgn_e(a, &r, &sgn); has_sgn = 1; }
            if (streq(f, "gammastar")) st = gsl_sf_gammastar_e(a, &r);
            if (streq(f, "lnbeta")) { st = gsl_sf_lnbeta_e(a, b, &r); long c = calls; int f1 = first; plain = gsl_sf_lnbeta(a, b); has_plain = 1; calls = c; first = f1; }
            if (streq(f, "log_1plusx")) st = gsl_sf_log_1plusx_e(a, &r);
            if (streq(f, "log_1plusx_mx")) st = gsl_sf_log_1plusx_mx_e(a, &r);
            if (streq(f, "gamma_inc_q")) { st = gsl_sf_gamma_inc_Q_e(a, b, &r); long c = calls; int f1 = first; plain = gsl_sf_gamma_inc_Q(a, b); has_plain = 1; calls = c; first = f1; }
            if (streq(f, "gamma_inc_p")) { st = gsl_sf_gamma_inc_P_e(a, b, &r); long c = calls; int f1 = first; plain = gsl_sf_gamma_inc_P(a, b); has_plain = 1; calls = c; first = f1; }
            if (streq(f, "exprel_n_cf")) st = gsl_sf_exprel_n_CF_e(a, b, &r);
            if (streq(f, "exp_err")) st = gsl_sf_exp_err_e(a, b, &r);
            wd(r.val); wd(r.err); wi(st); werr();
            if (has_sgn) wd(sgn);
            if (has_plain) wd(plain);
        }
        fprintf(OUT, "%s range=%d rep=%d n=%d seed=%llu |", PART, k, rep, N, s); emit(); } } }
    inj_close();
}
