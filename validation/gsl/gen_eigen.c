// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_gsl::v26::eigen: gsl_eigen_symm of GSL 2.6 over OpenBLAS 0.3.9, as
// the pinned GEMMA binary holds them (validation/pinned_gemma/inject.sh runs this file inside
// the binary), on seeded symmetric matrices: the eigenvalues in the order the routine leaves
// them, and the matrix as it is afterwards. Also hypot of the binary's glibc 2.31, which the
// routine calls. crates/gsl/tests/eigen.rs repeats the matrices.
//
// Parts: eigen_symm, libm_hypot.
#include "key.h"
typedef struct { size_t size1, size2, tda; double *data; void *block; int owner; } gsl_matrix;
typedef struct { size_t size, stride; double *data; void *block; int owner; } gsl_vector;
extern void *gsl_eigen_symm_alloc(size_t);
extern void gsl_eigen_symm_free(void *);
extern int gsl_eigen_symm(gsl_matrix *, gsl_vector *, void *);
extern double hypot(double, double);
static double absd(double x) { return x < 0 ? -x : x; }
static double ri(long lo, long hi) { return (double)(lo + (long)(next() % (u64)(hi - lo + 1))); }

#define KINDS 11
// the lower triangle and diagonal of the matrix of a kind, row after row, mirrored; kind 1
// then fills the upper triangle with other numbers, which the routine must not read. (Kind 7
// has subnormal numbers off the diagonal only: on a matrix of subnormal numbers throughout
// the routine does not return.)
static void fill(int kind, long n, double *a) {
    double u[64];
    if (kind == 5) for (long i = 0; i < n; i++) u[i] = rd();
    double c0 = 0, c1 = 0;
    if (kind == 3) { c0 = ri(-9, 9); c1 = ri(-9, 9); }
    for (long i = 0; i < n; i++) for (long j = 0; j <= i; j++) {
        double v;
        switch (kind) {
        case 0: case 1: case 9: v = rd(); break;
        case 2: v = i == j ? rd() : 0.0; break;
        case 3: v = i == j ? c0 + c1 : c1; break;
        case 4: { u64 z = next() % 5; v = rd(); if (z < 3) v = 0.0; } break;
        case 5: v = u[i] * u[j]; if (i == j) { double e = rd(); v = v + e * p2(-40); } break;
        case 6: v = rde(-400, 400, 1); break;
        case 7: v = i == j ? rd() : rde(-1074, -1010, 1); break;
        case 8: v = ri(-3, 3); break;
        default: { long dd = i - j; v = dd <= 1 ? rd() : 0.0; if (dd == 1 && next() % 4 == 0) v = v * p2(-60); } break;
        }
        a[i * n + j] = v;
        a[j * n + i] = v;
    }
    if (kind == 1) for (long i = 0; i < n; i++) for (long j = i + 1; j < n; j++) a[i * n + j] = rd();
}
static void eigen(void) {
    for (int kind = 0; kind < KINDS; kind++) {
        long lo = kind == 9 ? 13 : 1, hi = kind == 9 ? 48 : 12;
        int reps = kind == 9 ? 2 : 8;
        for (long n = lo; n <= hi; n++) for (int rep = 0; rep < reps; rep++) {
            u64 s = fresh();
            double *a = malloc(n * n * 8), *e = malloc(n * 8);
            fill(kind, n, a);
            for (long i = 0; i < n; i++) e[i] = -1.0;
            gsl_matrix m = {n, n, n, a, 0, 0};
            gsl_vector v = {n, 1, e, 0, 0};
            void *ws = gsl_eigen_symm_alloc(n);
            int status = gsl_eigen_symm(&m, &v, ws);
            gsl_eigen_symm_free(ws);
            wi(status);
            for (long i = 0; i < n; i++) wd(e[i]);
            for (long i = 0; i < n * n; i++) wd(a[i]);
            free(a); free(e);
            fprintf(OUT, "eigen_symm kind=%d n=%ld rep=%d seed=%llu |", kind, n, rep, s); emit();
        }
    }
}
// hypot: 2,048 pairs a case
static void hyp(void) {
    for (int k = 0; k < 10; k++) for (int rep = 0; rep < 16; rep++) {
        u64 s = fresh();
        for (int i = 0; i < 2048; i++) {
            double x, y;
            switch (k) {
            case 0: x = rd(); y = rd(); break;
            case 1: x = rde(-1074, 1023, 1); y = rde(-1074, 1023, 1); break;
            case 2: x = rde(-1074, 1023, 1); y = x * rd(); break;
            case 3: x = rde(480, 1023, 1); y = x * rd(); break;
            case 4: x = rde(-1074, -430, 1); y = x * rd(); break;
            case 5: x = rd(); y = x * scaled(40, 30); break;
            case 6: x = rde(-1074, -1000, 1); y = rde(-1074, -1000, 1); break;
            case 7: x = ri(-40, 40); y = ri(-40, 40); break;
            case 8: { u64 z = next() % 6; x = rd(); y = rd(); if (z == 0) x = 0.0; if (z == 1) y = -0.0; if (z == 2) x = 1.0 / 0.0; if (z == 3) y = -1.0 / 0.0; if (z == 4) x = bits_d(0x7ff8000000000000ULL); } break;
            default: x = rd(); y = bits_d(d_bits(x) + (next() % 9) - 4); break;
            }
            wd(hypot(x, y));
        }
        fprintf(OUT, "hypot range=%d n=2048 seed=%llu |", k, s); emit();
    }
}
void entry(void) {
    key_open();
    fprintf(OUT, "# GSL 2.6 over OpenBLAS 0.3.9 (%s, %d thread) and glibc 2.31 in GEMMA 0.98.5 (static): %s\n", openblas_get_corename(), openblas_get_num_threads(), PART);
    if (streq(PART, "eigen_symm")) eigen();
    if (streq(PART, "libm_hypot")) hyp();
    inj_close();
}
